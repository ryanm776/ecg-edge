#!/usr/bin/env python
"""Final-model procedure: choose the learning-rate schedule and check the final models, on DS1 only (read-only).

Rules and limits were fixed in diagnosis.md, "Final-model procedure design":
  1. Every run has the intended configuration, item1's R-R statistics and item1's OOF beats. Nothing is scored otherwise.
  2. `cosine` beats `constant` if its mean held-out log loss (INT8, no L2, log per fold, mean of the five folds) is lower
     by more than the larger seed std of the two.
  3. Floor: the chosen arm's S and V PR-AUC don't fall below item1's by more than the pair's larger seed std. If cosine
     wins but fails, constant is used if it passes; if neither passes, no arm is chosen.
  4. Each final model of the chosen arm flags at most 3% of the DS1 normal beats it never trained on (201 left out), and
     classifies at least 90% of its own training beats correctly.

Writes <final-dir>/final_checks.md, final_checks_seeds.csv and decision.json, which final_ds2.py needs. Exits with 1 if
no arm is chosen or a check fails.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))

from analyze_splits import df_to_md  # noqa: E402
from diagnose_s_beats import class_vs_normal_auc  # noqa: E402
from ecg.features import aami_class, apply_rr_normalizer, nsv_labels  # noqa: E402
from train import CV_ALWAYS_TRAIN, CV_FOLDS, DS1_RECORDS  # noqa: E402
from train_cv import DEFAULT_CONFIG, FOCAL_GAMMA, LOSS_WEIGHTS  # noqa: E402

REFERENCE, CANDIDATE = "constant", "cosine"
CONFIG = {**DEFAULT_CONFIG, "classes": "nsv", "normalize_rr": True, "fixed_epochs": 17}
NORMAL_CAP = 600  # train_cv.py's default --max-normal-per-record-train
MIN_PROB = 1 / 512  # half an INT8 output step
MAX_UNUSED_NORMAL_RATE, MIN_TRAIN_ACCURACY = 0.03, 0.90
TRAIN_BEATS_SCORED = 6400


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    dechazal = os.path.join("artifacts", "dechazal")
    parser.add_argument("--final-dir", default=os.path.join(dechazal, "final"),
                        help="Holds constant/cv/ and cosine/cv/, and gets the outputs.")
    parser.add_argument("--item1-dir", default=os.path.join(dechazal, "stage2", "item1_207_fix", "cv"))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    parser.add_argument("--data-dir", default="data")
    return parser.parse_args()


def load_run(run):
    """{metrics, folds, oof} of one train_cv.py run dir."""
    out = {}
    for name in ("metrics", "folds"):
        with open(os.path.join(run, f"{name}.json")) as f:
            out[name] = json.load(f)
    with np.load(os.path.join(run, "oof_predictions.npz")) as z:
        out["oof"] = {k: z[k] for k in z.files}
    return out


def run_problems(run, item1, arm):
    """What differs from the design in one run, compared with item1's run of the same seed."""
    metrics, folds = run["metrics"], run["folds"]
    problems = [f"{k} is {metrics.get(k, DEFAULT_CONFIG[k])!r}, not {v!r}"
                for k, v in {**CONFIG, "lr_schedule": arm}.items() if metrics.get(k, DEFAULT_CONFIG[k]) != v]
    if "int8" in metrics or any(f["ds2_int8_diagnostic"] is not None for f in folds["folds"]):
        problems.append("DS2 was scored")
    if metrics["rr_norm"] != item1["metrics"]["rr_norm"] or (
            [f["rr_norm"] for f in folds["folds"]] != [f["rr_norm"] for f in item1["folds"]["folds"]]):
        problems.append("R-R statistics differ from item1's")
    if [f["records"] for f in folds["folds"]] != CV_FOLDS or set(folds["best_epochs"]) != {CONFIG["fixed_epochs"]}:
        problems.append("folds or epochs differ")
    if any(not np.array_equal(run["oof"][k], item1["oof"][k]) for k in ("record_ids", "y", "symbols")):
        problems.append("OOF beats differ from item1's")
    return problems


def mean_log_loss(oof):
    """Log of each fold's mean training loss (weighted focal, no L2) on its held-out beats, averaged over folds."""
    labels = nsv_labels(oof["symbols"].astype(object))
    p_t = np.clip(oof["int8_probs"][np.arange(len(labels)), labels].astype(float), MIN_PROB, 1 - MIN_PROB)
    loss = np.asarray(LOSS_WEIGHTS[("nsv", "matched")])[labels] * (1 - p_t) ** FOCAL_GAMMA * -np.log(p_t)
    return float(np.mean([np.log(loss[np.isin(oof["record_ids"], fold)].mean()) for fold in CV_FOLDS]))


def crossfit_f1(oof):
    """Pooled F1 with each fold's threshold chosen on the other four folds."""
    from ecg.evaluate import select_threshold

    y, flagged = oof["y"], np.zeros(len(oof["y"]), dtype=bool)
    for fold in CV_FOLDS:
        held_out = np.isin(oof["record_ids"], fold)
        flagged[held_out] = oof["int8"][held_out] > select_threshold(y[~held_out], oof["int8"][~held_out])[0]
    return float(2 * (flagged & (y == 1)).sum() / (flagged.sum() + (y == 1).sum()))


def oof_row(oof, threshold):
    aami = aami_class(oof["symbols"].astype(object))
    flagged, y = oof["int8"] > threshold, oof["y"]
    return {"log_loss": mean_log_loss(oof), "S_pr_auc": class_vs_normal_auc(aami, oof["int8"], "S")[2],
            "V_pr_auc": class_vs_normal_auc(aami, oof["int8"], "V")[2], "threshold": threshold,
            "f1": float(2 * (flagged & (y == 1)).sum() / (flagged.sum() + (y == 1).sum())),
            "crossfit_f1": crossfit_f1(oof), "S_recall": float(flagged[aami == "S"].mean()),
            "V_recall": float(flagged[aami == "V"].mean()), "N_fp_rate": float(flagged[aami == "N"].mean())}


def drop_and_spread(values, reference):
    """(reference mean - values mean, larger seed std of the two)."""
    values, reference = np.asarray(values, dtype=float), np.asarray(reference, dtype=float)
    return float(reference.mean() - values.mean()), float(max(values.std(ddof=1), reference.std(ddof=1)))


def choose_arm(rows):
    """(arm or None, comparison rows). `rows`: one row per arm (item1 included) and seed."""
    col = {(arm, c): g[c].to_numpy() for arm, g in rows.groupby("arm") for c in ("log_loss", "S_pr_auc", "V_pr_auc")}
    gain, spread = drop_and_spread(col[CANDIDATE, "log_loss"], col[REFERENCE, "log_loss"])
    wins = gain > spread
    table = [{"check": "cosine lowers the log loss", "change": gain, "spread": spread, "passed": wins}]
    floor = {}
    for arm in (REFERENCE, CANDIDATE):
        results = []
        for metric in ("S_pr_auc", "V_pr_auc"):
            drop, spread = drop_and_spread(col[arm, metric], col["item1", metric])
            results.append(drop <= spread)
            table.append({"check": f"{arm}: {metric} floor", "change": -drop, "spread": spread, "passed": results[-1]})
        floor[arm] = all(results)
    preferred = [CANDIDATE, REFERENCE] if wins else [REFERENCE]
    return next((arm for arm in preferred if floor[arm]), None), pd.DataFrame(table)


def unused_normals(record_ids, y, cap=NORMAL_CAP):
    """Mask of the normal beats after each record's first `cap`, which the training view leaves out."""
    record_ids, normal = np.asarray(record_ids), np.asarray(y) == 0
    out = np.zeros(len(normal), dtype=bool)
    for rec in np.unique(record_ids):
        out[np.flatnonzero((record_ids == rec) & normal)[cap:]] = True
    return out


def final_model_row(probs_unused, probs_train, labels_train, threshold, max_rate=MAX_UNUSED_NORMAL_RATE):
    from ecg.evaluate import abnormal_score

    rate = float((abnormal_score(probs_unused) > threshold).mean())
    accuracy = float((probs_train.argmax(axis=1) == labels_train).mean())
    return {"unused_normal_rate": rate, "train_accuracy": accuracy,
            "passed": rate <= max_rate and accuracy >= MIN_TRAIN_ACCURACY}


def check_final_models(data_dir, runs, stop_records=(), records=DS1_RECORDS, always_train=CV_ALWAYS_TRAIN,
                       thresholds=None, max_rate=MAX_UNUSED_NORMAL_RATE):
    """final_model_row of every final model in `runs`, {(arm, seed): run dir}. The models never trained on
    `stop_records`; their normal beats are reported as `stop_normal_rate` and don't count for the check.
    `thresholds`, {(arm, seed): threshold}, replaces each run's own threshold.json."""
    from ecg import data
    from ecg.evaluate import abnormal_score, predict_tflite

    kwargs = {"augment": False, "return_symbols": True}
    X_spec, X_rr, y, beat_records, symbols = data.build_dataset(records, data_dir, **kwargs)
    unused = unused_normals(beat_records, y)
    capped_rr = data.build_dataset(records, data_dir, max_normal_per_record=NORMAL_CAP, **kwargs)[1]
    if not np.array_equal(X_rr[~unused], capped_rr):
        raise AssertionError("the beats taken as used are not the training view's")
    stopped_on = np.isin(beat_records, list(stop_records))
    scored, used = unused & ~stopped_on & ~np.isin(beat_records, always_train), ~unused & ~stopped_on
    trained = np.random.default_rng(0).choice(np.flatnonzero(used), min(TRAIN_BEATS_SCORED, used.sum()), replace=False)
    labels = nsv_labels(symbols)
    rows = []
    for (arm, seed), run in runs.items():
        with open(os.path.join(run, "rr_norm.json")) as f:
            norm = json.load(f)
        with open(os.path.join(run, "threshold.json")) as f:
            threshold = json.load(f)["threshold"]
        if thresholds is not None:
            threshold = thresholds[arm, seed]

        def predict(beats):
            return predict_tflite(os.path.join(run, "model_int8.tflite"), X_spec[beats],
                                  apply_rr_normalizer(X_rr[beats], norm["mean"], norm["std"]))

        row = {"arm": arm, "seed": seed, **final_model_row(predict(scored), predict(trained), labels[trained], threshold,
                                                           max_rate)}
        if stop_records:
            row["stop_normal_rate"] = float((abnormal_score(predict(stopped_on & (y == 0))) > threshold).mean())
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    args = parse_args()
    item1 = {s: load_run(os.path.join(args.item1_dir, f"bn_folded_seed{s}")) for s in args.seeds}
    runs = {(arm, s): load_run(os.path.join(args.final_dir, arm, "cv", f"bn_folded_seed{s}"))
            for arm in (REFERENCE, CANDIDATE) for s in args.seeds}
    problems = {f"{arm} seed {s}": p for (arm, s), run in runs.items() if (p := run_problems(run, item1[s], arm))}
    if problems:
        raise SystemExit(f"Runs don't match the design, nothing was scored: {problems}")
    print(f"All {len(runs)} runs match the design.", flush=True)

    rows = pd.DataFrame([{"arm": arm, "seed": s, **oof_row(run["oof"], run["folds"]["threshold"])}
                         for (arm, s), run in {**{("item1", s): r for s, r in item1.items()}, **runs}.items()])
    chosen, comparison = choose_arm(rows)
    final = check_final_models(args.data_dir, {(arm, s): os.path.join(args.final_dir, arm, "cv", f"bn_folded_seed{s}")
                                               for arm, s in runs})
    passed = chosen is not None and bool(final.loc[final["arm"] == chosen, "passed"].all())

    summary = rows.drop(columns="seed").groupby("arm", sort=False).agg(["mean", "std"])
    summary.columns = [f"{c}_{s}" for c, s in summary.columns]
    rows.merge(final, how="left", on=["arm", "seed"]).to_csv(
        os.path.join(args.final_dir, "final_checks_seeds.csv"), index=False)
    with open(os.path.join(args.final_dir, "decision.json"), "w") as f:
        json.dump({"arm": chosen, "seeds": args.seeds, "final_models_passed": passed}, f, indent=2)
    text = "\n".join([
        "# Final-model procedure: decision and checks", "",
        "DS1 only, INT8 models. Rules: diagnosis.md, \"Final-model procedure design\". Code: `scripts/final_checks.py`.", "",
        f"**Chosen arm: {chosen}. Its final models pass: {passed}.**", "",
        "## Decision", "", df_to_md(comparison), "",
        "## Final models", "", df_to_md(final, floatfmt="{:.4f}"), "",
        "## Pooled OOF, mean and std over seeds", "", df_to_md(summary.T.reset_index(names="metric")), "",
        "## Pooled OOF, per seed", "", df_to_md(rows), ""])
    with open(os.path.join(args.final_dir, "final_checks.md"), "w", encoding="utf-8") as f:
        f.write(text)
    print(text)
    if not passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
