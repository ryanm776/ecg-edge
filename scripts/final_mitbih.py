#!/usr/bin/env python
"""Recall-first final model: threshold, checks and the one INCART test (diagnosis.md, "Recall-first final model design").

Without --test it uses MIT-BIH only: each seed's threshold flags 95% of V beats in the pooled OOF scores, and the
deployed seed must pass the checks that allow the test. It writes <final-dir>/thresholds.json.
With --test it scores INCART once, for every seed and for the demo model. It refuses if the checks failed or if
<final-dir>/incart_results.json exists. Each run's INCART probabilities are saved next to its model.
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

from demo_threshold import RUN as DEMO_RUN  # noqa: E402
from demo_threshold import demo_threshold, describe  # noqa: E402
from ecg.features import aami_class, apply_rr_normalizer  # noqa: E402
from train import MITBIH_ALWAYS_TRAIN, MITBIH_FOLDS, MITBIH_RECORDS  # noqa: E402

DEPLOYED_SEED = 42
MIN_V_FLAGGED, MAX_N_FLAGGED = 0.95, 0.10
MAX_OOF_N_FLAGGED, MIN_TRAIN_ACCURACY = 0.15, 0.90
EXPECTED = {"classes": "nsv", "loss_weights": "matched", "rr_lookback": 10, "normalize_rr": True, "pooling": "flatten",
            "extra_train": "none", "fixed_epochs": None, "lr_schedule": "constant", "stop_on": "separate",
            "train_set": "mitbih"}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--final-dir", default=os.path.join("artifacts", "dechazal", "final_mitbih"))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--test", action="store_true", help="Score INCART, once.")
    return parser.parse_args()


def read_json(path):
    with open(path) as f:
        return json.load(f)


def write_json(path, value):
    with open(path, "w") as f:
        json.dump(value, f, indent=2)


def run_problems(metrics, folds):
    problems = [f"{k} is {metrics.get(k)!r}, not {v!r}" for k, v in EXPECTED.items() if metrics.get(k) != v]
    if [f["records"] for f in folds["folds"]] != MITBIH_FOLDS or metrics["final_stop_records"] != MITBIH_FOLDS[-1]:
        problems.append("folds or stop records differ")
    return problems


def may_test(row):
    return bool(row["oof"]["N_flagged"] <= MAX_OOF_N_FLAGGED and row["unused_normal_rate"] <= MAX_N_FLAGGED
                and row["train_accuracy"] >= MIN_TRAIN_ACCURACY)


def passes(row):
    return bool(row["V_flagged"] >= MIN_V_FLAGGED and row["N_flagged"] <= MAX_N_FLAGGED)


def patient_intervals(score, aami, patients, threshold, draws=2000):
    """95% intervals of the pooled flagged rates when whole patients are resampled."""
    flagged, (_, patient) = score > threshold, np.unique(patients.astype(str), return_inverse=True)
    draw = np.random.default_rng(0).integers(0, patient.max() + 1, size=(draws, patient.max() + 1))
    out = {}
    for cls in ("V", "S", "N"):
        n = np.bincount(patient[aami == cls], minlength=patient.max() + 1)
        hit = np.bincount(patient[(aami == cls) & flagged], minlength=patient.max() + 1)
        out[f"{cls}_flagged_95"] = np.nanpercentile(hit[draw].sum(1) / n[draw].sum(1), [2.5, 97.5]).tolist()
    return out


def check(args, runs):
    from ecg.evaluate import abnormal_score
    from final_checks import check_final_models

    rows = {}
    for seed, run in runs.items():
        problems = run_problems(read_json(os.path.join(run, "metrics.json")), read_json(os.path.join(run, "folds.json")))
        with np.load(os.path.join(run, "oof_predictions.npz")) as z:
            score, aami, records = abnormal_score(z["int8_probs"]), aami_class(z["symbols"].astype(object)), z["record_ids"]
        if set(records) != {r for fold in MITBIH_FOLDS for r in fold}:
            problems.append("OOF records differ")
        if problems:
            raise SystemExit(f"seed {seed} doesn't match the design, nothing was scored: {problems}")
        threshold = demo_threshold(score, aami, MIN_V_FLAGGED)
        rows[seed] = {"threshold": threshold, "oof": describe(score, aami, threshold)}
    final = check_final_models(
        args.data_dir, {("mitbih", s): run for s, run in runs.items()}, MITBIH_FOLDS[-1], records=MITBIH_RECORDS,
        always_train=MITBIH_ALWAYS_TRAIN, thresholds={("mitbih", s): r["threshold"] for s, r in rows.items()},
        max_rate=MAX_N_FLAGGED).set_index("seed")
    for seed, row in rows.items():
        row |= {c: float(final.loc[seed, c]) for c in ("unused_normal_rate", "stop_normal_rate", "train_accuracy")}
        row["test_allowed"] = may_test(row)
    write_json(os.path.join(args.final_dir, "thresholds.json"), rows)
    print(json.dumps(rows, indent=2))
    return rows[DEPLOYED_SEED]["test_allowed"]


def score_incart(args, runs):
    results = os.path.join(args.final_dir, "incart_results.json")
    if os.path.exists(results):
        raise SystemExit("INCART was already scored: it is used once")
    path = os.path.join(args.final_dir, "thresholds.json")
    if not os.path.exists(path):
        raise SystemExit(f"{path} is missing: run without --test first")
    checked = read_json(path)
    if not checked[str(DEPLOYED_SEED)]["test_allowed"]:
        raise SystemExit("the deployed seed failed its checks: INCART stays unused")

    from ecg import data
    from ecg.evaluate import abnormal_score, predict_tflite

    X_spec, X_rr, symbols, records, patients = data.build_incart_dataset(args.data_dir)
    aami = aami_class(symbols)
    models = {f"seed{s}": (run, checked[str(s)]["threshold"]) for s, run in runs.items()}
    models["demo"] = (os.path.join(REPO_ROOT, DEMO_RUN),
                      read_json(os.path.join(REPO_ROOT, "artifacts", "dechazal", "demo", "threshold.json"))["threshold"])
    out, per_patient = {"beats": {c: int((aami == c).sum()) for c in "NSV"}}, []
    for name, (run, threshold) in models.items():
        norm = read_json(os.path.join(run, "rr_norm.json"))
        probs = predict_tflite(os.path.join(run, "model_int8.tflite"), X_spec,
                               apply_rr_normalizer(X_rr, norm["mean"], norm["std"]))
        np.savez(os.path.join(args.final_dir, "cv", f"incart_{name}.npz"), record_ids=records.astype(str),
                 patients=patients.astype(str), symbols=symbols.astype(str), int8_probs=probs)
        score = abnormal_score(probs)
        out[name] = {"threshold": threshold, **describe(score, aami, threshold),
                     **patient_intervals(score, aami, patients, threshold)}
        table = pd.DataFrame({"patient": patients, "aami": aami, "flagged": score > threshold})
        per_patient.append(table.groupby(["patient", "aami"])["flagged"].agg(["size", "sum"]).reset_index().assign(model=name))
    out["passed"] = passes(out[f"seed{DEPLOYED_SEED}"])
    pd.concat(per_patient).to_csv(os.path.join(args.final_dir, "incart_patients.csv"), index=False)
    write_json(results, out)
    print(json.dumps(out, indent=2))
    return out["passed"]


def main():
    args = parse_args()
    runs = {s: os.path.join(args.final_dir, "cv", f"bn_folded_seed{s}") for s in args.seeds}
    sys.exit(0 if (score_incart if args.test else check)(args, runs) else 1)


if __name__ == "__main__":
    main()
