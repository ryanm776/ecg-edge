#!/usr/bin/env python
"""Final-model procedure 2: does early stopping on separate patients beat 17 fixed epochs? DS1 only (read-only).

Rules and limits were fixed in diagnosis.md, "Final-model procedure 2 design":
  1. Every run has the intended configuration, patient groups, R-R statistics and OOF beats. Nothing is scored otherwise.
  2. `separate` wins if its mean pooled-OOF INT8 S PR-AUC is higher than `constant`'s by more than the larger seed std of
     the two, and its V PR-AUC isn't lower by more than the larger seed std. Otherwise no procedure is chosen.
  3. Each of its final models passes final_checks.py's checks on the patients it trained on.
`separate17` (the same fold models after epoch 17) and item1 are reported and never chosen.

Writes <out-dir>/final_checks.md, final_checks_seeds.csv and decision.json, which final_ds2.py --final-dir <out-dir>
needs. Exits with 1 if `separate` doesn't win or a check fails.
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

import final_checks  # noqa: E402
from analyze_splits import df_to_md  # noqa: E402
from ecg.cv import stop_fold  # noqa: E402
from ecg.features import fit_rr_normalizer  # noqa: E402
from final_checks import drop_and_spread, load_run, oof_row  # noqa: E402
from train import CV_FOLDS, DS1_RECORDS  # noqa: E402
from train_cv import DEFAULT_CONFIG, SNAPSHOT_EPOCH  # noqa: E402

REFERENCE, CANDIDATE, SNAPSHOT = "constant", "separate", f"separate{SNAPSHOT_EPOCH}"
CONFIG = {**DEFAULT_CONFIG, "classes": "nsv", "normalize_rr": True, "stop_on": "separate"}
STOP_RECORDS = [CV_FOLDS[stop_fold(k, len(CV_FOLDS))] for k in range(len(CV_FOLDS) + 1)]  # the last is the final model's


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    dechazal = os.path.join("artifacts", "dechazal")
    parser.add_argument("--out-dir", default=os.path.join(dechazal, "final2"), help="Holds separate/cv/.")
    parser.add_argument("--constant-dir", default=os.path.join(dechazal, "final", "constant", "cv"))
    parser.add_argument("--item1-dir", default=os.path.join(dechazal, "stage2", "item1_207_fix", "cv"))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    parser.add_argument("--data-dir", default="data")
    return parser.parse_args()


def expected_rr_norms(X_rr, records):
    """R-R statistics of the five fold models and the final model, from the capped DS1 beats they may train on."""
    held_out = [*CV_FOLDS, []]
    return [fit_rr_normalizer(X_rr[~np.isin(records, scored + stop)]) for scored, stop in zip(held_out, STOP_RECORDS)]


def run_problems(run, snapshot, reference, rr_norms):
    """What differs from the design in one `separate` run. `snapshot`: its epoch-17 OOF arrays; `reference`: the
    `constant` run of the same seed."""
    metrics, folds = run["metrics"], run["folds"]["folds"]
    problems = [f"{k} is {metrics.get(k)!r}, not {v!r}" for k, v in CONFIG.items() if metrics.get(k) != v]
    if "int8" in metrics or any(f["ds2_int8_diagnostic"] is not None for f in folds):
        problems.append("DS2 was scored")
    if [f["records"] for f in folds] != CV_FOLDS or (
            [f["stop_records"] for f in folds] + [metrics["final_stop_records"]]) != STOP_RECORDS:
        problems.append("scored or stop patients differ")
    recorded = [f["rr_norm"] for f in folds] + [metrics["rr_norm"]]
    if not all(np.allclose([r["mean"], r["std"]], norm, rtol=1e-4) for r, norm in zip(recorded, rr_norms)):
        problems.append("R-R statistics aren't those of the training patients")
    for name, oof in (("OOF", run["oof"]), ("epoch-17 OOF", snapshot)):
        if any(not np.array_equal(oof[k], reference["oof"][k]) for k in ("record_ids", "y", "symbols")):
            problems.append(f"{name} beats differ from constant's")
    return problems


def decide(rows):
    """(CANDIDATE or None, comparison rows). `rows`: one row per arm and seed."""
    col = {(arm, c): g[c].to_numpy() for arm, g in rows.groupby("arm") for c in ("S_pr_auc", "V_pr_auc")}
    drop, s_spread = drop_and_spread(col[CANDIDATE, "S_pr_auc"], col[REFERENCE, "S_pr_auc"])
    v_drop, v_spread = drop_and_spread(col[CANDIDATE, "V_pr_auc"], col[REFERENCE, "V_pr_auc"])
    table = [{"check": "S PR-AUC gain above the spread", "change": -drop, "spread": s_spread, "passed": -drop > s_spread},
             {"check": "V PR-AUC drop within the spread", "change": -v_drop, "spread": v_spread,
              "passed": v_drop <= v_spread}]
    return CANDIDATE if all(r["passed"] for r in table) else None, pd.DataFrame(table)


def effects(rows):
    """Where the candidate's change comes from: seed-paired differences, mean and std."""
    out = []
    for metric in ("S_pr_auc", "V_pr_auc", "log_loss", "f1", "crossfit_f1"):
        by_arm = rows.pivot(index="seed", columns="arm", values=metric)
        for effect, a, b in (("choosing the epoch", CANDIDATE, SNAPSHOT), ("fewer patients", SNAPSHOT, REFERENCE),
                             ("both", CANDIDATE, REFERENCE)):
            diff = by_arm[a] - by_arm[b]
            out.append({"metric": metric, "effect": effect, "mean": diff.mean(), "std": diff.std()})
    return pd.DataFrame(out)


def main():
    args = parse_args()
    from ecg import data
    from ecg.evaluate import select_threshold

    dirs = {s: os.path.join(args.out_dir, CANDIDATE, "cv", f"bn_folded_seed{s}") for s in args.seeds}
    runs = {s: load_run(d) for s, d in dirs.items()}
    constant, item1 = ({s: load_run(os.path.join(d, f"bn_folded_seed{s}")) for s in args.seeds}
                       for d in (args.constant_dir, args.item1_dir))
    snapshots = {}
    for s, d in dirs.items():
        with np.load(os.path.join(d, f"oof_epoch{SNAPSHOT_EPOCH}.npz")) as z:
            snapshots[s] = {k: z[k] for k in z.files}
    _, X_rr, _, records = data.build_dataset(DS1_RECORDS, args.data_dir, augment=False,
                                             max_normal_per_record=final_checks.NORMAL_CAP)
    rr_norms = expected_rr_norms(X_rr, records)
    problems = {f"separate seed {s}": p for s in args.seeds
                if (p := run_problems(runs[s], snapshots[s], constant[s], rr_norms))}
    problems |= {f"constant seed {s}": p for s in args.seeds
                 if (p := final_checks.run_problems(constant[s], item1[s], REFERENCE))}
    if problems:
        raise SystemExit(f"Runs don't match the design, nothing was scored: {problems}")
    print(f"All {len(runs)} new runs match the design.", flush=True)

    rows = [{"arm": arm, "seed": s, **oof_row(run["oof"], run["folds"]["threshold"])}
            for arm, group in (("item1", item1), (REFERENCE, constant), (CANDIDATE, runs)) for s, run in group.items()]
    rows += [{"arm": SNAPSHOT, "seed": s, **oof_row(oof, select_threshold(oof["y"], oof["int8"])[0])}
             for s, oof in snapshots.items()]
    rows = pd.DataFrame(rows)
    chosen, comparison = decide(rows)
    final = final_checks.check_final_models(args.data_dir, {(CANDIDATE, s): d for s, d in dirs.items()}, STOP_RECORDS[-1])
    passed = chosen is not None and bool(final["passed"].all())
    epochs = pd.DataFrame([{"seed": s, **{f"fold {k}": e for k, e in enumerate(run["folds"]["best_epochs"])},
                            "final": run["folds"]["final_epochs"]} for s, run in runs.items()])

    summary = rows.drop(columns="seed").groupby("arm", sort=False).agg(["mean", "std"])
    summary.columns = [f"{c}_{s}" for c, s in summary.columns]
    rows.merge(final, how="left", on=["arm", "seed"]).to_csv(
        os.path.join(args.out_dir, "final_checks_seeds.csv"), index=False)
    with open(os.path.join(args.out_dir, "decision.json"), "w") as f:
        json.dump({"arm": chosen, "seeds": args.seeds, "final_models_passed": passed}, f, indent=2)
    text = "\n".join([
        "# Final-model procedure 2: decision and checks", "",
        "DS1 only, INT8 models. Rules: diagnosis.md, \"Final-model procedure 2 design\". Code: `scripts/final_checks2.py`.",
        "", f"**Chosen: {chosen}. All final models pass, with a procedure chosen: {passed}.**", "",
        "## Decision", "", df_to_md(comparison), "",
        "## Where the change comes from (seed-paired differences)", "", df_to_md(effects(rows)), "",
        "## Final models", "", df_to_md(final, floatfmt="{:.4f}"), "",
        "## Chosen epochs", "", df_to_md(epochs), "",
        "## Pooled OOF, mean and std over seeds", "", df_to_md(summary.T.reset_index(names="metric")), "",
        "## Pooled OOF, per seed", "", df_to_md(rows), ""])
    with open(os.path.join(args.out_dir, "final_checks.md"), "w", encoding="utf-8") as f:
        f.write(text)
    print(text)
    if not passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
