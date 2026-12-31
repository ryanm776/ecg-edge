#!/usr/bin/env python
"""Final-model procedure: the one DS2 evaluation of the chosen arm's final models (diagnosis.md, "Final-model procedure
design"). Seed 42 is the model for the device; the other seeds show how much the procedure varies.

Refuses to run unless final_checks.py chose an arm and its final models passed, or if DS2 results already exist.
Writes <final-dir>/ds2_results.md, ds2_seeds.csv and ds2_records.csv (INT8, each seed's pooled-OOF threshold), and each
run's INT8 probabilities to its ds2_predictions.npz, so that later questions don't need another evaluation.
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
from ecg.features import aami_class, aami_class_metrics, apply_rr_normalizer  # noqa: E402
from train import DS2_RECORDS, OVERLAP_RECORD  # noqa: E402

DEPLOYED_SEED = 42


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--final-dir", default=os.path.join("artifacts", "dechazal", "final"))
    parser.add_argument("--data-dir", default="data")
    return parser.parse_args()


def load_decision(final_dir):
    """decision.json, or SystemExit if DS2 must not be evaluated."""
    path = os.path.join(final_dir, "decision.json")
    if not os.path.exists(path):
        raise SystemExit(f"{path} is missing: run final_checks.py first")
    with open(path) as f:
        decision = json.load(f)
    if decision["arm"] is None or not decision["final_models_passed"]:
        raise SystemExit("No arm was chosen, or its final models failed their checks: DS2 stays unused")
    if os.path.exists(os.path.join(final_dir, "ds2_seeds.csv")):
        raise SystemExit("DS2 was already evaluated: it is used once")
    return decision


def seed_row(y, records, symbols, probs, threshold):
    """(overall row, per-record table) of one model's DS2 probabilities."""
    from ecg.evaluate import abnormal_score, evaluate_predictions, predicted_classes, ranking_metrics

    score = abnormal_score(probs)
    overall, per_record = evaluate_predictions(y, score, records, threshold)
    keep = records != OVERLAP_RECORD
    without, _ = evaluate_predictions(y[keep], score[keep], records[keep], threshold)
    (_, fp), (fn, _) = overall["confusion_matrix"]
    called = aami_class_metrics(symbols, pred_classes=predicted_classes(probs, threshold))
    row = {"threshold": threshold, **ranking_metrics(y, score), "precision": overall["precision"],
           "recall": overall["recall"], "f1": overall["f1"], "fp": fp, "fn": fn}
    aami = aami_class(symbols)
    for cls in ("S", "V"):
        row[f"{cls}_pr_auc"] = class_vs_normal_auc(aami, score, cls)[2]
        row[f"{cls}_flagged"] = float((score[aami == cls] > threshold).mean())
        _, row[f"se_{cls}"], row[f"pp_{cls}"] = called[cls]
    return {**row, f"f1_excl_{OVERLAP_RECORD}": without["f1"]}, per_record


def main():
    args = parse_args()
    decision = load_decision(args.final_dir)
    from ecg import data
    from ecg.evaluate import predict_tflite

    X_spec, X_rr, y, records, symbols = data.build_dataset(DS2_RECORDS, args.data_dir, augment=False,
                                                           return_symbols=True)
    rows, per_record = [], []
    for seed in decision["seeds"]:
        run = os.path.join(args.final_dir, decision["arm"], "cv", f"bn_folded_seed{seed}")
        with open(os.path.join(run, "rr_norm.json")) as f:
            norm = json.load(f)
        with open(os.path.join(run, "threshold.json")) as f:
            threshold = json.load(f)["threshold"]
        probs = predict_tflite(os.path.join(run, "model_int8.tflite"), X_spec,
                               apply_rr_normalizer(X_rr, norm["mean"], norm["std"]))
        np.savez(os.path.join(run, "ds2_predictions.npz"), record_ids=records.astype(str), y=y,
                 symbols=symbols.astype(str), int8_probs=probs)
        row, table = seed_row(y, records, symbols, probs, threshold)
        rows.append({"seed": seed, **row})
        per_record.append(table.assign(seed=seed))
    seeds = pd.DataFrame(rows)
    pd.concat(per_record, ignore_index=True).to_csv(os.path.join(args.final_dir, "ds2_records.csv"), index=False)
    summary = seeds.drop(columns="seed").agg(["mean", "std"]).T.reset_index(names="metric")
    text = "\n".join([
        "# Final models on DS2", "",
        f"INT8, arm `{decision['arm']}`, each seed's pooled-OOF threshold. Seed {DEPLOYED_SEED} is the model for the device.",
        "", df_to_md(seeds), "", "## Mean and std over seeds", "", df_to_md(summary), ""])
    with open(os.path.join(args.final_dir, "ds2_results.md"), "w", encoding="utf-8") as f:
        f.write(text)
    seeds.to_csv(os.path.join(args.final_dir, "ds2_seeds.csv"), index=False)
    print(text)


if __name__ == "__main__":
    main()
