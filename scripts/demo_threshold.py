#!/usr/bin/env python
"""Demo threshold of the procedure 2 model (diagnosis.md, "Earlier demo models"): no training, no new DS2 scoring.

The threshold catches 95% of the V beats in the seed's pooled DS1 OOF INT8 scores, rounded down to 0.01. DS2 is only
described at that threshold, from the predictions the one DS2 evaluation saved. The final-model checks of
final_checks.py run again, because a lower threshold can fail them. The run dir is read, never written.

Writes artifacts/dechazal/demo/threshold.json. Exits with 1 if a final-model check fails.
"""
from __future__ import annotations

import json
import math
import os
import shutil
import sys
import tempfile

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))

from ecg.evaluate import abnormal_score, threshold_at_recall  # noqa: E402
from ecg.features import aami_class  # noqa: E402

RUN = "artifacts/dechazal/final2/separate/cv/bn_folded_seed42"
OUT = "artifacts/dechazal/demo/threshold.json"
V_TARGET = 0.95


def demo_threshold(score, aami, target=V_TARGET):
    """Rounded down, so at least `target` of the V beats stay above it."""
    v = score[aami == "V"]
    return math.floor(threshold_at_recall(np.ones(len(v), dtype=int), v, target) * 100) / 100


def describe(score, aami, threshold):
    flagged, abnormal = score > threshold, aami != "N"
    caught, false_alarms = int((flagged & abnormal).sum()), int((flagged & ~abnormal).sum())
    return {"V_flagged": float(flagged[aami == "V"].mean()), "S_flagged": float(flagged[aami == "S"].mean()),
            "N_flagged": float(flagged[~abnormal].mean()), "false_alarms": false_alarms,
            "missed_abnormal": int(abnormal.sum()) - caught, "precision": caught / (caught + false_alarms),
            "f1": 2 * caught / (caught + false_alarms + int(abnormal.sum()))}


def load_scores(name):
    with np.load(os.path.join(REPO_ROOT, RUN, f"{name}_predictions.npz")) as z:
        return abnormal_score(z["int8_probs"]), aami_class(z["symbols"].astype(object))


def final_model_checks(threshold):
    from final_checks import check_final_models
    from train import CV_FOLDS

    with tempfile.TemporaryDirectory() as tmp:
        for name in ("model_int8.tflite", "rr_norm.json"):
            shutil.copy(os.path.join(REPO_ROOT, RUN, name), tmp)
        with open(os.path.join(tmp, "threshold.json"), "w") as f:
            json.dump({"threshold": threshold}, f)
        row = check_final_models(os.path.join(REPO_ROOT, "data"), {("separate", 42): tmp}, CV_FOLDS[4]).iloc[0]
    return {"unused_normal_rate": float(row["unused_normal_rate"]), "stop_normal_rate": float(row["stop_normal_rate"]),
            "train_accuracy": float(row["train_accuracy"]), "passed": bool(row["passed"])}


def main():
    oof = load_scores("oof")
    threshold = demo_threshold(*oof)
    out = {"threshold": threshold, "model": RUN,
           "source": f"{V_TARGET:.0%} of V beats flagged in the pooled DS1 OOF INT8 scores, rounded down to 0.01",
           "note": "The model and the 95% target were chosen after seeing DS2 results.",
           "ds1_oof": describe(*oof, threshold), "ds2_descriptive": describe(*load_scores("ds2"), threshold),
           "final_model_checks": final_model_checks(threshold)}
    path = os.path.join(REPO_ROOT, OUT)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["final_model_checks"]["passed"] else 1)


if __name__ == "__main__":
    main()
