#!/usr/bin/env python
"""Stage 2 item 6: the five checks on INCART that must pass before any training on it (read-only).

Limits were fixed in diagnosis.md, "Stage 2 item 6 design":
  1. Every record file matches PhysioNet's SHA-256 list.
  2. Alignment: per record, the median distance from an annotation to the largest filtered peak within 150 ms is at
     most 8 samples (the training jitter). Records that fail go into data.INCART_EXCLUDED; more than 7 stops item 6.
  3. Lead: the final models of --cv-dir separate INCART's V from its N with a mean ROC-AUC of at least 0.80.
  4. Amplitude: the median over records of the median QRS peak is within the range of DS1's records.
  5. Every training view's class counts can be drawn with at most 35% of the S beats from one patient.

Writes <out-dir>/incart_checks.md and incart_records.csv. Exits with 1 if a check fails.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))

from analyze_splits import df_to_md  # noqa: E402
from ecg import cv  # noqa: E402
from ecg.features import (  # noqa: E402
    NSV_CLASSES, SYMBOL_MAP, aami_class, apply_rr_normalizer, bandpass_filter, nsv_labels,
)
from train import CV_FOLDS, DS1_RECORDS  # noqa: E402

SEARCH = 54  # samples: 150 ms at 360 Hz
MAX_OFFSET, MAX_DROPPED, MIN_V_AUC, MAX_S_SHARE = 8, 7, 0.80, 0.35
NORMALS_SCORED = 30000  # check 3 scores every V beat and this many random N beats


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    stage2 = os.path.join("artifacts", "dechazal", "stage2")
    parser.add_argument("--cv-dir", default=os.path.join(stage2, "item1_207_fix", "cv"))
    parser.add_argument("--out-dir", default=os.path.join(stage2, "item6"))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    parser.add_argument("--data-dir", default="data")
    return parser.parse_args()


def qrs_peaks(filtered, samples, symbols):
    """(offset, height) of the largest absolute value within SEARCH samples of each extractable beat."""
    centers = [s for s, sym in zip(samples, symbols) if sym in SYMBOL_MAP and SEARCH <= s < len(filtered) - SEARCH]
    windows = np.abs(np.stack([filtered[s - SEARCH:s + SEARCH + 1] for s in centers]))
    return windows.argmax(axis=1) - SEARCH, windows.max(axis=1)


def record_row(record_id, raw, samples, symbols, fs):
    offset, height = qrs_peaks(bandpass_filter(raw, fs), samples, symbols)
    classes = aami_class(np.asarray(symbols, dtype=object))
    return {"record_id": record_id, **{c: int((classes == c).sum()) for c in NSV_CLASSES},
            "median_offset": float(np.median(offset)), "within_8": float(np.mean(np.abs(offset) <= MAX_OFFSET)),
            "qrs_peak_mV": float(np.median(height))}


def bad_files(db_dir, records):
    """Record files that are missing or differ from SHA256SUMS.txt."""
    with open(os.path.join(db_dir, "SHA256SUMS.txt")) as f:
        expected = {name.strip(): digest for digest, name in (line.split(maxsplit=1) for line in f if line.strip())}

    def ok(name):
        path = os.path.join(db_dir, name)
        if name not in expected or not os.path.exists(path):
            return False
        with open(path, "rb") as f:
            return hashlib.sha256(f.read()).hexdigest() == expected[name]

    names = [f"{r}.{ext}" for r in records for ext in ("hea", "dat", "atr")]
    with ThreadPoolExecutor(8) as pool:
        return [name for name, good in zip(names, pool.map(ok, names)) if not good]


def v_auc(cv_dir, seeds, X_spec, X_rr, labels):
    from sklearn.metrics import roc_auc_score

    from ecg.evaluate import abnormal_score, predict_tflite

    normal, v = (np.flatnonzero(labels == NSV_CLASSES.index(c)) for c in ("N", "V"))
    rows = np.concatenate([np.random.default_rng(0).permutation(normal)[:NORMALS_SCORED], v])
    out = []
    for seed in seeds:
        run = os.path.join(cv_dir, f"bn_folded_seed{seed}")
        with open(os.path.join(run, "rr_norm.json")) as f:
            stats = json.load(f)
        probs = predict_tflite(os.path.join(run, "model_int8.tflite"), X_spec[rows],
                               apply_rr_normalizer(X_rr[rows], stats["mean"], stats["std"]))
        out.append(float(roc_auc_score(labels[rows] != 0, abnormal_score(probs))))
    return out


def draw_rows(ds1_symbols, ds1_records, labels, patients):
    """Per training view: the DS1 beats per class and the largest patient share of each class in a drawn sample."""
    fit = nsv_labels(ds1_symbols)
    views = [(f"fold {k}", m) for k, (m, _) in enumerate(cv.fold_masks(ds1_records, CV_FOLDS))]
    rows = []
    for name, mask in [*views, ("final", np.ones(len(fit), dtype=bool))]:
        counts = np.bincount(fit[mask], minlength=len(NSV_CLASSES))
        beats = cv.draw_evenly(labels, patients, counts, np.random.default_rng(0))
        row = {"view": name}
        for c, cls in enumerate(NSV_CLASSES):
            _, n = np.unique(patients[beats][labels[beats] == c].astype(str), return_counts=True)
            row |= {f"n_{cls}": int(n.sum()), f"{cls}_patients": len(n), f"{cls}_max_share": float(n.max() / n.sum())}
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    args = parse_args()
    from ecg import data

    db_dir = os.path.join(args.data_dir, data.INCART_DB)
    bad = bad_files(db_dir, data.INCART_RECORDS)
    if bad:
        sys.exit(f"Check 1 failed: {len(bad)} files missing or changed: {bad[:10]}")

    def incart_row(rec):
        raw, samples, symbols, patient = data.load_incart_record(rec, args.data_dir)
        return record_row(rec, raw, samples, symbols, data.FS) | {"patient": patient.split("patient")[1]}

    records = pd.DataFrame([incart_row(r) for r in data.INCART_RECORDS])
    ds1 = []
    for rec in DS1_RECORDS:
        record, ann = data.load_record(rec, args.data_dir)
        ds1.append(record_row(rec, record.p_signal[:, data.lead_index(record.sig_name)], ann.sample, ann.symbol,
                              record.fs))
    ds1 = pd.DataFrame(ds1)

    dropped = records.loc[records["median_offset"].abs() > MAX_OFFSET, "record_id"].tolist()
    kept = [r for r in data.INCART_RECORDS if r not in dropped]
    X_spec, X_rr, symbols, _, patients = data.build_incart_dataset(args.data_dir, record_list=kept)
    labels = nsv_labels(symbols)
    aucs = v_auc(args.cv_dir, args.seeds, X_spec, X_rr, labels)
    peak, low, high = records["qrs_peak_mV"].median(), ds1["qrs_peak_mV"].min(), ds1["qrs_peak_mV"].max()
    _, _, _, ds1_ids, ds1_symbols = data.build_dataset(DS1_RECORDS, args.data_dir, max_normal_per_record=600,
                                                       return_symbols=True)
    draws = draw_rows(ds1_symbols, ds1_ids, labels, patients)

    checks = pd.DataFrame([
        ("1 files", f"{3 * len(records)} files match", True),
        ("2 alignment", f"dropped {dropped or 'none'} (limit {MAX_DROPPED}); largest median offset "
                        f"{records['median_offset'].abs().max():.0f} samples", len(dropped) <= MAX_DROPPED),
        ("3 lead", f"V vs. N ROC-AUC {np.mean(aucs):.3f} (" + " / ".join(f"{a:.3f}" for a in aucs)
                   + f"), at least {MIN_V_AUC}", np.mean(aucs) >= MIN_V_AUC),
        ("4 amplitude", f"median QRS peak {peak:.2f} mV, DS1 {low:.2f}-{high:.2f}", low <= peak <= high),
        ("5 S spread", f"largest patient share of S {draws['S_max_share'].max():.2f}, at most {MAX_S_SHARE}",
         draws["S_max_share"].max() <= MAX_S_SHARE),
    ], columns=["check", "result", "passed"])
    if sorted(data.INCART_EXCLUDED) != sorted(dropped):
        print(f"Set data.INCART_EXCLUDED to {tuple(dropped)}")

    os.makedirs(args.out_dir, exist_ok=True)
    records.to_csv(os.path.join(args.out_dir, "incart_records.csv"), index=False)
    lines = ["# INCART checks before training", "",
             "Limits: diagnosis.md, \"Stage 2 item 6 design\". Code: `scripts/check_incart.py`.", "",
             df_to_md(checks), "", "## Beats drawn per training view (before jitter copies)", "", df_to_md(draws), "",
             "## INCART records", "", df_to_md(records), "", "## DS1 records, for comparison", "", df_to_md(ds1), ""]
    with open(os.path.join(args.out_dir, "incart_checks.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(checks.to_string(index=False))
    sys.exit(0 if checks["passed"].all() else 1)


if __name__ == "__main__":
    main()
