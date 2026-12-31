#!/usr/bin/env python
"""The final model's one VitalDB test (diagnosis.md, "Final VitalDB test design").

Without --test no model sees VitalDB. It sets the candidate's threshold from MIT-BIH, runs the final-model checks on
MIT-BIH, counts VitalDB's usable beats and writes <out-dir>/candidate.json.
With --test it scores VitalDB once, for the candidate and, as a reference, the demo model. It refuses unless the checks
passed, candidate.json and this script are committed, the model files are unchanged, and vitaldb_results.json is absent.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))

from check_vitaldb import AF, PADDING, VITAL_FS, cached_ecg, load_labels  # noqa: E402
from demo_threshold import RUN as DEMO_RUN  # noqa: E402
from demo_threshold import describe  # noqa: E402
from ecg.data import FS  # noqa: E402
from ecg.features import (  # noqa: E402
    SYMBOL_MAP, WINDOW_SIZE, aami_class, apply_rr_normalizer, bandpass_filter, beat_annotation_mask,
    extract_beats_from_record, valid_rr_mask,
)
from final_mitbih import MAX_N_FLAGGED, MIN_TRAIN_ACCURACY, passes, patient_intervals, read_json, write_json  # noqa: E402

SEED = 43
RUN = os.path.join("artifacts", "dechazal", "final_mitbih", "cv", f"bn_folded_seed{SEED}")
DEMO_THRESHOLD = os.path.join("artifacts", "dechazal", "demo", "threshold.json")
RECORDS = os.path.join("artifacts", "dechazal", "vitaldb", "vitaldb_records.csv")
MIN_RR, MAX_RR = 0.2, 3.0  # seconds: a longer or shorter interval isn't between two neighboring beats
BREAK, SYMBOLS = "!", {"N": "N", "S": "S", "V": "V", "U": "Q"}


def threshold_at_false_alarms(score, aami, limit=MAX_N_FLAGGED):
    """Lowest threshold in steps of 0.01 that flags at most `limit` of the normal beats."""
    normal = score[aami == "N"]
    return next(t / 100 for t in range(101) if (normal > t / 100).mean() <= limit)


def annotations(df):
    """(times, symbols, AF, poor signal) of one label file. A BREAK marks every row without a beat, such as noise, and
    every interval outside MIN_RR to MAX_RR, so that no R-R interval spans one."""
    times = df["time_second"].astype(float).to_numpy()
    symbols = df["beat_type"].map(SYMBOLS).fillna(BREAK).to_numpy(dtype=object)
    af, poor = (df["rhythm_label"] == AF).to_numpy(), (df["bad_signal_quality"].astype(str) == "True").to_numpy()
    rr = np.diff(times)
    gaps = np.flatnonzero((rr < MIN_RR) | (rr > MAX_RR)) + 1
    return (np.insert(times, gaps, times[gaps - 1]), np.insert(symbols, gaps, BREAK), np.insert(af, gaps, False),
            np.insert(poor, gaps, False))


def usable(symbols, samples, length):
    """Annotation index of every beat extract_beats_from_record keeps."""
    positions = np.flatnonzero(beat_annotation_mask(symbols))
    valid, half = valid_rr_mask(symbols, positions), WINDOW_SIZE // 2
    inner = positions[1:-1][valid[:-1] & valid[1:]]
    return np.array([i for i in inner if symbols[i] in SYMBOL_MAP and half <= samples[i] < length - half], dtype=int)


def early_beats(times, symbols):
    """Per annotation: is it a beat whose R-R interval is under 0.9 of the median of the 3 to 10 intervals before it?"""
    positions, early = np.flatnonzero(beat_annotation_mask(symbols)), np.zeros(len(symbols), dtype=bool)
    rr, valid, start = np.diff(times[positions]), valid_rr_mask(symbols, positions), 0
    for j in range(len(rr)):
        if not valid[j]:
            start = j + 1
        elif j - start >= 3:
            early[positions[j + 1]] = rr[j] < 0.9 * np.median(rr[max(start, j - 10):j])
    return early


def case_beats(db_dir, case, rng=None):
    """(X_spec, X_rr, table) of one recording's usable beats, without those in poor signal. With `rng`, each beat's
    jittered copy follows it."""
    df = pd.read_csv(os.path.join(db_dir, "Annotation_Files", f"Annotation_file_{case}.csv"), low_memory=False)
    times, symbols, af, poor = annotations(df)
    labelled = load_labels(db_dir, case)["time"].to_numpy()
    ecg, cached, _, _ = cached_ecg(db_dir, case, labelled)
    first = max(0, int((labelled.min() - PADDING) * VITAL_FS))
    samples = np.round((np.round(times * VITAL_FS) - first) * FS / VITAL_FS).astype(int)
    if np.abs(samples[np.isin(symbols, list("NSV"))] - cached).max() > 1:
        raise ValueError(f"case {case}: label samples differ from the checked ones")
    spec, rr, _, _, kept = extract_beats_from_record(bandpass_filter(ecg, FS), FS, samples, symbols, str(case),
                                                  augment=rng is not None, rng=rng)
    rows = np.repeat(usable(symbols, samples, len(ecg)), 1 if rng is None else 2)
    if list(symbols[rows]) != kept:
        raise ValueError(f"case {case}: usable beats differ from the extracted ones")
    good = ~poor[rows]
    rhythm = dict(zip(df["time_second"].astype(float), df["rhythm_label"].fillna("")))
    table = pd.DataFrame({"case": case, "symbol": symbols[rows], "af": af[rows],
                          "rhythm": [rhythm[t] for t in times[rows]],
                          "early": early_beats(times, symbols)[rows]})[good].reset_index(drop=True)
    if not good.any():
        return None, None, table
    return np.array(spec, dtype=np.float32)[good][..., np.newaxis], np.array(rr, dtype=np.float32)[good], table


def score_case(db_dir, case, runs):
    """The usable beats of one recording, with each run's INT8 abnormal score."""
    X_spec, X_rr, table = case_beats(db_dir, case)
    if runs and len(table):
        from ecg.evaluate import abnormal_score, predict_tflite

        for name, run in runs.items():
            norm = read_json(os.path.join(run, "rr_norm.json"))
            table[name] = abnormal_score(predict_tflite(os.path.join(run, "model_int8.tflite"), X_spec,
                                                        apply_rr_normalizer(X_rr, norm["mean"], norm["std"])))
    return table


def score_cases(db_dir, runs, workers):
    records = pd.read_csv(os.path.join(REPO_ROOT, RECORDS))
    records = records[records["kept"]]
    cases = records["record_id"].tolist()
    with ProcessPoolExecutor(workers) as pool:
        tables = list(pool.map(score_case, [db_dir] * len(cases), cases, [runs] * len(cases), chunksize=4))
    beats = pd.concat([t for t in tables if len(t)], ignore_index=True)
    beats["patient"] = beats["case"].map(records.set_index("record_id")["patient"])
    return beats


def results(beats, thresholds):
    """The scored part is every beat outside AF. AF is reported apart: VitalDB labels its beats S, MIT-BIH N."""
    main, af = beats[~beats["af"]], beats[beats["af"]]
    aami = aami_class(main["symbol"].to_numpy(dtype=object))
    out = {"beats": {c: int((aami == c).sum()) for c in "NSV"}, "patients": int(main["patient"].nunique()),
           "af_beats": {"V": int((af["symbol"] == "V").sum()), "other": int((af["symbol"] != "V").sum())}}
    for name, threshold in thresholds.items():
        score, af_flagged, af_v = main[name].to_numpy(), af[name] > threshold, af["symbol"] == "V"
        out[name] = {"threshold": threshold, **describe(score, aami, threshold),
                     **patient_intervals(score, aami, main["patient"].to_numpy(), threshold),
                     "af_V_flagged": float(af_flagged[af_v].mean()), "af_other_flagged": float(af_flagged[~af_v].mean())}
    return out


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def model_files(run):
    return {name: sha256(os.path.join(run, name)) for name in ("model_int8.tflite", "rr_norm.json")}


def committed(paths):
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", *paths], cwd=REPO_ROOT, capture_output=True)
    changed = subprocess.run(["git", "status", "--porcelain", "--", *paths], cwd=REPO_ROOT, capture_output=True)
    return tracked.returncode == 0 and changed.returncode == 0 and not changed.stdout.strip()


def prepare(args):
    from ecg.evaluate import abnormal_score
    from final_checks import check_final_models
    from train import MITBIH_ALWAYS_TRAIN, MITBIH_FOLDS, MITBIH_RECORDS

    with np.load(os.path.join(args.run, "oof_predictions.npz")) as z:
        score, aami = abnormal_score(z["int8_probs"]), aami_class(z["symbols"].astype(object))
    threshold = threshold_at_false_alarms(score, aami)
    final = check_final_models(args.data_dir, {("mitbih", SEED): args.run}, MITBIH_FOLDS[-1], records=MITBIH_RECORDS,
                               always_train=MITBIH_ALWAYS_TRAIN, thresholds={("mitbih", SEED): threshold},
                               max_rate=MAX_N_FLAGGED).iloc[0]
    beats = score_cases(os.path.join(args.data_dir, "vitaldb"), {}, args.workers)
    main = beats[~beats["af"]]
    row = {"seed": SEED, "threshold": threshold, "oof": describe(score, aami, threshold), "files": model_files(args.run),
           "unused_normal_rate": float(final["unused_normal_rate"]), "train_accuracy": float(final["train_accuracy"]),
           "vitaldb_beats": main["symbol"].value_counts().sort_index().to_dict(),
           "vitaldb_patients": int(main["patient"].nunique()), "vitaldb_af_beats": int(beats["af"].sum())}
    row["test_allowed"] = bool(row["unused_normal_rate"] <= MAX_N_FLAGGED and row["train_accuracy"] >= MIN_TRAIN_ACCURACY)
    os.makedirs(args.out_dir, exist_ok=True)
    write_json(os.path.join(args.out_dir, "candidate.json"), row)
    print(json.dumps(row, indent=2))
    return row["test_allowed"]


def test(args):
    path, candidate_path = (os.path.join(args.out_dir, n) for n in ("vitaldb_results.json", "candidate.json"))
    if os.path.exists(path):
        raise SystemExit("VitalDB was already scored: it is used once")
    if not os.path.exists(candidate_path):
        raise SystemExit(f"{candidate_path} is missing: run without --test first")
    candidate = read_json(candidate_path)
    if not candidate["test_allowed"]:
        raise SystemExit("the candidate failed its checks: VitalDB stays unused")
    if candidate["files"] != model_files(args.run):
        raise SystemExit("the model files changed since the checks")
    if not committed([os.path.abspath(candidate_path), os.path.abspath(__file__), os.path.join(REPO_ROOT, RECORDS)]):
        raise SystemExit("commit the candidate, this script and the kept recordings before the test")

    runs = {"candidate": args.run, "demo": os.path.join(REPO_ROOT, DEMO_RUN)}
    thresholds = {"candidate": candidate["threshold"], "demo": read_json(os.path.join(REPO_ROOT, DEMO_THRESHOLD))["threshold"]}
    beats = score_cases(os.path.join(args.data_dir, "vitaldb"), runs, args.workers)
    beats.to_pickle(os.path.join(args.data_dir, "vitaldb", "final_scores.pkl"))
    out = results(beats, thresholds)
    out["passed"] = passes(out["candidate"])
    rows = [beats.assign(model=n, flagged=beats[n] > t).groupby(["model", "patient", "af", "symbol"])["flagged"]
            .agg(["size", "sum"]).reset_index() for n, t in thresholds.items()]
    pd.concat(rows).to_csv(os.path.join(args.out_dir, "vitaldb_patients.csv"), index=False)
    write_json(path, out)
    print(json.dumps(out, indent=2))
    return out["passed"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", default=os.path.join(REPO_ROOT, RUN))
    parser.add_argument("--out-dir", default=os.path.join("artifacts", "dechazal", "final_vitaldb"))
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--test", action="store_true", help="Score VitalDB, once.")
    args = parser.parse_args()
    sys.exit(0 if (test if args.test else prepare)(args) else 1)


if __name__ == "__main__":
    main()
