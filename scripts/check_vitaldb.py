#!/usr/bin/env python
"""VitalDB Arrhythmia Database: are its beat labels and ECGs fit for a final test? No model is loaded or scored.

Limits were fixed in diagnosis.md, "VitalDB label check design", before the full run:
  1. Every label file matches PhysioNet's SHA-256 list.
  2. Alignment, per recording: in each of six equal parts, the shift that puts the labels on the most QRS energy is at
     most 8 samples (22 ms), and so is the median distance from a label to the largest peak within 150 ms.
     At most 1% of the labelled ECG is missing. Recordings that fail are dropped; more than 48 of 482 fails the check.
  3. Amplitude: the median over recordings of the median QRS peak is within the range of DS1's records.
  4. After the drops, at least 50 patients have 20 or more V beats, and no patient has over 10% of the V beats. AF and
     poor-signal beats don't count.

The ECG comes from VitalDB's .vital files, as in the dataset authors' code. The web API's CSV tracks start their clock at
another moment, which moves the labels by up to a second.

Caches each recording's labelled part under <data-dir>/vitaldb at 360 Hz, so an interrupted run can be restarted.
Writes <out-dir>/vitaldb_checks.md and vitaldb_records.csv. Exits with 1 if a check fails.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import os
import sys
import tempfile
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))

from analyze_splits import df_to_md  # noqa: E402
from check_incart import MAX_OFFSET, qrs_peaks, record_row  # noqa: E402
from ecg.data import FS  # noqa: E402
from ecg.features import NSV_CLASSES, bandpass_filter, resample_record  # noqa: E402

LABELS_URL = "https://physionet.org/content/vitaldb-arrhythmia/get-zip/1.0.0/"
VITAL_URL = "https://api.vitaldb.net/{case}.vital"
VITAL_FS, TRACK = 500, "SNUADC/ECG_II"
PADDING = 10  # seconds kept on each side of the labelled part
PARTS, SEARCH_SHIFT = 6, 432  # samples: 1.2 s, more than one beat
MAX_MISSING, MAX_DROPPED = 0.01, 48
MIN_V_BEATS, MIN_V_PATIENTS, MAX_V_SHARE = 20, 50, 0.10
AF = "AFIB/AFL"


def ensure_labels(db_dir):
    """Download the label files once, and return the names of those that differ from SHA256SUMS.txt."""
    sums = os.path.join(db_dir, "SHA256SUMS.txt")
    if not os.path.exists(sums):
        with urllib.request.urlopen(LABELS_URL, timeout=120) as r:
            archive = zipfile.ZipFile(io.BytesIO(r.read()))
        os.makedirs(os.path.join(db_dir, "Annotation_Files"), exist_ok=True)
        for name in sorted(archive.namelist(), key=lambda n: n.endswith("SHA256SUMS.txt")):
            parts = name.split("/")[1:]
            if parts[-1:] != [""]:
                with open(os.path.join(db_dir, *parts), "wb") as f:
                    f.write(archive.read(name))
    bad = []
    with open(sums) as f:
        for digest, name in (line.split(maxsplit=1) for line in f if line.strip()):
            path = os.path.join(db_dir, name.strip())
            if not os.path.exists(path):
                bad.append(name.strip())
                continue
            with open(path, "rb") as label_file:
                if hashlib.sha256(label_file.read()).hexdigest() != digest:
                    bad.append(name.strip())
    return bad


def load_labels(db_dir, case):
    """The N, S and V beats of one recording: time in seconds, symbol, whether in AF, whether the signal is poor."""
    df = pd.read_csv(os.path.join(db_dir, "Annotation_Files", f"Annotation_file_{case}.csv"), low_memory=False)
    df = df[df["beat_type"].isin(NSV_CLASSES)]
    return pd.DataFrame({"time": df["time_second"].astype(float), "symbol": df["beat_type"],
                         "af": df["rhythm_label"] == AF,
                         "poor": df["bad_signal_quality"].astype(str) == "True"}).reset_index(drop=True)


def read_vital(path):
    import vitaldb

    return vitaldb.VitalFile(path, [TRACK]).to_numpy([TRACK], 1 / VITAL_FS)[:, 0].astype(float)


def cached_ecg(db_dir, case, times):
    """(ECG at FS, label samples, missing fraction, SHA-256 of the .vital file) of the labelled part."""
    path = os.path.join(db_dir, "ecg", f"{case}.npz")
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            vital = os.path.join(tmp, f"{case}.vital")
            urllib.request.urlretrieve(VITAL_URL.format(case=case), vital)
            with open(vital, "rb") as f:
                digest = hashlib.sha256(f.read()).hexdigest()
            raw = read_vital(vital)
        first = max(0, int((times.min() - PADDING) * VITAL_FS))
        part = raw[first:int((times.max() + PADDING) * VITAL_FS)]
        missing = np.isnan(part)
        samples = np.round(times * VITAL_FS).astype(int) - first
        ecg, samples = resample_record(np.where(missing, 0.0, part), samples, VITAL_FS, FS)
        np.savez(path + ".tmp.npz", ecg=ecg.astype(np.float32), samples=samples, missing=missing.mean(), sha256=digest)
        os.replace(path + ".tmp.npz", path)
    with np.load(path) as z:
        return z["ecg"].astype(float), z["samples"], float(z["missing"]), str(z["sha256"])


def shift_profile(energy, samples):
    """Mean QRS energy under the labels for every shift from -SEARCH_SHIFT to SEARCH_SHIFT."""
    inside = samples[(samples >= SEARCH_SHIFT) & (samples < len(energy) - SEARCH_SHIFT)]
    return np.array([energy[inside + s].mean() for s in range(-SEARCH_SHIFT, SEARCH_SHIFT + 1)])


def part_shifts(ecg, samples):
    """(best shift of each part, highest energy over 200 ms away as a share of the best) for one recording."""
    energy = np.abs(bandpass_filter(ecg, FS, low=5.0, high=30.0))
    energy = np.minimum(energy, np.percentile(energy, 99.5))  # so that one artifact can't decide the shift
    shifts = [int(shift_profile(energy, p).argmax()) - SEARCH_SHIFT for p in np.array_split(samples, PARTS)]
    whole = shift_profile(energy, samples)
    far = np.abs(np.arange(-SEARCH_SHIFT, SEARCH_SHIFT + 1) - (whole.argmax() - SEARCH_SHIFT)) > 0.2 * FS
    return shifts, float(whole[far].max() / whole.max())


def case_row(db_dir, case, patient):
    labels = load_labels(db_dir, case)
    ecg, samples, missing, digest = cached_ecg(db_dir, case, labels["time"].to_numpy())
    good, clear = ~labels["poor"].to_numpy(), (~labels["poor"] & ~labels["af"]).to_numpy()
    symbols = labels["symbol"].to_numpy()
    shifts, runner_up = part_shifts(ecg, samples[good])
    row = record_row(str(case), ecg, samples[good], symbols[good], FS)
    v = good & (symbols == "V")
    v_offset = float(np.median(qrs_peaks(bandpass_filter(ecg, FS), samples[v], symbols[v])[0])) if v.any() else np.nan
    counts = {f"{c}_usable": int((symbols[clear] == c).sum()) for c in NSV_CLASSES}
    worst = max(shifts, key=abs)
    kept = abs(worst) <= MAX_OFFSET and abs(row["median_offset"]) <= MAX_OFFSET and missing <= MAX_MISSING
    return row | counts | {"patient": patient, "worst_shift": worst, "runner_up": runner_up, "v_median_offset": v_offset,
                           "missing": missing, "vital_sha256": digest, "kept": kept}


def summarize(records, ds1_peaks, bad):
    kept = records[records["kept"]]
    v = kept.groupby("patient")["V_usable"].sum()
    peak, low, high = kept["qrs_peak_mV"].median(), min(ds1_peaks), max(ds1_peaks)
    dropped, enough = len(records) - len(kept), int((v >= MIN_V_BEATS).sum())
    return pd.DataFrame([
        ("1 label files", f"{len(bad)} differ from PhysioNet's list", not bad),
        ("2 alignment", f"{dropped} of {len(records)} recordings dropped (limit {MAX_DROPPED})", dropped <= MAX_DROPPED),
        ("3 amplitude", f"median QRS peak {peak:.2f} mV, DS1 {low:.2f}-{high:.2f}", bool(low <= peak <= high)),
        ("4 enough V", f"{enough} patients with {MIN_V_BEATS}+ V beats (at least {MIN_V_PATIENTS}); largest share "
                       f"{v.max() / v.sum():.1%} (at most {MAX_V_SHARE:.0%})",
         bool(enough >= MIN_V_PATIENTS and v.max() / v.sum() <= MAX_V_SHARE)),
    ], columns=["check", "result", "passed"])


def ds1_qrs_peaks(data_dir):
    from ecg import data
    from train import DS1_RECORDS

    rows = []
    for rec in DS1_RECORDS:
        record, ann = data.load_record(rec, data_dir)
        rows.append(record_row(rec, record.p_signal[:, data.lead_index(record.sig_name)], ann.sample, ann.symbol,
                               record.fs)["qrs_peak_mV"])
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--out-dir", default=os.path.join("artifacts", "dechazal", "vitaldb"))
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    db_dir = os.path.join(args.data_dir, "vitaldb")
    bad = ensure_labels(db_dir)
    cases = pd.read_csv(os.path.join(db_dir, "metadata.csv"))
    with ThreadPoolExecutor(args.workers) as pool:
        jobs = [pool.submit(case_row, db_dir, c, p) for c, p in zip(cases["case_id"], cases["subjectid"])]
        rows = []
        for i, job in enumerate(jobs, 1):
            rows.append(job.result())
            if i % 50 == 0:
                print(f"{i}/{len(jobs)}", flush=True)
    records = pd.DataFrame(rows)
    checks = summarize(records, ds1_qrs_peaks(args.data_dir), bad)

    os.makedirs(args.out_dir, exist_ok=True)
    records.to_csv(os.path.join(args.out_dir, "vitaldb_records.csv"), index=False)
    dropped = records.loc[~records["kept"], ["record_id", "worst_shift", "median_offset", "missing", "qrs_peak_mV",
                                             "N_usable", "S_usable", "V_usable"]]
    with open(os.path.join(args.out_dir, "vitaldb_checks.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(["# VitalDB label check", "",
                           "Limits: diagnosis.md, \"VitalDB label check design\". Code: `scripts/check_vitaldb.py`.", "",
                           df_to_md(checks), "", "## Dropped recordings", "", df_to_md(dropped), ""]))
    print(checks.to_string(index=False))
    sys.exit(0 if checks["passed"].all() else 1)


if __name__ == "__main__":
    main()
