"""MIT-BIH and INCART data acquisition/caching and dataset assembly."""
from __future__ import annotations

import os
import re

import numpy as np
import wfdb

from . import features

DB_NAME = "mitdb"
# The lead the model is trained on. MIT-BIH usually stores it in channel 0, but not always (114 has V5 there).
LEAD = "MLII"
FS = 360  # MIT-BIH's sampling rate, which the features assume

# St. Petersburg INCART, training data only (Stage 2 item 6): 75 records of 32 patients, 257 Hz, 12 leads.
INCART_DB = "incartdb"
INCART_LEAD = "II"
INCART_RECORDS = [f"I{i:02d}" for i in range(1, 76)]
INCART_EXCLUDED = ("I17", "I69", "I74", "I75")  # failed scripts/check_incart.py's alignment check


def ensure_mitdb_cached(data_dir, record_ids):
    """Download only the given records into <data_dir>/mitdb if not already present."""
    return _ensure_cached(DB_NAME, data_dir, record_ids)


def _ensure_cached(db_name, data_dir, record_ids):
    db_dir = os.path.join(data_dir, db_name)
    os.makedirs(db_dir, exist_ok=True)

    missing = [
        rec for rec in record_ids
        if not os.path.exists(os.path.join(db_dir, f"{rec}.dat"))
    ]
    if missing:
        wfdb.dl_database(db_name, dl_dir=db_dir, records=missing)

    return db_dir


def load_record(record_id, data_dir):
    db_dir = os.path.join(data_dir, DB_NAME)
    record_path = os.path.join(db_dir, record_id)
    record = wfdb.rdrecord(record_path)
    annotation = wfdb.rdann(record_path, extension="atr")
    return record, annotation


def lead_index(sig_names, lead=LEAD):
    """Channel index of `lead` in a record's signal names; ValueError if the record doesn't have it."""
    names = list(sig_names)
    if lead not in names:
        raise ValueError(f"lead {lead!r} not in {names}")
    return names.index(lead)


def build_dataset(record_list, data_dir, max_normal_per_record=None, augment=False, seed=None,
                  return_symbols=False, rr_from_all_annotations=False, lead=LEAD,
                  rr_lookback=features.RR_LOOKBACK):
    """Load, filter, and feature-extract every usable beat across `record_list`.

    Returns (X_spec, X_rr, y, record_ids) as arrays, all aligned beat-for-beat.
    `record_ids` is new relative to the original notebook -- needed for per-record metrics.
    `return_symbols=True` appends each beat's annotation symbol as a fifth array.
    `rr_from_all_annotations=True` reproduces the pre-fix R-R features (see extract_beats_from_record).
    `lead` picks the channel by signal name; `lead=None` reproduces the pre-fix behavior of always reading
    channel 0, which for record 114 is V5 instead of MLII.
    `rr_lookback`: intervals averaged into `local_mean_rr` (see extract_beats_from_record).
    """
    ensure_mitdb_cached(data_dir, record_list)
    rng = np.random.default_rng(seed)

    spec_list, rr_list, y_list, record_id_list, symbol_list = [], [], [], [], []

    for rec in record_list:
        try:
            record, annotation = load_record(rec, data_dir)
        except ValueError:
            continue

        fs = record.fs
        channel = 0 if lead is None else lead_index(record.sig_name, lead)
        filtered = features.bandpass_filter(record.p_signal[:, channel], fs)

        specs, rrs, ys, rec_ids, syms = features.extract_beats_from_record(
            filtered,
            fs,
            annotation.sample,
            annotation.symbol,
            rec,
            max_normal=max_normal_per_record,
            augment=augment,
            rng=rng,
            rr_from_all_annotations=rr_from_all_annotations,
            rr_lookback=rr_lookback,
        )
        spec_list.extend(specs)
        rr_list.extend(rrs)
        y_list.extend(ys)
        record_id_list.extend(rec_ids)
        symbol_list.extend(syms)

    X_spec = np.array(spec_list, dtype=np.float32)[..., np.newaxis]
    X_rr = np.array(rr_list, dtype=np.float32)
    y = np.array(y_list, dtype=np.int32)
    record_ids = np.array(record_id_list, dtype=object)

    if return_symbols:
        return X_spec, X_rr, y, record_ids, np.array(symbol_list, dtype=object)
    return X_spec, X_rr, y, record_ids


def load_incart_record(record_id, data_dir):
    """(signal, annotation samples, symbols, patient) of INCART lead II, resampled to FS."""
    path = os.path.join(data_dir, INCART_DB, record_id)
    record, annotation = wfdb.rdrecord(path), wfdb.rdann(path, extension="atr")
    channel = lead_index(record.sig_name, INCART_LEAD)
    raw, samples = features.resample_record(record.p_signal[:, channel], annotation.sample, record.fs, FS)
    patient = re.search(r"patient (\d+)", " ".join(record.comments))
    if patient is None:
        raise ValueError(f"no patient number in {record_id}'s header")
    return raw, samples, annotation.symbol, f"{INCART_DB}/patient{patient[1]}"


def build_incart_dataset(data_dir, augment=False, seed=None, rr_lookback=features.RR_LOOKBACK,
                         record_list=None):
    """(X_spec, X_rr, symbols, record_ids, patients) of every usable INCART beat, aligned beat-for-beat. With
    `augment`, each beat's jittered copy follows it, as in build_dataset. Record ids look like incartdb/I01."""
    if record_list is None:
        record_list = [r for r in INCART_RECORDS if r not in INCART_EXCLUDED]
    _ensure_cached(INCART_DB, data_dir, record_list)
    rng = np.random.default_rng(seed)
    specs, rrs, symbols, record_ids, patients = [], [], [], [], []
    for rec in record_list:
        raw, samples, syms, patient = load_incart_record(rec, data_dir)
        spec, rr, _, ids, kept = features.extract_beats_from_record(
            features.bandpass_filter(raw, FS), FS, samples, syms, f"{INCART_DB}/{rec}",
            augment=augment, rng=rng, rr_lookback=rr_lookback)
        specs.append(np.array(spec, dtype=np.float32))
        rrs.append(np.array(rr, dtype=np.float32))
        symbols += kept
        record_ids += ids
        patients += [patient] * len(kept)
    return (np.concatenate(specs)[..., np.newaxis], np.concatenate(rrs), np.array(symbols, dtype=object),
            np.array(record_ids, dtype=object), np.array(patients, dtype=object))
