#!/usr/bin/env python
"""Stage 2 item 5: false positives on normal beats by annotated rhythm (read-only, no training).

Uses train_cv.py runs with --classes nsv --normalize-rr. The design, fixed before any result, is in diagnosis.md,
"Stage 2 item 5 design". Every beat gets the latest rhythm annotation at or before it. For each seed, record and
rhythm group:
  1. The share of normal beats flagged abnormal, on the DS1 out-of-fold (OOF) pool and on DS2 (final models), at the
     seed's selected threshold (`selected`) and at its threshold for 0.90 OOF abnormal recall (`recall90`).
  2. The same beats rescored with regular timing (`regular_timing`) and an unchanged spectrogram. Each OOF beat is
     rescored by the fold model that didn't train on its record.
  3. Record-level false positives of --history runs, from their saved files.

An AF or flutter group has an excess if its mean false-positive rate over seeds is above the sinus rate by more than
the larger of the two seed stds. The sinus rate is the record's own if it has sinus beats, otherwise that of the other
records pooled. DS2 numbers are descriptive and never used for a choice.

The script stops if its beats don't match build_dataset or the saved OOF rows, if a rescored OOF beat differs from its
saved INT8 score, or if DS2 false positives per record differ from per_record_metrics.csv.

Writes <out-dir>/rhythm_fp.md, rhythm_fp_seeds.csv, rhythm_fp_summary.csv, rhythm_fp_controls.csv and
rhythm_fp_history.csv.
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
from compare_oof import operating_point  # noqa: E402
from ecg.features import (  # noqa: E402
    SYMBOL_MAP, WINDOW_SIZE, aami_class, apply_rr_normalizer, beat_annotation_mask, valid_rr_mask,
)
from train import CV_FOLDS, DS1_RECORDS, DS2_RECORDS  # noqa: E402

RHYTHM_GROUPS = {"(AFIB": "AF", "(AFL": "flutter", "(N": "sinus"}  # every other rhythm is "other"
IRREGULAR = ("AF", "flutter")
HISTORY_RECORDS = {"OOF": ["203"], "DS2": ["202", "219", "222"]}
STAGE2 = os.path.join("artifacts", "dechazal", "stage2")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cv-dir", default=os.path.join(STAGE2, "item1_207_fix", "cv"))
    parser.add_argument("--out-dir", default=os.path.join(STAGE2, "item5"))
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    parser.add_argument("--history", nargs="*", metavar="LABEL=CV_DIR", default=[
        "stage1=" + os.path.join("artifacts", "dechazal", "cv"),
        "step1b=" + os.path.join(STAGE2, "step1b_mlii", "cv"),
        "item1=" + os.path.join(STAGE2, "item1_207_fix", "cv"),
    ])
    parser.add_argument("--history-seeds", nargs="+", type=int, default=[42, 43, 44])
    parser.add_argument("--data-dir", default="data")
    return parser.parse_args()


# ---------------------------------------------------------------- pure helpers (tested)

def rhythm_groups(ann_samples, aux_notes, beat_samples):
    """Group of the latest rhythm annotation (aux note starting with "(") at or before each beat; "other" before
    the first one."""
    notes = [(s, note.rstrip("\0")) for s, note in zip(ann_samples, aux_notes) if note.startswith("(")]
    starts = np.array([s for s, _ in notes], dtype=int)
    groups = np.array(["other"] + [RHYTHM_GROUPS.get(note, "other") for _, note in notes], dtype=object)
    return groups[np.searchsorted(starts, beat_samples, side="right")]


def regular_timing(X_rr):
    """The raw R-R features of the same beats in a regular rhythm: `pre_rr` and `post_rr` equal to the beat's own
    `local_mean_rr`, and both ratios 1."""
    out = np.ones_like(X_rr)
    out[:, :3] = np.asarray(X_rr)[:, 2:3]
    return out


def exceeds(rates, reference):
    """Mean over seeds above the reference's by more than the larger seed std."""
    rates, reference = np.asarray(rates, dtype=float), np.asarray(reference, dtype=float)
    return bool(rates.mean() - reference.mean() > max(rates.std(ddof=1), reference.std(ddof=1)))


def count_groups(beats, score, call, score_regular, threshold):
    """Per record and rhythm group, plus record "all": normal beats, false positives (by called class), false
    positives gone and new ones under regular timing, and S and V beats flagged."""
    n, flagged, regular = (beats["aami"] == "N").to_numpy(), score > threshold, score_regular > threshold
    s, v = (beats["aami"] == "S").to_numpy(), (beats["aami"] == "V").to_numpy()
    columns = pd.DataFrame({
        "record_id": beats["record_id"], "group": beats["group"], "n_N": n, "fp": n & flagged,
        "fp_as_S": n & (call == "S"), "fp_as_V": n & (call == "V"), "fp_gone_regular": n & flagged & ~regular,
        "fp_new_regular": n & ~flagged & regular, "n_S": s, "S_flagged": s & flagged,
        "S_lost_regular": s & flagged & ~regular, "n_V": v, "V_flagged": v & flagged,
        "V_lost_regular": v & flagged & ~regular,
    })
    per_record = columns.groupby(["record_id", "group"]).sum().reset_index()
    pooled = columns.drop(columns="record_id").groupby("group").sum().reset_index().assign(record_id="all")
    return pd.concat([per_record, pooled], ignore_index=True)


def summarize(seeds_df):
    """One row per dataset, threshold, record and AF/flutter group: rate against its sinus reference, `excess`,
    and the share of false positives gone under regular timing (seeds without false positives are left out)."""
    rows = []
    for (dataset, kind), d in seeds_df.groupby(["dataset", "threshold_kind"], sort=False):
        sinus = d[d["group"] == "sinus"]
        for (record, group), g in d[d["group"].isin(IRREGULAR)].groupby(["record_id", "group"]):
            if g["n_N"].iloc[0] == 0:
                continue
            g = g.sort_values("seed")
            own = sinus[(sinus["record_id"] == record) & (sinus["n_N"] > 0)]
            ref = (own if len(own) else sinus[sinus["record_id"] == "all"]).sort_values("seed")
            rate, ref_rate = (g["fp"] / g["n_N"]).to_numpy(), (ref["fp"] / ref["n_N"]).to_numpy()
            gone = (g["fp_gone_regular"] / g["fp"].where(g["fp"] > 0)).to_numpy(float)
            rows.append({
                "dataset": dataset, "threshold_kind": kind, "record_id": record, "group": group,
                "n_N": int(g["n_N"].iloc[0]), "fp_by_seed": " / ".join(map(str, g["fp"])),
                "fp_rate": rate.mean(), "fp_rate_std": rate.std(ddof=1),
                "sinus_from": "same record" if len(own) and record != "all" else "pooled",
                "sinus_rate": ref_rate.mean(), "sinus_rate_std": ref_rate.std(ddof=1),
                "excess": exceeds(rate, ref_rate), "called_S": g["fp_as_S"].sum() / max(g["fp"].sum(), 1),
                "gone_regular": np.nanmean(gone) if np.isfinite(gone).any() else np.nan,
                "seeds_with_fp": int(np.isfinite(gone).sum()),
            })
    return pd.DataFrame(rows)


def controls(seeds_df):
    """Regular timing on beats that should mostly keep their call (unflagged sinus normals, and flagged V, which the
    model finds by shape) or lose it (flagged S, which it finds by timing)."""
    d = seeds_df[seeds_df["record_id"] == "all"]
    sinus = d[d["group"] == "sinus"].assign(quiet=lambda x: x["n_N"] - x["fp"])
    keys = ["dataset", "threshold_kind", "seed"]
    out = sinus.set_index(keys)[["fp_new_regular", "quiet"]].join(d.groupby(keys)[
        ["S_lost_regular", "S_flagged", "V_lost_regular", "V_flagged"]].sum())
    out["sinus_newly_flagged"] = out["fp_new_regular"] / out["quiet"]
    out["S_lost"] = out["S_lost_regular"] / out["S_flagged"]
    out["V_lost"] = out["V_lost_regular"] / out["V_flagged"]
    return out.reset_index()


# ---------------------------------------------------------------- data and models

def kept_beats(annotation, fs, sig_len):
    """Annotation indices and `pre_rr` of the beats extract_beats_from_record keeps, in its order."""
    samples, symbols = np.asarray(annotation.sample), annotation.symbol
    positions = np.flatnonzero(beat_annotation_mask(symbols))
    valid, rr, half = valid_rr_mask(symbols, positions), np.diff(samples[positions]) / fs, WINDOW_SIZE // 2
    kept = [(positions[j], rr[j - 1]) for j in range(1, len(positions) - 1)
            if symbols[positions[j]] in SYMBOL_MAP and valid[j - 1] and valid[j]
            and samples[positions[j]] - half >= 0 and samples[positions[j]] + half < sig_len]
    index, pre_rr = zip(*kept)
    return np.array(index), np.array(pre_rr)


def load_view(records, data_dir):
    """(X_spec, X_rr, beats) of build_dataset's uncapped view; `beats` has record_id, symbol, aami and group."""
    from ecg import data

    X_spec, X_rr, _, record_ids, symbols = data.build_dataset(records, data_dir, return_symbols=True)
    frames, pre_rr = [], []
    for rec in records:
        record, annotation = data.load_record(rec, data_dir)
        index, pre = kept_beats(annotation, record.fs, record.sig_len)
        frames.append(pd.DataFrame({
            "record_id": rec, "symbol": np.asarray(annotation.symbol)[index],
            "group": rhythm_groups(annotation.sample, annotation.aux_note, np.asarray(annotation.sample)[index])}))
        pre_rr.append(pre)
    beats = pd.concat(frames, ignore_index=True)
    require(np.array_equal(beats["record_id"], record_ids.astype(str))
            and np.array_equal(beats["symbol"], symbols.astype(str))
            and np.array_equal(np.concatenate(pre_rr).astype(np.float32), X_rr[:, 0]),
            "rhythm rows don't match build_dataset")
    beats["aami"] = aami_class(beats["symbol"].to_numpy())
    return X_spec, X_rr, beats


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def read_json(*parts):
    with open(os.path.join(*parts)) as f:
        return json.load(f)


def score(tflite_path, X_spec, X_rr, rr_norm):
    from ecg.evaluate import predict_tflite

    return predict_tflite(tflite_path, X_spec, apply_rr_normalizer(X_rr, rr_norm["mean"], rr_norm["std"]))


def seed_counts(run, seed, oof_view, ds2_view):
    from ecg.evaluate import abnormal_score, predicted_classes

    saved = np.load(os.path.join(run, "oof_predictions.npz"), allow_pickle=True)
    X_spec, X_rr, beats = oof_view
    record_ids = beats["record_id"].to_numpy()
    require(np.array_equal(saved["record_ids"].astype(str), record_ids)
            and np.array_equal(saved["symbols"].astype(str), beats["symbol"]), f"{run}: OOF rows aren't aligned")
    oof, oof_regular = np.empty((len(beats), 3), np.float32), np.empty((len(beats), 3), np.float32)
    for k, fold in enumerate(read_json(run, "folds.json")["folds"]):
        m = np.isin(record_ids, fold["records"])
        path = os.path.join(run, "folds", f"fold{k}_int8.tflite")
        oof[m] = score(path, X_spec[m], X_rr[m], fold["rr_norm"])
        oof_regular[m] = score(path, X_spec[m], regular_timing(X_rr[m]), fold["rr_norm"])
    require(np.array_equal(oof, saved["int8_probs"]), f"{run}: rescored OOF beats differ from the saved INT8 scores")

    X_te_spec, X_te_rr, te_beats = ds2_view
    path, rr_norm = os.path.join(run, "model_int8.tflite"), read_json(run, "rr_norm.json")
    ds2 = score(path, X_te_spec, X_te_rr, rr_norm)
    ds2_regular = score(path, X_te_spec, regular_timing(X_te_rr), rr_norm)

    thresholds = {
        "selected": float(read_json(run, "threshold.json")["threshold"]),
        "recall90": operating_point(beats["aami"].to_numpy(), abnormal_score(oof), 0.90)["threshold"],
    }
    rows = []
    for dataset, view, probs, regular in (("OOF", beats, oof, oof_regular), ("DS2", te_beats, ds2, ds2_regular)):
        for kind, threshold in thresholds.items():
            rows.append(count_groups(view, abnormal_score(probs), predicted_classes(probs, threshold),
                                     abnormal_score(regular), threshold)
                        .assign(dataset=dataset, seed=seed, threshold_kind=kind, threshold=threshold))
    counts = pd.concat(rows, ignore_index=True)

    mine = counts[(counts["dataset"] == "DS2") & (counts["threshold_kind"] == "selected")
                  & (counts["record_id"] != "all")].groupby("record_id")["fp"].sum()
    require(mine.to_dict() == saved_fp(run, "DS2").to_dict(), f"{run}: DS2 false positives differ from the saved ones")
    return counts


def saved_fp(run, dataset):
    """INT8 false positives per record at the run's own INT8 threshold, from its saved metrics."""
    name = {"DS2": "per_record_metrics.csv", "OOF": "oof_per_record_metrics.csv"}[dataset]
    df = pd.read_csv(os.path.join(run, name), dtype={"record_id": str})
    return df[df["model"] == "int8"].set_index("record_id")["fp"]


def history(args):
    rows = []
    for entry in args.history:
        label, _, cv_dir = entry.partition("=")
        for dataset, records in HISTORY_RECORDS.items():
            fps = [saved_fp(os.path.join(cv_dir, f"bn_folded_seed{s}"), dataset) for s in args.history_seeds]
            rows += [{"dataset": dataset, "record_id": r, "run": label, "fp_by_seed": " / ".join(str(f[r]) for f in fps),
                      "fp_mean": float(np.mean([f[r] for f in fps]))} for r in records]
    return pd.DataFrame(rows).sort_values(["dataset", "record_id"], kind="stable")


def rate_table(seeds_df):
    """Mean false-positive rate and S / V recall over seeds, per record with AF or flutter and pooled."""
    d = seeds_df[seeds_df["threshold_kind"] == "selected"]
    irregular = set(d.loc[d["group"].isin(IRREGULAR) & (d["n_N"] > 0), "record_id"])
    rows = []
    for (dataset, record, group), g in d[d["record_id"].isin(irregular)].groupby(["dataset", "record_id", "group"]):
        n = g[["n_N", "n_S", "n_V"]].iloc[0]
        rows.append({"dataset": dataset, "record_id": record, "group": group, "n_N": int(n["n_N"]),
                     "fp_mean": g["fp"].mean(), "fp_rate": g["fp"].mean() / n["n_N"] if n["n_N"] else np.nan,
                     "n_S": int(n["n_S"]), "S_flagged_mean": g["S_flagged"].mean(), "n_V": int(n["n_V"]),
                     "V_recall": g["V_flagged"].mean() / n["n_V"] if n["n_V"] else np.nan})
    return pd.DataFrame(rows)


def main():
    args = parse_args()
    X_spec, X_rr, beats = load_view(DS1_RECORDS, args.data_dir)
    pooled = beats["record_id"].isin([r for fold in CV_FOLDS for r in fold]).to_numpy()
    oof_view = X_spec[pooled], X_rr[pooled], beats[pooled].reset_index(drop=True)
    ds2_view = load_view(DS2_RECORDS, args.data_dir)

    frames = []
    for seed in args.seeds:
        frames.append(seed_counts(os.path.join(args.cv_dir, f"bn_folded_seed{seed}"), seed, oof_view, ds2_view))
        print(f"seed {seed}: OOF scores reproduced, DS2 false positives match", flush=True)
    seeds_df = pd.concat(frames, ignore_index=True)
    summary, control, past = summarize(seeds_df), controls(seeds_df), history(args)

    os.makedirs(args.out_dir, exist_ok=True)
    for name, df in (("seeds", seeds_df), ("summary", summary), ("controls", control), ("history", past)):
        df.to_csv(os.path.join(args.out_dir, f"rhythm_fp_{name}.csv"), index=False)
    lines = [
        "# False positives on normal beats by rhythm", "",
        f"Runs: `{args.cv_dir}`, seeds {' '.join(map(str, args.seeds))}, INT8. Definitions are in",
        "`scripts/rhythm_fp.py` and diagnosis.md, \"Stage 2 item 5 design\". DS2 is descriptive.", "",
        "## AF and flutter against sinus rhythm", "",
        "`excess`: the mean rate is above the sinus rate by more than the larger seed std. `called_S`: share of the",
        "false positives called S (the rest are called V). `gone_regular`: share no longer flagged with regular",
        "timing, mean over the seeds that have false positives.", "",
        df_to_md(summary), "",
        "## Regular-timing controls", "", df_to_md(control), "",
        "## All rhythms, selected threshold, mean over seeds", "", df_to_md(rate_table(seeds_df)), "",
        "## Record-level false positives of earlier runs", "",
        f"Seeds {' / '.join(map(str, args.history_seeds))}, each run at its own INT8 threshold.", "",
        df_to_md(past), "",
    ]
    path = os.path.join(args.out_dir, "rhythm_fp.md")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
