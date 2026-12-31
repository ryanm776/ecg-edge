#!/usr/bin/env python
"""The MIT-BIH + VitalDB model: split, training, selection and one test (diagnosis.md, "Combined-data model design").

Run the stages in order. Each reads what the one before it wrote under <out-dir>.
  --stage split    divides the VitalDB patients into fit, stop, select and test -> split.csv
  --stage build    extracts the fit and stop beats -> <work-dir>/beats.npz
  --stage train    trains the model of --seed -> cv/seed<seed>/
  --stage select   sets each model's threshold on the stop and select patients and picks one on the select patients
                   -> candidate.json
  --stage test     scores the test patients once -> test_results.json, which also locks the stage
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "scripts"))

import train  # noqa: E402
from demo_threshold import RUN as DEMO_RUN  # noqa: E402
from ecg.features import NSV_CLASSES, apply_rr_normalizer, fit_rr_normalizer, nsv_labels  # noqa: E402
from final_mitbih import read_json, write_json  # noqa: E402
from final_vitaldb import RECORDS, case_beats, committed, model_files, score_case  # noqa: E402

SPLIT_SEED, DATA_SEED, SEEDS = 20261231, 0, (42, 43, 44)
TEST_SHARE, STOP_SHARE, SELECT_SHARE = 0.40, 0.15, 0.25  # stop and select: shares of the patients not in the test
MIT_STOP, MIT_REPORT = train.MITBIH_FOLDS[4], train.MITBIH_FOLDS[3]
MAX_NORMAL = 600  # per recording, in the fit part
ESCAPE_RHYTHMS = ("SND", "AVB")
SELECT_N_LIMIT = 0.10
MARKS = {"required": {"V": 0.90, "S": 0.80, "N": 0.15}, "strict": {"V": 0.95, "S": 0.85, "N": 0.15}}
GAMMA, LEARNING_RATE, BATCH_SIZE, MAX_EPOCHS = 2.0, 0.001, 64, 100


def draw(strata, share, rng):
    """Patients of a random `share` of every stratum."""
    return np.concatenate([rng.permutation(g.index.to_numpy())[:round(share * len(g))] for _, g in strata.groupby(strata)])


def split_patients(counts):
    """Side of every patient. `counts` has one row per patient with its N, S, V and AF beats."""
    strata = (counts["V"] >= 20) * 4 + (counts["S"] >= 20) * 2 + (counts["AF"] > 0)
    rng, side = np.random.default_rng(SPLIT_SEED), pd.Series("fit", index=counts.index)
    side[draw(strata, TEST_SHARE, rng)] = "test"
    rest = strata[side != "test"]
    stop = draw(rest, STOP_SHARE, rng)
    side[stop] = "stop"
    side[draw(rest.drop(stop), SELECT_SHARE / (1 - STOP_SHARE), rng)] = "select"
    return side


def escape(table):
    """S beats of a slow escape-type rhythm that aren't early: they come at the normal time, in regular runs."""
    return (table["symbol"] == "S") & table["rhythm"].isin(ESCAPE_RHYTHMS) & ~table["early"]


def trainable(table):
    return ~escape(table) & (~table["af"] | (table["symbol"] == "V"))


def decisive(table):
    return ~escape(table) & ~table["af"]


def cap_normals(is_normal, rng):
    """Mask that keeps MAX_NORMAL random normal beats and every other beat. Rows are pairs, a beat and its copy."""
    normal = np.flatnonzero(is_normal[::2])
    keep = np.ones(len(is_normal) // 2, dtype=bool)
    keep[rng.permutation(normal)[MAX_NORMAL:]] = False
    return np.repeat(keep, 2)


def fit_case(db_dir, case):
    rng = np.random.default_rng([DATA_SEED, case])
    X_spec, X_rr, table = case_beats(db_dir, case, rng)
    if X_spec is None:
        return None
    use = np.flatnonzero(trainable(table))
    use = use[cap_normals((table["symbol"] == "N").to_numpy()[use], rng)]
    return X_spec[use], X_rr[use], nsv_labels(table["symbol"].to_numpy(dtype=object)[use])


def stop_case(db_dir, case):
    X_spec, X_rr, table = case_beats(db_dir, case)
    if X_spec is None:
        return None
    use = trainable(table).to_numpy()
    return X_spec[use], X_rr[use], nsv_labels(table["symbol"].to_numpy(dtype=object)[use])


def mitbih_beats(records, data_dir, fit):
    from ecg import data

    parts = []
    for rec in records:
        X_spec, X_rr, _, _, symbols = data.build_dataset([rec], data_dir, augment=fit, seed=[DATA_SEED, int(rec)],
                                                         return_symbols=True)
        labels = nsv_labels(symbols)
        use = cap_normals(labels == 0, np.random.default_rng([DATA_SEED, int(rec), 1])) if fit else slice(None)
        parts.append((X_spec[use], X_rr[use], labels[use]))
    return [np.concatenate(p) for p in zip(*parts)]


def cases_of(args, *sides):
    records = pd.read_csv(os.path.join(REPO_ROOT, RECORDS)).query("kept")
    side = pd.read_csv(os.path.join(args.out_dir, "split.csv")).set_index("patient")["side"]
    records = records.assign(side=records["patient"].map(side))
    return records[records["side"].isin(sides)]


def over_cases(args, function, records, *extra):
    with ProcessPoolExecutor(args.workers) as pool:
        columns = [[args.db_dir] * len(records), records["record_id"].tolist(), *([e] * len(records) for e in extra)]
        return list(pool.map(function, *columns, chunksize=4))


def stage_split(args):
    records = pd.read_csv(os.path.join(REPO_ROOT, RECORDS)).query("kept")
    tables = [t.assign(patient=p) for t, p in zip(over_cases(args, score_case, records, {}), records["patient"]) if len(t)]
    beats = pd.concat(tables)
    counts = beats[~beats["af"]].groupby(["patient", "symbol"]).size().unstack(fill_value=0)
    counts = counts.reindex(beats["patient"].unique(), fill_value=0)
    counts["AF"] = beats[beats["af"]].groupby("patient").size().reindex(counts.index, fill_value=0)
    out = counts.assign(side=split_patients(counts))
    out.to_csv(os.path.join(args.out_dir, "split.csv"))
    print(out.groupby("side").agg(patients=("N", "size"), N=("N", "sum"), S=("S", "sum"), V=("V", "sum"), AF=("AF", "sum")))


def stage_build(args):
    fit_records = [r for r in train.MITBIH_RECORDS if r not in MIT_STOP + MIT_REPORT]
    arrays = {}
    for name, records, function, sides in (("fit", fit_records, fit_case, "fit"), ("stop", MIT_STOP, stop_case, "stop")):
        vital = [np.concatenate(p) for p in zip(*filter(None, over_cases(args, function, cases_of(args, sides))))]
        mit = mitbih_beats(records, args.data_dir, name == "fit")
        for key, m, v in zip(("spec", "rr", "labels"), mit, vital):
            arrays[f"{name}_{key}"] = np.concatenate([m, v])
        arrays[f"{name}_vital"] = np.repeat([False, True], [len(mit[2]), len(vital[2])])
        for source, part in (("MIT-BIH", mit), ("VitalDB", vital)):
            print(name, source, dict(zip(NSV_CLASSES, np.bincount(part[2], minlength=3).tolist())), flush=True)
    os.makedirs(args.work_dir, exist_ok=True)
    np.savez(os.path.join(args.work_dir, "beats.npz"), **arrays)


def balanced_beat_weights(labels, vital):
    """Weights that sum to 1 and count each class of each database equally."""
    groups = labels + len(NSV_CLASSES) * vital
    sizes = np.bincount(groups)
    return 1 / (sizes[groups] * np.count_nonzero(sizes))


def stage_train(args):
    import tensorflow as tf

    from ecg import export
    from ecg import model as ecg_model

    tf.config.threading.set_intra_op_parallelism_threads(args.threads)
    with np.load(os.path.join(args.work_dir, "beats.npz")) as z:
        data = {k: z[k] for k in z.files}
    mean, std = fit_rr_normalizer(data["fit_rr"])
    fit_rr, stop_rr = (apply_rr_normalizer(data[f"{p}_rr"], mean, std) for p in ("fit", "stop"))
    weights = balanced_beat_weights(data["stop_labels"], data["stop_vital"])

    def stop_loss(labels, probs):
        p = np.clip(np.asarray(probs)[np.arange(len(labels)), labels], 1e-7, 1 - 1e-7)
        return float(np.sum(weights * (1 - p) ** GAMMA * -np.log(p)))

    tf.keras.utils.set_random_seed(args.seed)
    model = train.build_model("bn_folded", data["fit_spec"].shape[1:], tf, ecg_model, n_classes=3)
    epoch = train.fit_model(model, tf, ecg_model, [data["fit_spec"], fit_rr], data["fit_labels"],
                            ([data["stop_spec"], stop_rr], data["stop_labels"]), LEARNING_RATE, args.epochs, BATCH_SIZE,
                            loss=ecg_model.categorical_focal_loss(gamma=GAMMA, class_weights=None), monitor_loss=stop_loss)
    run = run_dir(args, args.seed)
    os.makedirs(run, exist_ok=True)
    model.save(os.path.join(run, "ecg_multiscale_model.keras"))
    write_json(os.path.join(run, "rr_norm.json"), {"mean": mean.tolist(), "std": std.tolist()})
    with open(os.path.join(run, "model_int8.tflite"), "wb") as f:
        f.write(export.convert_to_int8_tflite(model, data["fit_spec"], fit_rr, seed=args.seed))
    write_json(os.path.join(run, "metrics.json"), {"seed": args.seed, "best_epoch": epoch, "max_epochs": args.epochs})
    print(f"seed {args.seed}: best epoch {epoch}")


def run_dir(args, seed):
    return os.path.join(args.out_dir, "cv", f"seed{seed}")


def model_runs(args):
    return {**{f"seed{s}": run_dir(args, s) for s in SEEDS}, "demo": os.path.join(REPO_ROOT, DEMO_RUN)}


def lowest_threshold(score, normal, limit=SELECT_N_LIMIT):
    """Lowest INT8 score level that flags at most `limit` of the normal beats."""
    return next(level / 256 for level in range(257) if (score[normal] > level / 256).mean() <= limit)


def rates(table, name, threshold):
    """Flagged share per class of the decisive beats, and of the groups reported apart."""
    flagged, use, s = table[name] > threshold, decisive(table), table["symbol"] == "S"
    outside_af = ~table["af"]
    groups = {c: use & (table["symbol"] == c) for c in NSV_CLASSES}
    groups |= {"S_all": s & outside_af, "S_early": s & outside_af & table["early"],
               "S_SVTA": s & (table["rhythm"] == "SVTA"), "S_escape": escape(table),
               "AF_V": table["af"] & (table["symbol"] == "V"), "AF_other": table["af"] & (table["symbol"] != "V")}
    out = {k: float(flagged[g].mean()) for k, g in groups.items() if g.any()}
    caught, false_alarms = int((flagged & (groups["S"] | groups["V"])).sum()), int((flagged & groups["N"]).sum())
    abnormal = int((groups["S"] | groups["V"]).sum())
    return out | {"beats": {k: int(g.sum()) for k, g in groups.items()}, "missed": abnormal - caught,
                  "false_alarms": false_alarms, "precision": caught / max(caught + false_alarms, 1),
                  "patient_mean": {c: float(flagged[groups[c]].groupby(table["patient"][groups[c]]).mean().mean())
                                   for c in NSV_CLASSES if groups[c].any()}}


def score_sides(args, side, runs):
    records = cases_of(args, side)
    tables = over_cases(args, score_case, records, runs)
    return pd.concat([t.assign(patient=p) for t, p in zip(tables, records["patient"]) if len(t)], ignore_index=True)


def pick(selection):
    """The model with the lowest mean of its V and S miss rates."""
    return min(selection, key=lambda name: 2 - selection[name]["V"] - selection[name]["S"])


def stage_select(args):
    from ecg.evaluate import abnormal_score, predict_tflite

    runs = model_runs(args)
    beats = score_sides(args, "select", runs)
    both = pd.concat([beats, score_sides(args, "stop", runs)], ignore_index=True)
    normal = (decisive(both) & (both["symbol"] == "N")).to_numpy()
    thresholds = {name: lowest_threshold(both[name].to_numpy(), normal) for name in runs}
    selection = {name: {"threshold": t, **rates(beats, name, t)} for name, t in thresholds.items()}
    X_spec, X_rr, labels = mitbih_beats(MIT_REPORT, args.data_dir, fit=False)
    for name in (n for n in runs if n != "demo"):
        norm = read_json(os.path.join(runs[name], "rr_norm.json"))
        flagged = abnormal_score(predict_tflite(os.path.join(runs[name], "model_int8.tflite"), X_spec,
                                                apply_rr_normalizer(X_rr, norm["mean"], norm["std"]))) > thresholds[name]
        selection[name]["mitbih"] = {c: float(flagged[labels == i].mean()) for i, c in enumerate(NSV_CLASSES)}
    out = {"candidate": pick(selection), "models": selection, "files": {n: model_files(r) for n, r in runs.items()}}
    write_json(os.path.join(args.out_dir, "candidate.json"), out)
    print(json.dumps(out, indent=2))


def patient_draws(table, names, thresholds, draws=2000):
    """95% intervals from resampling whole patients: each model's flagged rates, and the difference in the share of S and
    V beats missed between the first model and the second."""
    table = table[decisive(table)]
    patient, labels = np.unique(table["patient"], return_inverse=True)[1], table["symbol"].to_numpy()
    draw_ = np.random.default_rng(0).integers(0, patient.max() + 1, size=(draws, patient.max() + 1))

    def share(hit, group):
        n = np.bincount(patient[group], minlength=patient.max() + 1)[draw_].sum(1)
        return np.bincount(patient[group & hit], minlength=patient.max() + 1)[draw_].sum(1) / n

    flagged = {n: (table[n] > thresholds[n]).to_numpy() for n in names}
    out = {n: {c: np.percentile(share(flagged[n], labels == c), [2.5, 97.5]).tolist() for c in NSV_CLASSES} for n in names}
    abnormal = labels != "N"
    difference = share(~flagged[names[0]], abnormal) - share(~flagged[names[1]], abnormal)
    return out, np.percentile(difference, [2.5, 97.5]).tolist()


def meets(row, marks):
    return bool(row["V"] >= marks["V"] and row["S"] >= marks["S"] and row["N"] <= marks["N"])


def stage_test(args):
    results, candidate_path = (os.path.join(args.out_dir, n) for n in ("test_results.json", "candidate.json"))
    if os.path.exists(results):
        raise SystemExit("the test patients were already scored: they are used once")
    choice, runs = read_json(candidate_path), model_runs(args)
    if choice["files"] != {n: model_files(r) for n, r in runs.items()}:
        raise SystemExit("the model files changed since the selection")
    paths = [candidate_path, os.path.join(args.out_dir, "split.csv"), __file__,
             os.path.join(REPO_ROOT, "scripts", "final_vitaldb.py")]
    if not committed([os.path.abspath(p) for p in paths]):
        raise SystemExit("commit the candidate, the split and the scripts before the test")
    name = choice["candidate"]
    names = [name, "demo" if name != "demo" else min((n for n in runs if n != "demo"),
                                                     key=lambda n: 2 - choice["models"][n]["V"] - choice["models"][n]["S"])]
    thresholds = {n: choice["models"][n]["threshold"] for n in names}
    beats = score_sides(args, "test", {n: runs[n] for n in names})
    beats.to_pickle(os.path.join(args.work_dir, "test_scores.pkl"))
    out = {"candidate": name, "comparator": names[1], "patients": int(beats["patient"].nunique()),
           **{n: {"threshold": thresholds[n], **rates(beats, n, thresholds[n])} for n in names}}
    intervals, out["missed_difference_95"] = patient_draws(beats, names, thresholds)
    for n in names:
        out[n]["intervals_95"] = intervals[n]
    out["meets"] = {level: meets(out[name], marks) for level, marks in MARKS.items()}
    out["fewer_misses_than_comparator"] = bool(out["missed_difference_95"][1] < 0)
    write_json(results, out)
    print(json.dumps(out, indent=2))
    sys.exit(0 if out["meets"]["required"] else 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", required=True, choices=["split", "build", "train", "select", "test"])
    parser.add_argument("--seed", type=int, default=SEEDS[0])
    parser.add_argument("--epochs", type=int, default=MAX_EPOCHS)
    parser.add_argument("--threads", type=int, default=5)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--work-dir", default=os.path.join("data", "combined"))
    parser.add_argument("--out-dir", default=os.path.join("artifacts", "dechazal", "combined"))
    args = parser.parse_args()
    args.db_dir = os.path.join(args.data_dir, "vitaldb")
    os.makedirs(args.out_dir, exist_ok=True)
    {"split": stage_split, "build": stage_build, "train": stage_train, "select": stage_select,
     "test": stage_test}[args.stage](args)


if __name__ == "__main__":
    main()
