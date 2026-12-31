"""scripts/final_checks.py (the final-model decision and checks) and the DS2 lock of scripts/final_ds2.py."""
import copy
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"


def _load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


final_checks = _load("final_checks")
final_checks2 = _load("final_checks2")
final_ds2 = _load("final_ds2")

ITEM1 = {"log_loss": [-4.0] * 5, "S_pr_auc": [0.32, 0.35, 0.25, 0.20, 0.30], "V_pr_auc": [0.92, 0.95, 0.91, 0.92, 0.95]}
JITTER = np.array([-0.1, 0.1, 0.0, -0.05, 0.05])


def _rows(constant_loss, cosine_loss, constant_v=0.93, cosine_v=0.93):
    arms = {"item1": ITEM1}
    for arm, loss, v in (("constant", constant_loss, constant_v), ("cosine", cosine_loss, cosine_v)):
        arms[arm] = {"log_loss": loss + JITTER, "S_pr_auc": ITEM1["S_pr_auc"], "V_pr_auc": v + JITTER / 10}
    return pd.concat([pd.DataFrame(d).assign(arm=arm, seed=range(42, 47)) for arm, d in arms.items()], ignore_index=True)


@pytest.mark.parametrize("rows, arm", [
    (_rows(-4.0, -4.5), "cosine"),
    (_rows(-4.0, -4.05), "constant"),  # lower, but within the seed spread
    (_rows(-4.0, -3.0), "constant"),
    (_rows(-4.0, -4.5, cosine_v=0.80), "constant"),  # wins, but V falls through the floor
    (_rows(-4.0, -4.5, constant_v=0.80, cosine_v=0.80), None),
    (_rows(-4.0, -4.05, constant_v=0.80), None),  # cosine didn't win, so it can't replace a failed constant
])
def test_choose_arm(rows, arm):
    assert final_checks.choose_arm(rows)[0] == arm


def _oof(p_true):
    records = np.array([r for fold in final_checks.CV_FOLDS for r in fold])
    symbols = np.array(["N", "A", "V"] * 7)
    probs = np.full((21, 3), 0.0)
    for i, sym in enumerate(symbols):
        probs[i] = (1 - p_true[i]) / 2
        probs[i, "NAV".index(sym)] = p_true[i]
    return {"record_ids": records, "symbols": symbols, "int8_probs": probs}


def test_mean_log_loss_is_the_fold_mean_of_logs_with_clipped_probabilities():
    p = np.full(21, 0.5)
    loss = np.array([0.75, 0.25, 0.25] * 7) * 0.25 * -np.log(0.5)
    folds, start = [], 0
    for fold in final_checks.CV_FOLDS:
        folds.append(np.log(loss[start:start + len(fold)].mean()))
        start += len(fold)
    assert final_checks.mean_log_loss(_oof(p)) == pytest.approx(np.mean(folds))
    assert np.isfinite(final_checks.mean_log_loss(_oof(np.zeros(21))))
    assert np.isfinite(final_checks.mean_log_loss(_oof(np.ones(21))))


def test_unused_normals_leaves_out_every_beat_used_in_training():
    records = np.array(["a"] * 5 + ["b"] * 3)
    y = np.array([0, 1, 0, 0, 1, 0, 0, 1])
    assert final_checks.unused_normals(records, y, cap=2).tolist() == [False, False, False, True, False] + [False] * 3


def test_final_model_checks_fail_a_model_that_flags_everything_or_does_not_fit():
    normal, abnormal = np.tile([0.9, 0.05, 0.05], (100, 1)), np.tile([0.1, 0.8, 0.1], (100, 1))
    labels = np.zeros(100, dtype=int)
    assert final_checks.final_model_row(normal, normal, labels, 0.5)["passed"]
    assert not final_checks.final_model_row(abnormal, normal, labels, 0.5)["passed"]
    assert not final_checks.final_model_row(normal, abnormal, labels, 0.5)["passed"]


def test_run_problems_finds_every_difference_from_the_design():
    norm = {"mean": [1.0], "std": [2.0]}
    folds = [{"records": f, "rr_norm": norm, "ds2_int8_diagnostic": None} for f in final_checks.CV_FOLDS]
    oof = {"record_ids": np.array(["101"]), "y": np.array([0]), "symbols": np.array(["N"])}
    run = {"metrics": {**final_checks.CONFIG, "lr_schedule": "cosine", "rr_norm": norm},
           "folds": {"folds": folds, "best_epochs": [17] * 5}, "oof": oof}
    assert final_checks.run_problems(run, run, "cosine") == []
    assert final_checks.run_problems(run, run, "constant")
    for path, value in ((("metrics", "int8"), {}), (("metrics", "rr_norm"), None), (("metrics", "fixed_epochs"), 18),
                        (("folds", "best_epochs"), [17, 17, 17, 17, 3]), (("oof", "y"), np.array([1]))):
        changed = copy.deepcopy(run)
        changed[path[0]][path[1]] = value
        assert len(final_checks.run_problems(changed, run, "cosine")) == 1, path


def test_ds2_is_locked_until_the_checks_pass_and_used_once(tmp_path):
    def decide(**decision):
        (tmp_path / "decision.json").write_text(json.dumps({"seeds": [42], **decision}))

    with pytest.raises(SystemExit):
        final_ds2.load_decision(tmp_path)
    for refused in ({"arm": None, "final_models_passed": False}, {"arm": "cosine", "final_models_passed": False}):
        decide(**refused)
        with pytest.raises(SystemExit):
            final_ds2.load_decision(tmp_path)
    decide(arm="cosine", final_models_passed=True)
    assert final_ds2.load_decision(tmp_path)["arm"] == "cosine"
    (tmp_path / "ds2_seeds.csv").write_text("")
    with pytest.raises(SystemExit):
        final_ds2.load_decision(tmp_path)


def test_ds2_seed_row_counts_a_misnamed_beat_as_a_miss():
    y, records = np.array([0, 0, 1, 1]), np.array(["100", "202", "100", "100"])
    symbols = np.array(["N", "N", "A", "V"], dtype=object)
    probs = np.array([[0.9, 0.05, 0.05], [0.2, 0.7, 0.1], [0.1, 0.2, 0.7], [0.1, 0.1, 0.8]])
    row, per_record = final_ds2.seed_row(y, records, symbols, probs, 0.5)
    assert (row["fp"], row["fn"], row["se_S"], row["se_V"], row["pp_V"]) == (1, 0, 0.0, 1.0, 0.5)
    assert (row["S_flagged"], row["V_flagged"], row["S_pr_auc"], row["V_pr_auc"]) == (1.0, 1.0, 1.0, 1.0)
    assert row["f1_excl_202"] == 1.0 and set(per_record["record_id"]) == {"100", "202"}


def _rows2(s, v):
    seeds = range(42, 47)
    arms = {"constant": (0.145, 0.88), "separate": (s, v), "separate17": (0.12, 0.87)}
    return pd.concat([pd.DataFrame({"arm": arm, "seed": seeds, "S_pr_auc": a + JITTER / 2, "V_pr_auc": b + JITTER / 5,
                                    "log_loss": -4.0, "f1": 0.8, "crossfit_f1": 0.7})
                      for arm, (a, b) in arms.items()], ignore_index=True)


@pytest.mark.parametrize("s, v, chosen", [
    (0.25, 0.88, "separate"),
    (0.17, 0.95, None),  # higher S, but within the seed spread
    (0.10, 0.95, None),
    (0.25, 0.87, "separate"),  # V lower, within the spread
    (0.25, 0.80, None),
])
def test_procedure_2_needs_an_s_gain_and_no_v_loss(s, v, chosen):
    assert final_checks2.decide(_rows2(s, v))[0] == chosen


def test_effects_add_up_to_the_whole_change():
    table = final_checks2.effects(_rows2(0.25, 0.88)).query("metric == 'S_pr_auc'").set_index("effect")["mean"]
    assert table["choosing the epoch"] + table["fewer patients"] == pytest.approx(table["both"]) == pytest.approx(0.105)


def test_procedure_2_run_problems_finds_every_difference_from_the_design():
    records = np.array([r for fold in final_checks2.CV_FOLDS for r in fold] + ["201"])
    X_rr = np.random.default_rng(0).normal(1, 0.2, size=(len(records), 5))
    norms = final_checks2.expected_rr_norms(X_rr, records)
    assert np.allclose(norms[5][0], X_rr[~np.isin(records, final_checks2.CV_FOLDS[4])].mean(axis=0))
    assert np.allclose(norms[4][0], X_rr[~np.isin(records, final_checks2.CV_FOLDS[4] + final_checks2.CV_FOLDS[0])].mean(axis=0))
    as_json = [{"mean": m.tolist(), "std": s.tolist()} for m, s in norms]
    oof = {"record_ids": np.array(["101"]), "y": np.array([0]), "symbols": np.array(["N"])}
    run = {"metrics": {**final_checks2.CONFIG, "rr_norm": as_json[5], "final_stop_records": final_checks2.STOP_RECORDS[5]},
           "folds": {"folds": [{"records": f, "stop_records": final_checks2.STOP_RECORDS[k], "rr_norm": as_json[k],
                                "ds2_int8_diagnostic": None} for k, f in enumerate(final_checks2.CV_FOLDS)]},
           "oof": oof}
    assert final_checks2.run_problems(run, oof, run, norms) == []
    for change in (lambda r: r["metrics"].update(stop_on="scored"), lambda r: r["metrics"].update(int8={}),
                   lambda r: r["metrics"].update(final_stop_records=["101"]),
                   lambda r: r["folds"]["folds"][0].update(stop_records=["101"]),
                   lambda r: r["folds"]["folds"][0].update(rr_norm=as_json[1]),
                   lambda r: r["oof"].update(y=np.array([1]))):
        changed = copy.deepcopy(run)
        change(changed)
        assert len(final_checks2.run_problems(changed, oof, run, norms)) == 1
    assert len(final_checks2.run_problems(run, {**oof, "y": np.array([1])}, run, norms)) == 1
