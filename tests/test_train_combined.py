import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))

import train  # noqa: E402
import train_combined as tc  # noqa: E402
from final_vitaldb import early_beats  # noqa: E402


def test_split_is_repeatable_and_spreads_each_kind_of_patient():
    counts = pd.DataFrame({"N": 100, "S": 0, "V": [50] * 100 + [0] * 100, "AF": 0}, index=range(200))
    side = tc.split_patients(counts)
    assert side.equals(tc.split_patients(counts))
    assert side.value_counts().to_dict() == {"test": 80, "fit": 72, "select": 30, "stop": 18}
    assert (side[:100] == "test").sum() == 40 and (side[:100] == "select").sum() == 15


def test_mitbih_parts_dont_share_patients():
    assert not set(tc.MIT_STOP) & set(tc.MIT_REPORT)
    assert not {"201", "202"} & set(tc.MIT_STOP + tc.MIT_REPORT)
    assert set(tc.MIT_STOP + tc.MIT_REPORT) < set(train.MITBIH_RECORDS)


def test_early_beats_need_a_history_that_restarts_after_a_break():
    times = np.cumsum([0, 1, 1, 1, 0.7, 1.3, 1, 0.5, 0.6])
    symbols = np.array(["N", "N", "N", "N", "S", "N", "N", "!", "S"], dtype=object)
    assert np.flatnonzero(early_beats(times, symbols)).tolist() == [4]


@pytest.fixture
def table():
    rows = [("N", False, "N", False), ("S", False, "N", True), ("S", False, "SND", False), ("S", False, "SND", True),
            ("S", False, "SVTA", False), ("V", False, "N", True), ("S", True, "AFIB/AFL", False),
            ("V", True, "AFIB/AFL", True)]
    return pd.DataFrame(rows, columns=["symbol", "af", "rhythm", "early"]).assign(patient=range(8))


def test_which_beats_train_and_decide(table):
    assert np.flatnonzero(tc.trainable(table)).tolist() == [0, 1, 3, 4, 5, 7]
    assert np.flatnonzero(tc.decisive(table)).tolist() == [0, 1, 3, 4, 5]


def test_rates_report_the_left_out_groups_apart(table):
    row = tc.rates(table.assign(m=[0, 1, 0, 1, 0, 1, 1, 0]), "m", 0.5)
    assert (row["N"], row["V"], row["missed"]) == (0, 1, 1)
    assert row["S"] == pytest.approx(2 / 3) and row["S_all"] == 0.5
    assert (row["S_escape"], row["AF_other"], row["AF_V"]) == (0, 1, 0)


def test_normal_cap_keeps_pairs_and_every_abnormal_beat(monkeypatch):
    monkeypatch.setattr(tc, "MAX_NORMAL", 3)
    normal = np.repeat([True] * 10 + [False] * 4, 2)
    keep = tc.cap_normals(normal, np.random.default_rng(0))
    assert keep[normal].sum() == 6 and keep[~normal].all()
    assert (keep[::2] == keep[1::2]).all()


def test_fit_case_caps_normals_and_leaves_out_untrainable_beats(table, monkeypatch):
    monkeypatch.setattr(tc, "MAX_NORMAL", 2)
    beats = pd.concat([table.iloc[[0] * 5], table]).loc[lambda t: t.index.repeat(2)].reset_index(drop=True)
    rows = np.arange(len(beats))
    monkeypatch.setattr(tc, "case_beats", lambda *a: (rows, rows, beats))
    spec, rr, labels = tc.fit_case("db", 1)
    assert np.bincount(labels).tolist() == [4, 6, 4]
    assert (spec[::2] + 1 == spec[1::2]).all()


def test_threshold_is_the_lowest_level_within_the_limit():
    score = np.arange(256) / 256
    t = tc.lowest_threshold(score, np.ones(256, dtype=bool))
    assert (score > t).mean() <= 0.10 < (score > t - 1 / 256).mean()


def test_stop_weights_count_each_class_of_each_database_equally():
    labels, vital = np.array([0, 0, 0, 1, 2, 0, 2]), np.array([False] * 5 + [True] * 2)
    w = tc.balanced_beat_weights(labels, vital)
    assert w.sum() == pytest.approx(1)
    assert w[:3].sum() == pytest.approx(0.2) and w[6] == pytest.approx(0.2)


def test_pick_takes_the_fewest_misses():
    assert tc.pick({"a": {"V": 0.99, "S": 0.7}, "b": {"V": 0.95, "S": 0.9}}) == "b"


def test_a_clearly_better_model_has_a_difference_below_zero():
    beats = pd.DataFrame({"patient": np.repeat(range(30), 4), "symbol": ["N", "N", "S", "V"] * 30, "af": False,
                          "rhythm": "N", "early": True, "good": [0, 0, 1, 1] * 30, "bad": [0, 0, 0, 1] * 30})
    intervals, difference = tc.patient_draws(beats, ["good", "bad"], {"good": 0.5, "bad": 0.5}, draws=50)
    assert difference[1] < 0 and intervals["good"]["V"] == [1, 1]


@pytest.fixture
def args(tmp_path, monkeypatch):
    (tmp_path / "candidate.json").write_text(json.dumps({"candidate": "seed42", "files": {"m": 1}}))
    monkeypatch.setattr(tc, "model_runs", lambda a: {"m": "run"})
    monkeypatch.setattr(tc, "model_files", lambda r: 1)
    monkeypatch.setattr(tc, "score_sides", lambda *a: pytest.fail("test patients were scored"))
    return SimpleNamespace(out_dir=str(tmp_path), work_dir=str(tmp_path))


def test_test_stage_refuses_a_second_run_changed_models_and_uncommitted_choices(args, tmp_path, monkeypatch):
    monkeypatch.setattr(tc, "committed", lambda paths: False)
    with pytest.raises(SystemExit, match="commit"):
        tc.stage_test(args)
    monkeypatch.setattr(tc, "model_files", lambda r: 2)
    with pytest.raises(SystemExit, match="changed"):
        tc.stage_test(args)
    (tmp_path / "test_results.json").write_text("{}")
    with pytest.raises(SystemExit, match="once"):
        tc.stage_test(args)
