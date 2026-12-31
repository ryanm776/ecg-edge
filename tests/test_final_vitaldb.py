import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))

import final_vitaldb as fv  # noqa: E402


def test_threshold_uses_the_false_alarm_allowance_and_no_more():
    score = np.concatenate([np.arange(100) / 100, [0.99] * 5])
    aami = np.array(["N"] * 100 + ["V"] * 5)
    t = fv.threshold_at_false_alarms(score, aami, 0.10)
    assert (score[:100] > t).mean() <= 0.10 < (score[:100] > t - 0.01).mean()


def labels(rows):
    return pd.DataFrame(rows, columns=["time_second", "beat_type", "rhythm_label", "bad_signal_quality"])


@pytest.fixture
def case(tmp_path):
    """20 beats 0.8 s apart: noise after beat 5, a 4 s gap after beat 10, AF at beat 14, poor signal at beat 16, an
    unclassifiable beat 18."""
    times = 20 + 0.8 * np.arange(20) + 4 * (np.arange(20) > 10) + 2 * (np.arange(20) > 5)
    rows = [[t, "N", "N", False] for t in times]
    rows[3][1], rows[14][1:3], rows[16][3], rows[18][1] = "V", ["S", fv.AF], True, "U"
    rows.insert(6, [times[5] + 1, None, "Noise", False])
    (tmp_path / "Annotation_Files").mkdir()
    (tmp_path / "ecg").mkdir()
    labels(rows).to_csv(tmp_path / "Annotation_Files" / "Annotation_file_7.csv")
    beat = times[np.arange(20) != 18]
    ecg = np.random.default_rng(0).normal(size=int((times[-1] + 20) * 360))
    first = int((times[0] - fv.PADDING) * 500)
    np.savez(tmp_path / "ecg" / "7.npz", ecg=ecg, samples=np.round((beat * 500 - first) * 0.72).astype(int),
             missing=0.0, sha256="x")
    return str(tmp_path)


def test_beats_beside_breaks_poor_signal_and_unclassifiable_beats_are_left_out(case):
    spec, rr, table = fv.case_beats(case, 7)
    # Usable: 1-4, 7-9, 12-15 and 17. Beats 0 and 19 end the record, 5|6 and 10|11 touch a break.
    assert len(table) == len(spec) == len(rr) == 12
    assert table["symbol"].tolist().count("V") == 1
    assert table["af"].sum() == 1
    np.testing.assert_allclose(rr[:, :2], 0.8, atol=0.01)


def test_af_is_reported_apart_from_the_scored_beats():
    beats = pd.DataFrame({"symbol": ["N", "N", "S", "V", "S", "V"], "af": [False] * 4 + [True] * 2,
                          "patient": [1, 2, 1, 2, 3, 3], "candidate": [0.1, 0.9, 0.9, 0.9, 0.9, 0.1]})
    out = fv.results(beats, {"candidate": 0.3})
    assert out["beats"] == {"N": 2, "S": 1, "V": 1} and out["patients"] == 2
    row = out["candidate"]
    assert (row["V_flagged"], row["N_flagged"], row["af_V_flagged"], row["af_other_flagged"]) == (1.0, 0.5, 0.0, 1.0)


@pytest.fixture
def args(tmp_path, monkeypatch):
    run = tmp_path / "run"
    run.mkdir()
    for name in ("model_int8.tflite", "rr_norm.json"):
        (run / name).write_text(name)
    candidate = {"test_allowed": True, "threshold": 0.3, "files": fv.model_files(str(run))}
    (tmp_path / "candidate.json").write_text(json.dumps(candidate))
    monkeypatch.setattr(fv, "committed", lambda paths: True)
    monkeypatch.setattr(fv, "score_cases", lambda *a: pytest.fail("VitalDB was scored"))
    return SimpleNamespace(run=str(run), out_dir=str(tmp_path), data_dir=str(tmp_path), workers=1)


def test_the_test_refuses_a_second_run(args, tmp_path):
    (tmp_path / "vitaldb_results.json").write_text("{}")
    with pytest.raises(SystemExit, match="used once"):
        fv.test(args)


def test_the_test_refuses_a_failed_candidate(args, tmp_path):
    (tmp_path / "candidate.json").write_text(json.dumps({"test_allowed": False}))
    with pytest.raises(SystemExit, match="stays unused"):
        fv.test(args)


def test_the_test_refuses_a_changed_model(args, tmp_path):
    (tmp_path / "run" / "rr_norm.json").write_text("other")
    with pytest.raises(SystemExit, match="changed"):
        fv.test(args)


def test_the_test_refuses_uncommitted_choices(args, monkeypatch):
    monkeypatch.setattr(fv, "committed", lambda paths: False)
    with pytest.raises(SystemExit, match="commit"):
        fv.test(args)
