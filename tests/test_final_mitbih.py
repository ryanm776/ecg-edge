import json
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))

import final_mitbih  # noqa: E402


@pytest.mark.parametrize("v, n, expected", [(0.95, 0.10, True), (0.949, 0.05, False), (0.99, 0.101, False)])
def test_pass_needs_both_the_v_target_and_the_false_alarm_limit(v, n, expected):
    assert final_mitbih.passes({"V_flagged": v, "N_flagged": n}) is expected


@pytest.mark.parametrize("oof_n, unused, accuracy, expected", [
    (0.15, 0.10, 0.90, True), (0.16, 0.02, 0.97, False), (0.08, 0.11, 0.97, False), (0.08, 0.02, 0.89, False)])
def test_incart_is_only_allowed_when_every_check_passes(oof_n, unused, accuracy, expected):
    row = {"oof": {"N_flagged": oof_n}, "unused_normal_rate": unused, "train_accuracy": accuracy}
    assert final_mitbih.may_test(row) is expected


def test_incart_is_refused_when_already_scored_or_not_allowed(tmp_path):
    args = SimpleNamespace(final_dir=str(tmp_path), data_dir="unused")
    with pytest.raises(SystemExit, match="run without --test"):
        final_mitbih.score_incart(args, {})
    (tmp_path / "thresholds.json").write_text(json.dumps({"42": {"threshold": 0.3, "test_allowed": False}}))
    with pytest.raises(SystemExit, match="stays unused"):
        final_mitbih.score_incart(args, {})
    (tmp_path / "incart_results.json").write_text("{}")
    with pytest.raises(SystemExit, match="used once"):
        final_mitbih.score_incart(args, {})


def test_patient_intervals_are_wide_when_one_patient_differs():
    patients = np.repeat(np.array(["a", "b", "c", "d"], dtype=object), 30)
    aami = np.tile(np.array(["N", "S", "V"], dtype=object), 40)
    score = np.where(patients == "a", 0.9, 0.1)
    low, high = final_mitbih.patient_intervals(score, aami, patients, 0.5)["V_flagged_95"]
    assert low == 0 and high >= 0.5
