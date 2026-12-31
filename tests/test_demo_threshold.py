import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))

from demo_threshold import demo_threshold, describe  # noqa: E402


def test_threshold_keeps_the_v_target_when_beats_tie_on_an_int8_step():
    v = np.r_[np.full(10, 64 / 256), np.full(90, 200 / 256)]
    score, aami = np.r_[v, 0.01], np.array(["V"] * 100 + ["S"], dtype=object)
    t = demo_threshold(score, aami)
    assert t == 0.24
    assert (v > t).mean() >= 0.95


def test_describe_counts_beats_strictly_above_the_threshold():
    row = describe(np.array([0.25, 0.3, 0.9, 0.25, 0.8]), np.array(["V", "V", "S", "N", "N"], dtype=object), 0.25)
    assert (row["V_flagged"], row["S_flagged"], row["N_flagged"]) == (0.5, 1.0, 0.5)
    assert (row["missed_abnormal"], row["false_alarms"]) == (1, 1)
    assert np.isclose(row["precision"], 2 / 3) and np.isclose(row["f1"], 2 / 3)
