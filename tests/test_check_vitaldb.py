import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "scripts"))

import check_vitaldb as cv  # noqa: E402


@pytest.fixture
def recording():
    """An ECG-like signal at 360 Hz with irregular beats, and its true beat samples."""
    rng = np.random.default_rng(0)
    beats = 1000 + np.cumsum(rng.integers(230, 370, 600))
    ecg = rng.normal(0, 0.02, beats[-1] + 1000)
    for b in beats:
        ecg[b - 10:b + 11] += np.exp(-0.5 * (np.arange(-10, 11) / 3) ** 2)
    return ecg, beats


def write_case(tmp_path, ecg, samples):
    (tmp_path / "Annotation_Files").mkdir()
    (tmp_path / "ecg").mkdir()
    pd.DataFrame({"time_second": samples / 360, "beat_type": "N", "rhythm_label": "N",
                  "bad_signal_quality": False}).to_csv(tmp_path / "Annotation_Files" / "Annotation_file_7.csv")
    np.savez(tmp_path / "ecg" / "7.npz", ecg=ecg, samples=samples, missing=0.0, sha256="x")
    return cv.case_row(str(tmp_path), 7, patient=1)


def test_aligned_labels_are_kept(tmp_path, recording):
    row = write_case(tmp_path, *recording)
    assert row["kept"] and abs(row["worst_shift"]) <= 1


@pytest.mark.parametrize("shift", [-300, -20, 20, 104])
def test_shifted_labels_are_dropped_and_measured(tmp_path, recording, shift):
    ecg, beats = recording
    row = write_case(tmp_path, ecg, beats + shift)
    assert not row["kept"]
    assert abs(row["worst_shift"] + shift) <= 1


def test_labels_about_one_beat_late_are_dropped(tmp_path, recording):
    ecg, beats = recording
    assert not write_case(tmp_path, ecg, beats + int(np.median(np.diff(beats))))["kept"]


def test_a_jump_in_the_last_part_is_dropped(tmp_path, recording):
    ecg, beats = recording
    moved = beats.copy()
    moved[-100:] += 40
    assert not write_case(tmp_path, ecg, moved)["kept"]


def test_labels_exclude_other_rows_and_mark_af_and_poor_signal(tmp_path):
    (tmp_path / "Annotation_Files").mkdir()
    pd.DataFrame({"time_second": [1, 2, 3, 4, 5], "beat_type": ["N", "S", "V", "U", None],
                  "rhythm_label": ["N", "AFIB/AFL", "N", "N", "Noise"],
                  "bad_signal_quality": [False, False, True, False, False]},
                 ).to_csv(tmp_path / "Annotation_Files" / "Annotation_file_1.csv")
    labels = cv.load_labels(str(tmp_path), 1)
    assert labels["symbol"].tolist() == ["N", "S", "V"]
    assert labels["af"].tolist() == [False, True, False]
    assert labels["poor"].tolist() == [False, False, True]


def records(n=60, dropped=0, v=30):
    return pd.DataFrame({"patient": range(n), "V_usable": v, "qrs_peak_mV": 1.0,
                         "kept": [i >= dropped for i in range(n)]})


def test_summary_passes_only_within_the_limits():
    assert cv.summarize(records(), [0.5, 2.0], [])["passed"].all()
    assert not cv.summarize(records(), [0.5, 2.0], ["a.csv"])["passed"][0]
    assert not cv.summarize(records(n=200, dropped=49), [0.5, 2.0], [])["passed"][1]
    assert not cv.summarize(records(), [1.5, 2.0], [])["passed"][2]
    assert not cv.summarize(records(v=19), [0.5, 2.0], [])["passed"][3]
