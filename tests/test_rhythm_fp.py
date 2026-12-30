"""scripts/rhythm_fp.py: rhythm assignment, regular timing, group counts and the excess rule (no data, no models)."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from ecg.features import extract_beats_from_record

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
_spec = importlib.util.spec_from_file_location("rhythm_fp", SCRIPTS / "rhythm_fp.py")
rhythm_fp = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rhythm_fp)


def test_rhythm_groups_use_the_latest_annotation_at_or_before_the_beat():
    ann_samples = [100, 150, 200, 300, 400]
    aux = ["(AFIB\0", "MISSB\0", "(AFL", "(N\0", "(SVTA"]
    beats = [50, 100, 160, 199, 200, 350, 999]

    assert rhythm_fp.rhythm_groups(ann_samples, aux, beats).tolist() == [
        "other", "AF", "AF", "AF", "flutter", "sinus", "other"]


def test_rhythm_groups_without_any_rhythm_annotation():
    assert rhythm_fp.rhythm_groups([10, 20], ["", ""], [15, 25]).tolist() == ["other", "other"]


def test_regular_timing_keeps_only_the_local_mean():
    X_rr = np.array([[0.5, 1.1, 0.8, 0.625, 0.45], [0.9, 0.9, 1.0, 0.9, 1.0]], dtype=np.float32)
    before = X_rr.copy()

    out = rhythm_fp.regular_timing(X_rr)

    np.testing.assert_array_equal(out, np.array([[0.8, 0.8, 0.8, 1, 1], [1, 1, 1, 1, 1]], dtype=np.float32))
    np.testing.assert_array_equal(X_rr, before)


def test_kept_beats_match_extraction_across_an_episode_and_record_edges():
    fs = 360
    samples = np.array([50, 400, 700, 1000, 1200, 1300, 1500, 1800, 2100, 2400, 2700, 2990])
    symbols = ["N", "N", "V", "N", "[", "!", "]", "N", "F", "A", "N", "N"]
    signal = np.random.default_rng(0).normal(size=3000)
    _, rr, _, _, kept_symbols = extract_beats_from_record(signal, fs, samples, symbols, "x")

    index, pre_rr = rhythm_fp.kept_beats(SimpleNamespace(sample=samples, symbol=symbols), fs, len(signal))

    assert [symbols[i] for i in index] == list(kept_symbols)
    np.testing.assert_allclose(pre_rr, [r[0] for r in rr])


def test_exceeds_needs_more_than_the_larger_std():
    reference = [0.01, 0.01, 0.01]
    assert rhythm_fp.exceeds([0.05, 0.06, 0.07], reference)
    assert not rhythm_fp.exceeds([0.00, 0.02, 0.10], reference)
    assert not rhythm_fp.exceeds([0.00, 0.00, 0.00], [0.05, 0.06, 0.07])


def _beats():
    return pd.DataFrame({
        "record_id": ["a"] * 6 + ["b"] * 4,
        "group": ["AF", "AF", "AF", "AF", "sinus", "sinus", "AF", "AF", "AF", "AF"],
        "aami": ["N", "N", "N", "S", "N", "N", "N", "N", "V", "V"],
    })


def test_count_groups_counts_false_positives_and_regular_timing_changes():
    score = np.array([0.9, 0.8, 0.1, 0.9, 0.1, 0.2, 0.7, 0.1, 0.9, 0.2])
    call = np.array(["S", "V", "N", "S", "N", "N", "S", "N", "V", "N"])
    regular = np.array([0.1, 0.8, 0.9, 0.1, 0.1, 0.9, 0.1, 0.1, 0.3, 0.2])

    out = rhythm_fp.count_groups(_beats(), score, call, regular, 0.5).set_index(["record_id", "group"])

    af = out.loc[("a", "AF")]
    assert (af["n_N"], af["fp"], af["fp_as_S"], af["fp_as_V"]) == (3, 2, 1, 1)
    assert (af["fp_gone_regular"], af["fp_new_regular"]) == (1, 1)
    assert (af["n_S"], af["S_flagged"], af["S_lost_regular"]) == (1, 1, 1)
    assert out.loc[("a", "sinus"), "fp_new_regular"] == 1
    assert (out.loc[("all", "AF"), "n_N"], out.loc[("all", "AF"), "fp"]) == (5, 3)
    assert (out.loc[("b", "AF"), "n_V"], out.loc[("b", "AF"), "V_flagged"],
            out.loc[("b", "AF"), "V_lost_regular"]) == (2, 1, 1)


def test_summary_uses_the_records_own_sinus_beats_when_it_has_them():
    rows = []
    for seed, (a_af, a_sinus, b_af, b_sinus_other) in enumerate([(50, 40, 50, 0), (52, 42, 52, 0)]):
        for record, group, fp in (("a", "AF", a_af), ("a", "sinus", a_sinus), ("b", "AF", b_af),
                                  ("c", "sinus", b_sinus_other), ("all", "AF", a_af + b_af), ("all", "sinus", a_sinus)):
            n = 200 if record == "all" else 100
            rows.append({"dataset": "DS2", "threshold_kind": "selected", "seed": seed, "record_id": record,
                         "group": group, "n_N": n, "fp": fp, "fp_as_S": fp, "fp_gone_regular": fp // 2})

    out = rhythm_fp.summarize(pd.DataFrame(rows)).set_index(["record_id", "group"])

    assert out.loc[("a", "AF"), "sinus_from"] == "same record"
    assert np.isclose(out.loc[("a", "AF"), "sinus_rate"], 0.41)
    assert out.loc[("b", "AF"), "sinus_from"] == "pooled"
    assert np.isclose(out.loc[("b", "AF"), "sinus_rate"], 0.205)
    assert out.loc[("b", "AF"), "excess"] and np.isclose(out.loc[("b", "AF"), "gone_regular"], 0.5)
