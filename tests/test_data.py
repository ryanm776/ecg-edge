"""Lead selection in ecg/data.py (headers from tests/fixtures, no signals, no network)."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import wfdb

from ecg import data

ROOT = Path(__file__).resolve().parent
HEADERS = ROOT / "fixtures" / "mitdb_headers"
_spec = importlib.util.spec_from_file_location("train", ROOT.parent / "scripts" / "train.py")
train = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(train)

FS = 360
SAMPLES = np.arange(300, 3300, 300)
SYMBOLS = ["N", "N", "V", "N", "N", "A", "N", "N", "N", "N"]


@pytest.mark.parametrize("record_id", train.DS1_RECORDS + train.DS2_RECORDS)
def test_every_split_record_reads_mlii(record_id):
    names = wfdb.rdheader(str(HEADERS / record_id)).sig_name

    assert names[data.lead_index(names)] == "MLII"


def test_record_114_is_the_only_split_record_without_mlii_in_channel_0():
    swapped = [r for r in train.DS1_RECORDS + train.DS2_RECORDS
               if wfdb.rdheader(str(HEADERS / r)).sig_name[0] != "MLII"]

    assert swapped == ["114"]
    assert data.lead_index(wfdb.rdheader(str(HEADERS / "114")).sig_name) == 1


def test_lead_index_raises_when_the_lead_is_missing():
    with pytest.raises(ValueError):
        data.lead_index(["V1", "V5"])


def _fake_record(sig_names, rng):
    t = np.arange(4000) / FS
    mlii = np.sin(2 * np.pi * 1.2 * t) + 0.1 * rng.standard_normal(len(t))
    other = np.cos(2 * np.pi * 3.0 * t)
    columns = {"MLII": mlii, "V5": other}
    return SimpleNamespace(fs=FS, sig_name=sig_names, p_signal=np.column_stack([columns[n] for n in sig_names]))


def _build(monkeypatch, sig_names, **kwargs):
    record = _fake_record(sig_names, np.random.default_rng(0))
    annotation = SimpleNamespace(sample=SAMPLES, symbol=SYMBOLS)
    monkeypatch.setattr(data, "ensure_mitdb_cached", lambda data_dir, records: None)
    monkeypatch.setattr(data, "load_record", lambda rec, data_dir: (record, annotation))
    return data.build_dataset(["r"], "unused", **kwargs)


def test_build_dataset_reads_mlii_whatever_its_channel(monkeypatch):
    mlii_first = _build(monkeypatch, ["MLII", "V5"])
    mlii_second = _build(monkeypatch, ["V5", "MLII"])

    for a, b in zip(mlii_first, mlii_second):
        np.testing.assert_array_equal(a, b)


def test_build_dataset_lead_none_reads_channel_0(monkeypatch):
    legacy = _build(monkeypatch, ["V5", "MLII"], lead=None)
    v5 = _build(monkeypatch, ["MLII", "V5"], lead="V5")

    for a, b in zip(legacy, v5):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("kwargs, expected", [({}, 10), ({"rr_lookback": 30}, 30)])
def test_build_dataset_passes_rr_lookback_to_extraction(monkeypatch, kwargs, expected):
    from ecg import features

    seen = []
    real = features.extract_beats_from_record
    monkeypatch.setattr(features, "extract_beats_from_record",
                        lambda *a, **kw: seen.append(kw["rr_lookback"]) or real(*a, **kw))

    _build(monkeypatch, ["MLII", "V5"], **kwargs)

    assert seen == [expected] and features.RR_LOOKBACK == 10


def _incart(monkeypatch, lead_names, comments=("<age>: 65", "patient 7")):
    fs, seconds = 257, 40
    samples = np.arange(2, 38) * fs
    t = np.arange(fs * seconds)
    qrs = np.exp(-0.5 * ((t[:, None] - samples) / 3.0) ** 2).sum(axis=1)
    signals = np.column_stack([qrs if name == "II" else np.zeros(len(t)) for name in lead_names])
    symbols = ["N"] * 10 + ["A", "V", "F"] + ["N"] * 23
    monkeypatch.setattr(data, "_ensure_cached", lambda *a: None)
    monkeypatch.setattr(data.wfdb, "rdrecord", lambda path: SimpleNamespace(
        fs=fs, sig_name=lead_names, p_signal=signals, comments=list(comments)))
    monkeypatch.setattr(data.wfdb, "rdann", lambda path, extension: SimpleNamespace(sample=samples, symbol=symbols))


def test_incart_beats_keep_their_position_and_rr_after_resampling(monkeypatch):
    _incart(monkeypatch, ["I", "II", "V1"])

    raw, samples, _, patient = data.load_incart_record("I13", "unused")

    assert len(raw) == 40 * 360 and patient == "incartdb/patient7"
    np.testing.assert_array_equal(samples, np.arange(2, 38) * 360)
    for s in samples:
        assert np.argmax(raw[s - 100:s + 100]) == 100
    X_spec, X_rr, symbols, record_ids, patients = data.build_incart_dataset("unused", record_list=["I13"])
    assert X_spec.shape == (33, 33, 12, 1)  # 36 beats without the first, the last and the F beat
    np.testing.assert_allclose(X_rr[:, :3], 1.0)
    assert symbols.tolist().count("A") == symbols.tolist().count("V") == 1 and "F" not in symbols
    assert set(record_ids) == {"incartdb/I13"} and set(patients) == {"incartdb/patient7"}


def test_incart_augmentation_puts_each_jittered_copy_after_its_beat(monkeypatch):
    _incart(monkeypatch, ["II"])

    plain = data.build_incart_dataset("unused", record_list=["I13"])
    paired = data.build_incart_dataset("unused", augment=True, seed=[42, 1], record_list=["I13"])

    np.testing.assert_array_equal(paired[0][::2], plain[0])
    for column in (1, 2, 3, 4):
        np.testing.assert_array_equal(paired[column][::2], plain[column])
        np.testing.assert_array_equal(paired[column][1::2], plain[column])


def test_incart_needs_lead_ii_and_a_patient_number(monkeypatch):
    _incart(monkeypatch, ["I", "V1"])
    with pytest.raises(ValueError, match="'II'"):
        data.load_incart_record("I13", "unused")
    _incart(monkeypatch, ["II"], comments=())
    with pytest.raises(ValueError, match="patient"):
        data.load_incart_record("I13", "unused")
