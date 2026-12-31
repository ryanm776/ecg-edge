"""scripts/check_incart.py: the alignment measure and the file check (synthetic data, no downloads)."""
import hashlib
import importlib.util
from pathlib import Path

import numpy as np

SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
_spec = importlib.util.spec_from_file_location("check_incart", SCRIPTS / "check_incart.py")
check_incart = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(check_incart)


def test_record_row_measures_shifted_annotations_and_peak_height():
    peaks = np.arange(500, 9500, 360)
    t = np.arange(10000)
    raw = -1.5 * np.exp(-0.5 * ((t[:, None] - peaks) / 6.0) ** 2).sum(axis=1)
    symbols = ["N"] * (len(peaks) - 1) + ["V"]

    aligned = check_incart.record_row("r", raw, peaks, symbols, 360)
    shifted = check_incart.record_row("r", raw, peaks - 20, symbols, 360)

    assert abs(aligned["median_offset"]) <= 1 and aligned["within_8"] == 1
    assert abs(shifted["median_offset"] - 20) <= 1 and shifted["within_8"] == 0
    assert 0.9 < aligned["qrs_peak_mV"] < 1.6
    assert (aligned["N"], aligned["S"], aligned["V"]) == (len(peaks) - 1, 0, 1)


def test_bad_files_reports_missing_and_changed_files(tmp_path):
    lines = []
    for name in ("I01.hea", "I01.dat", "I01.atr"):
        (tmp_path / name).write_bytes(name.encode())
        lines.append(f"{hashlib.sha256(name.encode()).hexdigest()} {name}")
    (tmp_path / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n")
    assert check_incart.bad_files(tmp_path, ["I01"]) == []

    (tmp_path / "I01.dat").write_bytes(b"changed")
    (tmp_path / "I01.atr").unlink()
    assert check_incart.bad_files(tmp_path, ["I01"]) == ["I01.dat", "I01.atr"]
