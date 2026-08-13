"""
test_signal_edit.py

Unit tests for src/augment/signal_edit.py.

Uses a synthetic ECG-like fixture (repeating Gaussian-bump "beats") instead
of real PTB-XL data, so tests are fast, deterministic, and don't depend on
dataset availability in CI.
"""

import numpy as np
import pytest

from src.augment.signal_edit import (
    edit_qrs_duration,
    edit_rhythm_regularity,
    edit_rr_interval,
    edit_twave_inversion,
    find_r_peaks,
)

FS = 250  # Hz, matches typical PTB-XL sampling rate used later in the project


def make_synthetic_ecg(n_beats: int = 6, bpm: float = 72.0, fs: int = FS) -> np.ndarray:
    """Generate a repeating synthetic ECG-like signal with clear R-peaks."""
    rr_samples = int((60.0 / bpm) * fs)
    beat = np.zeros(rr_samples)

    # crude QRS spike
    qrs_center = rr_samples // 4
    qrs_width = int(0.05 * fs)
    x = np.arange(rr_samples)
    beat += 1.5 * np.exp(-0.5 * ((x - qrs_center) / (qrs_width / 4)) ** 2)

    # crude T-wave bump after the QRS
    twave_center = qrs_center + int(0.2 * fs)
    twave_width = int(0.08 * fs)
    beat += 0.3 * np.exp(-0.5 * ((x - twave_center) / (twave_width / 2)) ** 2)

    signal = np.tile(beat, n_beats)
    noise = np.random.default_rng(seed=1).normal(0, 0.01, size=signal.shape)
    return signal + noise


@pytest.fixture
def ecg_signal():
    return make_synthetic_ecg()


# ---------------------------------------------------------------------------
# Peak detection sanity check (used by all edit functions)
# ---------------------------------------------------------------------------

def test_find_r_peaks_detects_expected_count(ecg_signal):
    peaks = find_r_peaks(ecg_signal, FS)
    # 6 synthetic beats -> expect 5-6 peaks detected (edge beats can be missed)
    assert 5 <= len(peaks) <= 6


# ---------------------------------------------------------------------------
# 1. QRS Duration
# ---------------------------------------------------------------------------

def test_edit_qrs_duration_widen(ecg_signal):
    edited, gt = edit_qrs_duration(ecg_signal, FS, delta_ms=40)
    assert gt["question_type"] == "qrs_duration"
    assert gt["delta_ms"] == 40
    assert gt["new_duration_ms"] == gt["original_duration_ms"] + 40
    assert gt["label"] == "prolonged"
    assert len(edited) != len(ecg_signal)  # signal length changes due to stretch


def test_edit_qrs_duration_narrow(ecg_signal):
    _edited, gt = edit_qrs_duration(ecg_signal, FS, delta_ms=-30)
    assert gt["delta_ms"] == -30
    assert gt["label"] in ("normal", "shortened")


def test_edit_qrs_duration_raises_on_no_peaks():
    flat_signal = np.zeros(500)
    with pytest.raises(ValueError):
        edit_qrs_duration(flat_signal, FS, delta_ms=40)


# ---------------------------------------------------------------------------
# 2. Rhythm Regularity
# ---------------------------------------------------------------------------

def test_edit_rhythm_regularity_irregularize(ecg_signal):
    edited, gt = edit_rhythm_regularity(ecg_signal, FS, mode="irregularize", jitter_ms=100)
    assert gt["question_type"] == "rhythm_regularity"
    assert gt["mode"] == "irregularize"
    assert "rr_std_ms" in gt
    assert isinstance(edited, np.ndarray)


def test_edit_rhythm_regularity_regularize(ecg_signal):
    _edited, gt = edit_rhythm_regularity(ecg_signal, FS, mode="regularize")
    assert gt["mode"] == "regularize"
    assert gt["label"] in ("regular", "irregular")


def test_edit_rhythm_regularity_raises_on_too_few_peaks():
    short_signal = np.random.default_rng(0).normal(0, 0.01, size=50)
    with pytest.raises(ValueError):
        edit_rhythm_regularity(short_signal, FS, mode="irregularize")


# ---------------------------------------------------------------------------
# 3. T-Wave Inversion
# ---------------------------------------------------------------------------

def test_edit_twave_inversion_flips_polarity(ecg_signal):
    edited, gt = edit_twave_inversion(ecg_signal, FS)
    assert gt["question_type"] == "twave_inversion"
    assert gt["inverted"] is True
    assert gt["label"] == "inverted"
    # edited segment should differ from original at the T-wave window
    assert not np.allclose(edited, ecg_signal)


def test_edit_twave_inversion_raises_on_bad_window(ecg_signal):
    with pytest.raises(ValueError):
        edit_twave_inversion(ecg_signal, FS, twave_window_ms=(400, 300))  # start > end


# ---------------------------------------------------------------------------
# 4. R-R Interval (Heart Rate)
# ---------------------------------------------------------------------------

def test_edit_rr_interval_tachycardic(ecg_signal):
    _edited, gt = edit_rr_interval(ecg_signal, FS, target_bpm=130)
    assert gt["question_type"] == "rr_interval"
    assert gt["target_bpm"] == 130.0
    assert gt["label"] == "tachycardic"


def test_edit_rr_interval_bradycardic(ecg_signal):
    _edited, gt = edit_rr_interval(ecg_signal, FS, target_bpm=45)
    assert gt["label"] == "bradycardic"


def test_edit_rr_interval_normal(ecg_signal):
    # target close to the synthetic signal's own ~72 BPM
    _edited, gt = edit_rr_interval(ecg_signal, FS, target_bpm=75)
    assert gt["label"] == "normal"


def test_edit_rr_interval_raises_on_too_few_peaks():
    short_signal = np.random.default_rng(0).normal(0, 0.01, size=30)
    with pytest.raises(ValueError):
        edit_rr_interval(short_signal, FS, target_bpm=90)
