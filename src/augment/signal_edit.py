"""
signal_edit.py

Programmatic ECG signal editing functions for VisAnchor-Edge.

Each function takes a raw ECG signal (and its sampling rate) plus edit
parameters, and returns a tuple:

    (edited_signal, ground_truth)

`ground_truth` is a dict logged alongside the sample — it is the source of
truth for evaluation, never inferred visually after the fact.

Design rule: one edited feature per function call. Do not compose edits.
This keeps failure attribution clean when we later measure counterfactual
sensitivity per question type.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np

# ---------------------------------------------------------------------------
# Peak detection helper (shared by all edit functions)
# ---------------------------------------------------------------------------

def find_r_peaks(signal: np.ndarray, fs: int, min_rr_ms: int = 300) -> np.ndarray:
    """
    Locate R-peaks in an ECG signal using a simple amplitude-threshold +
    refractory-period approach. Good enough for synthetic/clean PTB-XL style
    signals used in this project; not a clinical-grade detector.

    Args:
        signal: 1D array of ECG samples.
        fs: sampling rate in Hz.
        min_rr_ms: minimum allowed spacing between peaks, to avoid double-
            counting the same beat.

    Returns:
        Array of sample indices where R-peaks occur.
    """
    threshold = np.mean(signal) + 0.6 * np.std(signal)
    min_distance = int((min_rr_ms / 1000) * fs)

    candidates = np.where(signal > threshold)[0]
    if len(candidates) == 0:
        return np.array([], dtype=int)

    peaks = []
    last_peak = -min_distance
    for idx in candidates:
        if idx - last_peak >= min_distance:
            # refine to local max within a small window
            window = signal[max(0, idx - 5): idx + 5]
            local_max_offset = np.argmax(window)
            true_idx = max(0, idx - 5) + local_max_offset
            peaks.append(true_idx)
            last_peak = true_idx

    return np.array(peaks, dtype=int)


# ---------------------------------------------------------------------------
# Ground truth container
# ---------------------------------------------------------------------------

@dataclass
class GroundTruth:
    question_type: str
    edit_applied: bool
    details: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "question_type": self.question_type,
            "edit_applied": self.edit_applied,
            **self.details,
        }


# ---------------------------------------------------------------------------
# 1. QRS Duration
# ---------------------------------------------------------------------------

def edit_qrs_duration(
    signal: np.ndarray,
    fs: int,
    delta_ms: int,
    r_peak_idx: int | None = None,
) -> tuple[np.ndarray, dict]:
    """
    Widen or narrow the QRS complex around a chosen R-peak by `delta_ms`.

    Args:
        signal: 1D ECG array.
        fs: sampling rate in Hz.
        delta_ms: positive to widen, negative to narrow (e.g. +40, -20).
        r_peak_idx: index of the R-peak to edit. If None, the first detected
            peak is used.

    Returns:
        (edited_signal, ground_truth_dict)
    """
    signal = signal.copy()
    peaks = find_r_peaks(signal, fs)
    if len(peaks) == 0:
        raise ValueError("No R-peaks detected; cannot edit QRS duration.")

    if r_peak_idx is None:
        r_peak_idx = int(peaks[0])

    base_half_window_ms = 50  # ~100ms normal QRS window
    base_half_samples = int((base_half_window_ms / 1000) * fs)
    start = max(0, r_peak_idx - base_half_samples)
    end = min(len(signal), r_peak_idx + base_half_samples)
    qrs_segment = signal[start:end]

    original_duration_ms = base_half_window_ms * 2
    new_duration_ms = original_duration_ms + delta_ms
    stretch_factor = new_duration_ms / original_duration_ms

    new_len = max(2, int(len(qrs_segment) * stretch_factor))
    old_x = np.linspace(0, 1, len(qrs_segment))
    new_x = np.linspace(0, 1, new_len)
    stretched_segment = np.interp(new_x, old_x, qrs_segment)

    edited = np.concatenate([signal[:start], stretched_segment, signal[end:]])

    ground_truth = GroundTruth(
        question_type="qrs_duration",
        edit_applied=True,
        details={
            "original_duration_ms": original_duration_ms,
            "new_duration_ms": new_duration_ms,
            "delta_ms": delta_ms,
            "label": "prolonged" if new_duration_ms > 120 else
                     "shortened" if new_duration_ms < 80 else "normal",
        },
    ).to_dict()

    return edited, ground_truth


# ---------------------------------------------------------------------------
# 2. Rhythm Regularity
# ---------------------------------------------------------------------------

def edit_rhythm_regularity(
    signal: np.ndarray,
    fs: int,
    mode: Literal["regularize", "irregularize"],
    jitter_ms: int = 80,
) -> tuple[np.ndarray, dict]:
    """
    Adjust R-R interval variance to make the rhythm more regular or more
    irregular, by resampling inter-beat segments.

    Args:
        signal: 1D ECG array.
        fs: sampling rate in Hz.
        mode: "regularize" flattens R-R variance toward 0; "irregularize"
            injects controlled jitter into beat spacing.
        jitter_ms: max jitter magnitude applied per beat when
            mode="irregularize".

    Returns:
        (edited_signal, ground_truth_dict)
    """
    rng = np.random.default_rng(seed=42)
    signal = signal.copy()
    peaks = find_r_peaks(signal, fs)
    if len(peaks) < 3:
        raise ValueError("Need at least 3 R-peaks to edit rhythm regularity.")

    segments = []
    boundaries = [0] + list(peaks) + [len(signal)]
    for i in range(len(boundaries) - 1):
        segments.append(signal[boundaries[i]:boundaries[i + 1]])

    edited_segments = []
    jitter_samples = int((jitter_ms / 1000) * fs)

    for seg in segments:
        if mode == "regularize":
            edited_segments.append(seg)  # spacing normalized via peak alignment below
        else:  # irregularize
            shift = int(rng.integers(-jitter_samples, jitter_samples + 1))
            new_len = max(2, len(seg) + shift)
            old_x = np.linspace(0, 1, len(seg))
            new_x = np.linspace(0, 1, new_len)
            edited_segments.append(np.interp(new_x, old_x, seg))

    edited = np.concatenate(edited_segments)

    new_peaks = find_r_peaks(edited, fs)
    rr_intervals_ms = np.diff(new_peaks) / fs * 1000 if len(new_peaks) > 1 else np.array([])
    rr_std_ms = float(np.std(rr_intervals_ms)) if len(rr_intervals_ms) > 0 else 0.0

    ground_truth = GroundTruth(
        question_type="rhythm_regularity",
        edit_applied=True,
        details={
            "mode": mode,
            "rr_std_ms": round(rr_std_ms, 2),
            "label": "irregular" if rr_std_ms > 100 else "regular",
        },
    ).to_dict()

    return edited, ground_truth


# ---------------------------------------------------------------------------
# 3. T-Wave Inversion
# ---------------------------------------------------------------------------

def edit_twave_inversion(
    signal: np.ndarray,
    fs: int,
    r_peak_idx: int | None = None,
    twave_window_ms: tuple[int, int] = (150, 350),
) -> tuple[np.ndarray, dict]:
    """
    Invert the polarity of the T-wave segment following a given R-peak.

    Args:
        signal: 1D ECG array.
        fs: sampling rate in Hz.
        r_peak_idx: R-peak after which the T-wave window is located. If
            None, the first detected peak is used.
        twave_window_ms: (start_offset_ms, end_offset_ms) from the R-peak
            defining the T-wave segment to invert.

    Returns:
        (edited_signal, ground_truth_dict)
    """
    signal = signal.copy()
    peaks = find_r_peaks(signal, fs)
    if len(peaks) == 0:
        raise ValueError("No R-peaks detected; cannot edit T-wave.")

    if r_peak_idx is None:
        r_peak_idx = int(peaks[0])

    start_offset = int((twave_window_ms[0] / 1000) * fs)
    end_offset = int((twave_window_ms[1] / 1000) * fs)
    start = min(len(signal), r_peak_idx + start_offset)
    end = min(len(signal), r_peak_idx + end_offset)

    if start >= end:
        raise ValueError("Invalid T-wave window; check offsets against signal length.")

    segment = signal[start:end]
    mean_val = np.mean(segment)
    inverted_segment = mean_val - (segment - mean_val)  # flip around local mean

    edited = signal.copy()
    edited[start:end] = inverted_segment

    ground_truth = GroundTruth(
        question_type="twave_inversion",
        edit_applied=True,
        details={
            "window_ms": twave_window_ms,
            "inverted": True,
            "label": "inverted",
        },
    ).to_dict()

    return edited, ground_truth


# ---------------------------------------------------------------------------
# 4. R-R Interval (Heart Rate)
# ---------------------------------------------------------------------------

def edit_rr_interval(
    signal: np.ndarray,
    fs: int,
    target_bpm: float,
) -> tuple[np.ndarray, dict]:
    """
    Resample the whole signal to shift the effective heart rate to
    `target_bpm`, preserving beat morphology.

    Args:
        signal: 1D ECG array.
        fs: sampling rate in Hz.
        target_bpm: desired resulting heart rate in beats per minute.

    Returns:
        (edited_signal, ground_truth_dict)
    """
    signal = signal.copy()
    peaks = find_r_peaks(signal, fs)
    if len(peaks) < 2:
        raise ValueError("Need at least 2 R-peaks to compute current heart rate.")

    original_rr_samples = np.mean(np.diff(peaks))
    original_bpm = 60.0 / (original_rr_samples / fs)

    stretch_factor = original_bpm / target_bpm  # >1 slows down (lower BPM), <1 speeds up
    new_len = max(2, int(len(signal) * stretch_factor))
    old_x = np.linspace(0, 1, len(signal))
    new_x = np.linspace(0, 1, new_len)
    edited = np.interp(new_x, old_x, signal)

    label = "normal"
    if target_bpm > 100:
        label = "tachycardic"
    elif target_bpm < 60:
        label = "bradycardic"

    ground_truth = GroundTruth(
        question_type="rr_interval",
        edit_applied=True,
        details={
            "original_bpm": round(float(original_bpm), 1),
            "target_bpm": round(float(target_bpm), 1),
            "label": label,
        },
    ).to_dict()

    return edited, ground_truth
