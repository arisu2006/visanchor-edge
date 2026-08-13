# Counterfactual Editing Spec — ECG Question Types

**Project:** VisAnchor-Edge
**Date locked:** 13 Aug 2026
**Status:** v0.1-scope-locked

## Purpose

This document defines the 4 question types used to build the ECG triplet
dataset (real / counterfactual / blind). Each question type must have a
**programmatically computed ground truth** — never a subjectively judged
label — so that grounding failure can be measured objectively rather than
argued about later.

A triplet = one base ECG signal rendered three ways:

- **Real** — the true waveform, rendered normally.
- **Counterfactual** — the same waveform with one feature edited by a known,
  logged amount (e.g. QRS widened by +40ms).
- **Blind** — a black/blank image the model must answer about anyway; used to
  compute the blind-confidence gap (does the model guess instead of admitting
  it can't see anything?).

## The 4 Question Types

### 1. QRS Duration
- **Feature edited:** width of the QRS complex.
- **Edit method:** stretch/compress the QRS window in samples, re-interpolate,
  splice back into the signal.
- **Ground truth:** exact delta in milliseconds, logged at edit time (e.g.
  "QRS widened from 90ms to 130ms").
- **Question template:** "Is the QRS complex duration normal, prolonged, or
  shortened?"
- **Clinical grounding:** normal QRS = 80–100ms; >120ms = prolonged
  (bundle-branch-block-like pattern).

### 2. Rhythm Regularity
- **Feature edited:** variance of R-R intervals across the strip.
- **Edit method:** inject controlled jitter into R-peak timing (irregular) or
  flatten timing to near-zero variance (regular).
- **Ground truth:** computed R-R interval standard deviation before/after
  edit, logged as a number, not a label.
- **Question template:** "Is the rhythm regular or irregular?"
- **Clinical grounding:** low R-R variance = regular sinus rhythm; high
  variance = irregular (e.g. AFib-like pattern).

### 3. T-Wave Inversion
- **Feature edited:** polarity/sign of the T-wave segment.
- **Edit method:** isolate the T-wave window (post-QRS, pre-next-P-wave),
  multiply amplitude by -1, smooth the splice boundaries.
- **Ground truth:** boolean flag (inverted / not inverted), set directly by
  the edit function — never inferred after the fact.
- **Question template:** "Is the T-wave upright (positive) or inverted
  (negative)?"
- **Clinical grounding:** T-wave inversion can indicate ischemia; a clean
  binary feature with an unambiguous edit.

### 4. R-R Interval (Heart Rate)
- **Feature edited:** spacing between successive R-peaks.
- **Edit method:** resample the signal to compress/expand inter-beat spacing
  by a known factor, preserving morphology.
- **Ground truth:** exact R-R interval in ms and derived BPM, logged at edit
  time.
- **Question template:** "Is the heart rate normal, fast (tachycardic), or
  slow (bradycardic)?"
- **Clinical grounding:** normal resting ~60–100 BPM; edits push the signal
  clearly outside that band so the correct answer is unambiguous.

## Design Rules (apply to all 4 types)

1. **Ground truth is computed at edit time, never labeled after the fact.**
   Every edit function returns `(edited_signal, ground_truth_dict)`.
2. **Edits must be reversible/loggable.** Store the exact parameters used
   (delta ms, multiplier, etc.) alongside each generated sample.
3. **One edited feature per counterfactual.** Never combine two edits in a
   single counterfactual sample — keeps attribution clean.
4. **Blind condition uses the same question text** as the real/counterfactual
   pair, but the image is fully occluded — this isolates whether the model is
   actually looking or pattern-matching from language priors.
5. **Modality-agnostic naming.** These 4 types are ECG-specific, but the
   editing *interface* (`edit_fn(signal, params) -> (signal, ground_truth)`)
   is designed to be reused for PPG (Phase 5) and EEG (Phase 5) with
   modality-specific feature sets swapped in.

## Next Step (14 Aug)

Implement each edit as a function in `src/augment/signal_edit.py`, one
function per question type, each unit-tested against known-good synthetic
ECG fixtures.
