"""Shared beat-stability heuristic: is a detected BPM trustworthy, or is the
beat tracker just returning SOME number for material that has no real steady
pulse (beatless ambient/drone/field-recording)?

Used by both the full M1 analysis pipeline (`analyze.py`, RhythmExtractor2013)
and the lightweight metadata extractor (`essentia_extractor.py`, librosa) so
the two independent BPM estimators apply the same confidence rule.
"""
from __future__ import annotations

import numpy as np

# Real 4/4 electronic-music tracks consistently land
# well under 10% (steady club tempo); beatless ambient/drone/field-recording
# material that the beat tracker still assigns SOME bpm to (it always returns
# a number - there's no "no beat" case) has been observed around 20% (e.g. a
# genuinely beatless ambient track measured at 19.96%). 12% sits between the
# two clusters with margin on both sides.
TEMPO_STABILITY_CONFIDENT_MAX_PERCENT = 12.0


def tempo_stability_percent(beat_times: np.ndarray) -> float:
    """Coefficient of variation (%) of inter-beat intervals."""
    beat_times = np.asarray(beat_times, dtype=float)
    if len(beat_times) < 2:
        return 0.0
    intervals = np.diff(beat_times)
    mean = np.mean(intervals)
    return float((np.std(intervals) / mean) * 100.0) if mean > 0 else 0.0


def is_tempo_confident(beat_times: np.ndarray) -> bool:
    return tempo_stability_percent(beat_times) < TEMPO_STABILITY_CONFIDENT_MAX_PERCENT
