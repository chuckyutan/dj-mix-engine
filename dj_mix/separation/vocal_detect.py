"""Find vocal-active regions in a Demucs-separated vocals stem.

M1-grade heuristic: RMS thresholding + downbeat snapping. Good enough to
locate the first vocal phrase; M3 can swap in a CRNN VAD if needed.
"""

from __future__ import annotations

import numpy as np


def vocals_active_envelope(vocals: np.ndarray, sr: int,
                           window_s: float = 0.5,
                           hop_s: float = 0.1) -> tuple[np.ndarray, np.ndarray]:
    """Compute the RMS envelope of the vocals stem at hop_s resolution.
    Returns (times_s, rms_dbfs)."""
    mono = vocals.mean(axis=1) if vocals.ndim > 1 else vocals
    window = int(window_s * sr)
    hop = int(hop_s * sr)
    if hop <= 0 or window <= 0:
        return np.array([]), np.array([])
    n_frames = max(0, 1 + (len(mono) - window) // hop)
    rms = np.empty(n_frames, dtype=np.float32)
    for i in range(n_frames):
        chunk = mono[i * hop : i * hop + window]
        rms[i] = float(np.sqrt(np.mean(chunk ** 2)))
    times = np.arange(n_frames) * hop_s
    rms_db = 20 * np.log10(np.maximum(rms, 1e-9))
    return times, rms_db


def find_first_vocal_phrase(
    vocals: np.ndarray,
    sr: int,
    downbeats_s: list[float],
    *,
    phrase_bars: int = 8,
    beats_per_bar: int = 4,
    bpm: float = 120.0,
    rms_threshold_db: float = -40.0,
    min_active_ratio: float = 0.4,
    detection_hop_s: float = 0.1,
    detection_window_s: float = 0.5,
) -> tuple[float, float]:
    """Find the first downbeat-aligned region where vocals are sustainedly active
    for `phrase_bars` worth of time.

    Returns: (start_s, end_s) in the vocals stem's timeline.
    """
    if not downbeats_s:
        return 0.0, phrase_bars * beats_per_bar * 60.0 / bpm

    times, rms_db = vocals_active_envelope(vocals, sr,
                                           window_s=detection_window_s,
                                           hop_s=detection_hop_s)
    if len(times) == 0:
        return float(downbeats_s[0]), float(downbeats_s[0]) + phrase_bars * beats_per_bar * 60.0 / bpm

    active = rms_db > rms_threshold_db
    phrase_dur_s = phrase_bars * beats_per_bar * 60.0 / bpm
    n_frames = int(round(phrase_dur_s / detection_hop_s))

    for db_s in downbeats_s:
        idx = int(np.argmin(np.abs(times - db_s)))
        end_idx = idx + n_frames
        if end_idx > len(active):
            break
        if active[idx:end_idx].mean() >= min_active_ratio:
            return float(db_s), float(db_s + phrase_dur_s)

    # Fallback: first frame where vocals first cross threshold, snapped to nearest downbeat <=.
    first_active = np.argmax(active) if active.any() else 0
    t = float(times[first_active])
    db_arr = np.array(downbeats_s)
    candidates = db_arr[db_arr <= t]
    db = float(candidates[-1]) if len(candidates) else float(downbeats_s[0])
    return db, db + phrase_dur_s
