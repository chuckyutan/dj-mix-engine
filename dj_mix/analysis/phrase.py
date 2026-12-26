"""Phrase boundary detection for DJ mixing.

Works on top of downbeat data from analyze.py.
Uses chroma self-similarity + checkerboard-kernel novelty to find phrase
boundaries, then snaps them to the downbeat grid at 4/8/16/32-bar resolution.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import librosa
import numpy as np


@dataclass
class PhraseBoundary:
    time_s: float
    bar_number: int       # 0-indexed bar count from track start
    bars_since_last: int  # bars elapsed since previous boundary
    novelty: float        # 0.0–1.0 normalised novelty score
    phrase_len_bars: int  # likely phrase length at this boundary (4/8/16/32)


@dataclass
class PhraseResult:
    boundaries: list[PhraseBoundary] = field(default_factory=list)
    dominant_phrase_len_bars: int = 8
    beats_per_bar: int = 4
    downbeats_s: list[float] = field(default_factory=list)


# ---------------------------------------------------------------------------

def _checkerboard_novelty(R: np.ndarray, k: int = 16) -> np.ndarray:
    """Standard checkerboard-kernel novelty on a self-similarity matrix."""
    n = R.shape[0]
    half = k // 2
    kernel = np.ones((k, k), dtype=np.float32)
    kernel[:half, half:] = -1.0
    kernel[half:, :half] = -1.0

    novelty = np.zeros(n, dtype=np.float32)
    for i in range(half, n - half):
        block = R[i - half : i + half, i - half : i + half]
        if block.shape == (k, k):
            novelty[i] = float(np.sum(kernel * block))

    # Rectify and normalise to 0..1.
    novelty = np.clip(novelty, 0.0, None)
    peak = novelty.max()
    if peak > 0:
        novelty /= peak
    return novelty


def detect_phrases(
    y: np.ndarray,
    sr: int,
    downbeats_s: list[float],
    beats_per_bar: int = 4,
    phrase_lengths: tuple[int, ...] = (4, 8, 16, 32),
    novelty_threshold: float = 0.25,
    kernel_bars: int = 4,
) -> PhraseResult:
    """Detect phrase boundaries.

    Args:
        y: Mono audio signal at analysis_sr.
        sr: Sample rate of y.
        downbeats_s: Downbeat times in seconds (from analyze.py).
        beats_per_bar: Time signature numerator (4 for 4/4).
        phrase_lengths: Candidate phrase lengths in bars to consider.
        novelty_threshold: Minimum normalised novelty to register a boundary.
        kernel_bars: Checkerboard kernel half-width in bars.

    Returns:
        PhraseResult with detected boundaries and dominant phrase length.
    """
    if len(downbeats_s) < 4:
        return PhraseResult(
            boundaries=[
                PhraseBoundary(
                    time_s=downbeats_s[0] if downbeats_s else 0.0,
                    bar_number=0,
                    bars_since_last=0,
                    novelty=1.0,
                    phrase_len_bars=8,
                )
            ],
            dominant_phrase_len_bars=8,
            beats_per_bar=beats_per_bar,
            downbeats_s=list(downbeats_s),
        )

    hop = 512
    # Beat-synchronous chroma — one chroma vector per downbeat interval.
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop, bins_per_octave=36)

    # Map each downbeat time to a chroma frame index.
    db_frames = librosa.time_to_frames(
        np.array(downbeats_s, dtype=float), sr=sr, hop_length=hop
    )
    db_frames = np.clip(db_frames, 0, chroma.shape[1] - 1)

    # One aggregated chroma vector per bar (downbeat to next downbeat).
    n_bars = len(db_frames)
    chroma_bars = np.zeros((12, n_bars), dtype=np.float32)
    for i in range(n_bars):
        start = int(db_frames[i])
        end = int(db_frames[i + 1]) if i + 1 < n_bars else chroma.shape[1]
        end = max(start + 1, end)
        chroma_bars[:, i] = chroma[:, start:end].mean(axis=1)

    # L2-normalise each bar vector.
    norms = np.linalg.norm(chroma_bars, axis=0, keepdims=True) + 1e-9
    chroma_bars = chroma_bars / norms

    # Self-similarity matrix (cosine similarity → [0, 1]).
    R = (chroma_bars.T @ chroma_bars).astype(np.float32)
    R = (R + 1.0) / 2.0  # shift from [-1,1] to [0,1]

    # Novelty via checkerboard kernel (kernel_bars sets resolution).
    novelty = _checkerboard_novelty(R, k=kernel_bars * 2)

    # Snap to valid phrase-length multiples, starting from bar 0.
    bar_times = np.array(downbeats_s, dtype=float)
    candidate_bars: set[int] = {0}
    for start in range(0, n_bars):
        for pl in phrase_lengths:
            candidate_bars.add(start + pl)

    # Keep only bars within the track and with sufficient novelty.
    boundaries: list[PhraseBoundary] = []
    prev_bar = 0
    for bar_idx in sorted(candidate_bars):
        if bar_idx >= n_bars:
            continue
        nov = float(novelty[bar_idx])
        if bar_idx == 0 or nov >= novelty_threshold:
            bars_since = bar_idx - prev_bar
            # Assign the phrase_len based on the gap to the previous boundary.
            pl = _nearest_phrase_len(bars_since, phrase_lengths)
            boundaries.append(
                PhraseBoundary(
                    time_s=float(bar_times[bar_idx]),
                    bar_number=bar_idx,
                    bars_since_last=bars_since,
                    novelty=nov,
                    phrase_len_bars=pl,
                )
            )
            prev_bar = bar_idx

    if not boundaries:
        # Fallback: every 8 bars is a phrase boundary.
        for bar_idx in range(0, n_bars, 8):
            bars_since = bar_idx - (boundaries[-1].bar_number if boundaries else 0)
            boundaries.append(
                PhraseBoundary(
                    time_s=float(bar_times[bar_idx]),
                    bar_number=bar_idx,
                    bars_since_last=bars_since,
                    novelty=0.0,
                    phrase_len_bars=8,
                )
            )

    dominant = _dominant_phrase_len(boundaries, phrase_lengths)
    return PhraseResult(
        boundaries=boundaries,
        dominant_phrase_len_bars=dominant,
        beats_per_bar=beats_per_bar,
        downbeats_s=list(downbeats_s),
    )


def _nearest_phrase_len(bars: int, options: tuple[int, ...]) -> int:
    if bars <= 0:
        return options[0]
    return min(options, key=lambda pl: abs(pl - bars))


def _dominant_phrase_len(boundaries: list[PhraseBoundary], options: tuple[int, ...]) -> int:
    if not boundaries:
        return 8
    counts: dict[int, int] = {}
    for b in boundaries:
        pl = b.phrase_len_bars
        counts[pl] = counts.get(pl, 0) + 1
    return max(counts, key=lambda k: counts[k])
