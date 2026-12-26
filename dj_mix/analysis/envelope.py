"""Per-band amplitude envelope estimation for DJ recipe automation.

Produces bar-level and frame-level envelopes from audio, for use as:
  - gain automation curves in transitions
  - bass swap timing (low-band envelope)
  - texture / hi-hat entry detection (high-band envelope)

Two output resolutions:
  frame_* — 50ms hops; for fine DSP, sidechain sim, etc.
  bar_*   — one value per downbeat-to-downbeat interval; for recipe params.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import librosa
import numpy as np


@dataclass
class EnvelopeResult:
    # --- frame-level (frame_hop_s resolution) --------------------------------
    frame_hop_s: float
    # dB-scale arrays; shape (n_frames,)
    low_frame_db: np.ndarray
    mid_frame_db: np.ndarray
    high_frame_db: np.ndarray
    rms_frame_db: np.ndarray

    # --- bar-level (one value per bar) ---------------------------------------
    bar_times_s: list[float]
    low_bar_db: list[float]
    mid_bar_db: list[float]
    high_bar_db: list[float]
    rms_bar_db: list[float]
    peak_bar_db: list[float]   # true dB peak within each bar

    # --- track-level summary -------------------------------------------------
    dynamic_range_db: float   # 95th-percentile peak minus 5th-percentile floor
    intro_floor_db: float     # mean RMS of first 8 bars (loudness reference)
    band_edges_hz: list[float]

    def to_npz(self, path: str | Path) -> None:
        """Save frame-level arrays and bar-level lists to a compressed NPZ."""
        np.savez_compressed(
            str(path),
            frame_hop_s=self.frame_hop_s,
            low_frame_db=self.low_frame_db,
            mid_frame_db=self.mid_frame_db,
            high_frame_db=self.high_frame_db,
            rms_frame_db=self.rms_frame_db,
            bar_times_s=np.array(self.bar_times_s),
            low_bar_db=np.array(self.low_bar_db),
            mid_bar_db=np.array(self.mid_bar_db),
            high_bar_db=np.array(self.high_bar_db),
            rms_bar_db=np.array(self.rms_bar_db),
            peak_bar_db=np.array(self.peak_bar_db),
            dynamic_range_db=self.dynamic_range_db,
            intro_floor_db=self.intro_floor_db,
            band_edges_hz=np.array(self.band_edges_hz),
        )

    def to_dict(self) -> dict:
        """Serialisable summary (bar-level only; frame arrays excluded)."""
        return {
            "frame_hop_s": self.frame_hop_s,
            "bar_times_s": self.bar_times_s,
            "low_bar_db": self.low_bar_db,
            "mid_bar_db": self.mid_bar_db,
            "high_bar_db": self.high_bar_db,
            "rms_bar_db": self.rms_bar_db,
            "peak_bar_db": self.peak_bar_db,
            "dynamic_range_db": self.dynamic_range_db,
            "intro_floor_db": self.intro_floor_db,
            "band_edges_hz": self.band_edges_hz,
        }

    @classmethod
    def load_npz(cls, path: str | Path) -> "EnvelopeResult":
        d = np.load(str(path))
        return cls(
            frame_hop_s=float(d["frame_hop_s"]),
            low_frame_db=d["low_frame_db"],
            mid_frame_db=d["mid_frame_db"],
            high_frame_db=d["high_frame_db"],
            rms_frame_db=d["rms_frame_db"],
            bar_times_s=d["bar_times_s"].tolist(),
            low_bar_db=d["low_bar_db"].tolist(),
            mid_bar_db=d["mid_bar_db"].tolist(),
            high_bar_db=d["high_bar_db"].tolist(),
            rms_bar_db=d["rms_bar_db"].tolist(),
            peak_bar_db=d["peak_bar_db"].tolist(),
            dynamic_range_db=float(d["dynamic_range_db"]),
            intro_floor_db=float(d["intro_floor_db"]),
            band_edges_hz=d["band_edges_hz"].tolist(),
        )


# ---------------------------------------------------------------------------

def estimate_envelope(
    y: np.ndarray,
    sr: int,
    downbeats_s: list[float],
    band_edges_hz: tuple[float, float] = (200.0, 2000.0),
    frame_hop_s: float = 0.05,
) -> EnvelopeResult:
    """Compute per-band amplitude envelopes at frame and bar resolution.

    Args:
        y: Mono audio at analysis sample rate.
        sr: Sample rate of y.
        downbeats_s: Downbeat times in seconds (from analyze.py).
        band_edges_hz: (low_cutoff_hz, high_cutoff_hz) defining three bands.
        frame_hop_s: Hop size in seconds for frame-level output.

    Returns:
        EnvelopeResult with frame arrays and bar-aggregated lists.
    """
    hop_length = max(1, int(sr * frame_hop_s))
    n_fft = max(2048, 2 ** int(np.ceil(np.log2(hop_length * 4))))

    S = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop_length))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)

    eps = 1e-9
    lo_hz, hi_hz = band_edges_hz

    low_mask = freqs < lo_hz
    mid_mask = (freqs >= lo_hz) & (freqs < hi_hz)
    high_mask = freqs >= hi_hz

    def _band_db(mask: np.ndarray) -> np.ndarray:
        power = (S[mask] ** 2).sum(axis=0)
        return (20.0 * np.log10(np.sqrt(power) + eps)).astype(np.float32)

    low_frame = _band_db(low_mask)
    mid_frame = _band_db(mid_mask)
    high_frame = _band_db(high_mask)
    rms_frame = (20.0 * np.log10(np.sqrt((S ** 2).sum(axis=0)) + eps)).astype(np.float32)

    # Map frame indices to time.
    n_frames = S.shape[1]
    frame_times = librosa.frames_to_time(np.arange(n_frames), sr=sr, hop_length=hop_length)

    # Bar-level aggregation: mean and peak over each bar interval.
    bar_times_s: list[float] = []
    low_bar: list[float] = []
    mid_bar: list[float] = []
    high_bar: list[float] = []
    rms_bar: list[float] = []
    peak_bar: list[float] = []

    downbeats = np.array(downbeats_s, dtype=float)
    n_bars = len(downbeats)

    for i in range(n_bars):
        t_start = float(downbeats[i])
        t_end = float(downbeats[i + 1]) if i + 1 < n_bars else float(len(y) / sr)
        mask_bar = (frame_times >= t_start) & (frame_times < t_end)

        bar_times_s.append(t_start)
        if np.any(mask_bar):
            low_bar.append(float(low_frame[mask_bar].mean()))
            mid_bar.append(float(mid_frame[mask_bar].mean()))
            high_bar.append(float(high_frame[mask_bar].mean()))
            rms_bar.append(float(rms_frame[mask_bar].mean()))
            peak_bar.append(float(rms_frame[mask_bar].max()))
        else:
            # No frames in this bar (very short or edge case).
            low_bar.append(-60.0)
            mid_bar.append(-60.0)
            high_bar.append(-60.0)
            rms_bar.append(-60.0)
            peak_bar.append(-60.0)

    rms_arr = np.array(rms_bar)
    dynamic_range = float(np.percentile(rms_arr, 95) - np.percentile(rms_arr, 5))
    intro_n = min(8, len(rms_bar))
    intro_floor = float(np.mean(rms_bar[:intro_n])) if intro_n > 0 else -60.0

    return EnvelopeResult(
        frame_hop_s=float(hop_length / sr),
        low_frame_db=low_frame,
        mid_frame_db=mid_frame,
        high_frame_db=high_frame,
        rms_frame_db=rms_frame,
        bar_times_s=bar_times_s,
        low_bar_db=low_bar,
        mid_bar_db=mid_bar,
        high_bar_db=high_bar,
        rms_bar_db=rms_bar,
        peak_bar_db=peak_bar,
        dynamic_range_db=dynamic_range,
        intro_floor_db=intro_floor,
        band_edges_hz=list(band_edges_hz),
    )
