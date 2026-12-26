"""Audio I/O. Floats throughout, stereo (n_samples, 2), 44.1 kHz canonical SR."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
import soundfile as sf
import soxr

WORKING_SR = 44100  # canonical SR for rendering


def load_audio(path: str | Path, target_sr: int = WORKING_SR,
               *, mono: bool = False) -> tuple[np.ndarray, int]:
    """Load audio as float32. Resamples to target_sr if needed.

    Returns:
        (samples, sr) where samples is shape (n,) if mono else (n, 2).
    """
    p = Path(path).expanduser().resolve()
    data, src_sr = sf.read(str(p), dtype="float32", always_2d=True)  # (n, ch)
    if data.shape[1] == 1:
        data = np.repeat(data, 2, axis=1)
    elif data.shape[1] > 2:
        data = data[:, :2]
    if src_sr != target_sr:
        # soxr handles 2-D (n, ch) directly; high-quality 'HQ' is fine.
        data = soxr.resample(data, src_sr, target_sr, quality="HQ").astype(np.float32)
    if mono:
        data = data.mean(axis=1).astype(np.float32)
    return data, target_sr


def save_audio(path: str | Path, samples: np.ndarray, sr: int = WORKING_SR,
               *, subtype: Literal["PCM_16", "PCM_24", "FLOAT"] = "PCM_24",
               format: str | None = None) -> Path:
    """Write audio. Defaults: 24-bit FLAC by extension."""
    p = Path(path).expanduser().resolve()
    p.parent.mkdir(parents=True, exist_ok=True)
    if format is None:
        format = "FLAC" if p.suffix.lower() in (".flac",) else "WAV"
    if samples.ndim == 1:
        out = samples.astype(np.float32)
    else:
        out = samples.astype(np.float32)
    # Clip to [-1, 1] to avoid wrap on write
    np.clip(out, -1.0, 1.0, out=out)
    sf.write(str(p), out, sr, subtype=subtype, format=format)
    return p
