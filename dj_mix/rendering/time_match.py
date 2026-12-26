"""Time stretching via rubberband. Pitch-preserving."""

from __future__ import annotations

import numpy as np
import pyrubberband as pyrb


def stretch_audio(audio: np.ndarray, sr: int, ratio: float,
                  *, preserve_formant: bool = False) -> np.ndarray:
    """Stretch audio by `ratio`. ratio > 1 → slower / longer.
    rubberband API: pyrb.time_stretch(audio, sr, rate). rate > 1 → faster / shorter.
    So we pass 1/ratio.
    """
    if abs(ratio - 1.0) < 1e-4:
        return audio.astype(np.float32, copy=False)
    if audio.ndim == 1:
        out = pyrb.time_stretch(audio, sr, 1.0 / ratio)
    else:
        # pyrubberband does the right thing on 2-D arrays (handles channels).
        out = pyrb.time_stretch(audio, sr, 1.0 / ratio)
    return out.astype(np.float32, copy=False)


def stretch_to_bpm(audio: np.ndarray, sr: int,
                   src_bpm: float, dst_bpm: float) -> tuple[np.ndarray, float]:
    """Stretch a track to a target BPM. Returns (audio, ratio_applied)."""
    if src_bpm <= 0 or dst_bpm <= 0:
        raise ValueError(f"invalid BPMs: src={src_bpm}, dst={dst_bpm}")
    ratio = src_bpm / dst_bpm   # ratio > 1 → original was faster, slow it down
    return stretch_audio(audio, sr, ratio), ratio
