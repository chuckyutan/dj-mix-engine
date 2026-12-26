"""Reusable DSP effect blocks — pure functions on numpy arrays.

All functions accept and return float32 stereo arrays of shape (n, 2).
They carry no state between calls; callers are responsible for mixing layers.
"""
from __future__ import annotations

import numpy as np


def _db_to_lin(db: float) -> float:
    return float(10 ** (db / 20.0))


# ---------------------------------------------------------------------------
# Noise
# ---------------------------------------------------------------------------

def pink_noise(n: int, seed: int = 42) -> np.ndarray:
    """Stereo pink noise (1/f spectrum) normalised to peak ±1, shape (n, 2)."""
    rng = np.random.default_rng(seed=seed)
    white = rng.standard_normal((n, 2)).astype(np.float32)
    freqs = np.fft.rfftfreq(n)
    freqs[0] = 1.0
    scale = (1.0 / np.sqrt(freqs)).astype(np.float32)
    pink = np.fft.irfft(
        np.fft.rfft(white, axis=0) * scale[:, None], n=n, axis=0,
    ).astype(np.float32)
    peak = float(np.abs(pink).max()) + 1e-8
    return pink / peak


# ---------------------------------------------------------------------------
# Dynamics
# ---------------------------------------------------------------------------

def saturate(audio: np.ndarray, drive_db: float) -> np.ndarray:
    """Soft-clip via tanh. drive_db=0 is a no-op."""
    if drive_db <= 0.0:
        return audio
    drive = _db_to_lin(drive_db)
    return (np.tanh(audio * drive) / np.tanh(drive)).astype(np.float32)


# ---------------------------------------------------------------------------
# Reverb
# ---------------------------------------------------------------------------

def reverb_wet(
    audio: np.ndarray,
    sr: int,
    *,
    room_size: float = 0.92,
    damping: float = 0.25,
    width: float = 1.0,
    pad_s: float = 0.5,
) -> np.ndarray:
    """Return wet-only reverb of *audio* (same length as input).

    A silence pad of *pad_s* seconds is prepended so the reverb tail can
    develop before the signal starts; the pad is stripped before returning.
    Requires pedalboard.
    """
    from pedalboard import Pedalboard, Reverb  # lazy import

    pad_n = int(sr * pad_s)
    padded = np.vstack([np.zeros((pad_n, 2), dtype=np.float32), audio])
    board = Pedalboard([
        Reverb(room_size=room_size, damping=damping, width=width,
               wet_level=1.0, dry_level=0.0),
    ])
    wet_full = board(padded.T.copy(), sample_rate=sr).T.astype(np.float32)
    n = audio.shape[0]
    return wet_full[pad_n: pad_n + n]


# ---------------------------------------------------------------------------
# Modulation
# ---------------------------------------------------------------------------

def ring_mod(
    audio: np.ndarray,
    sr: int,
    freq_hz: float,
    depth: float | np.ndarray = 0.5,
) -> np.ndarray:
    """Ring modulation. depth=0 → dry, depth=1 → full AM.

    *depth* may be a scalar or a 1-D envelope of length audio.shape[0].
    """
    n = audio.shape[0]
    t = np.arange(n, dtype=np.float32) / sr
    carrier = np.sin(2.0 * np.pi * float(freq_hz) * t).astype(np.float32)
    if np.ndim(depth) == 0:
        d = float(depth)
        return (audio * ((1.0 - d) + d * carrier)[:, None]).astype(np.float32)
    d = np.asarray(depth, dtype=np.float32)
    return (audio * ((1.0 - d) + d * carrier)[:, None]).astype(np.float32)


def chorus_blend(
    audio: np.ndarray,
    sr: int,
    mix: float | np.ndarray,
    *,
    rate_hz: float = 0.4,
    depth: float = 0.35,
    centre_delay_ms: float = 8.0,
    feedback: float = 0.1,
) -> np.ndarray:
    """Blend dry/wet chorus. mix=0 → dry, mix=1 → fully chorused.

    *mix* may be a scalar or a 1-D envelope of length audio.shape[0].
    Requires pedalboard.
    """
    from pedalboard import Chorus, Pedalboard  # lazy import

    board = Pedalboard([Chorus(
        rate_hz=rate_hz,
        depth=depth,
        centre_delay_ms=centre_delay_ms,
        feedback=feedback,
        mix=1.0,
    )])
    wet = board(audio.T.copy(), sample_rate=sr).T.astype(np.float32)
    if np.ndim(mix) == 0:
        m = float(mix)
        return (audio * (1.0 - m) + wet * m).astype(np.float32)
    m = np.asarray(mix, dtype=np.float32)
    return (audio * (1.0 - m)[:, None] + wet * m[:, None]).astype(np.float32)


def texturize(
    audio: np.ndarray,
    sr: int,
    *,
    lpf_start_hz: float = 22000.0,
    lpf_end_hz: float = 2000.0,
    reverb_wet_curve: tuple[float, float] = (0.0, 0.6),
    room_size: float = 0.85,
    damping: float = 0.4,
    width: float = 1.0,
) -> np.ndarray:
    """LPF sweep + rising reverb wash — transforms a segment into an atmospheric pad.

    Applies a time-varying LPF (lpf_start_hz → lpf_end_hz), then adds wet reverb
    whose level rises linearly from reverb_wet_curve[0] to reverb_wet_curve[1].
    The LPF-filtered dry signal is preserved; reverb is summed on top.
    """
    from pedalboard import Pedalboard, Reverb  # lazy import

    from dj_mix.rendering.dsp import piecewise_cutoff, time_varying_filter  # noqa: PLC0415

    n = audio.shape[0]
    lpf_points = [[0.0, lpf_start_hz], [1.0, lpf_end_hz]]
    a_lpf = time_varying_filter(audio, sr, "lowpass", piecewise_cutoff(lpf_points))
    board = Pedalboard([Reverb(
        room_size=room_size, damping=damping,
        wet_level=1.0, dry_level=0.0, width=width, freeze_mode=0.0,
    )])
    a_wet = board(a_lpf.T.copy(), sample_rate=sr).T.astype(np.float32)
    wet_curve = np.linspace(
        reverb_wet_curve[0], reverb_wet_curve[1], n, dtype=np.float32,
    )
    return (a_lpf + a_wet * wet_curve[:, None]).astype(np.float32)
