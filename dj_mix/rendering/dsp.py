"""DSP primitives. Pure functions on numpy arrays."""

from __future__ import annotations

from enum import Enum

import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi, sosfiltfilt


class CurveShape(str, Enum):
    """Shape of a gain/filter envelope (see ``make_curve``)."""
    LINEAR = "linear"
    EASE_IN = "ease_in"          # slow start, fast end
    EASE_OUT = "ease_out"        # fast start, slow end
    EASE_IN_OUT = "ease_in_out"  # s-shape symmetric
    EXPO_IN = "expo_in"          # very late ramp (good for filter opens)
    EXPO_OUT = "expo_out"        # very early ramp (good for filter closes)
    LOG = "log"


# --- curves --------------------------------------------------------------------

def make_curve(shape: CurveShape, length: int,
               start: float = 1.0, end: float = 0.0) -> np.ndarray:
    """A 1-D gain envelope from `start` to `end` over `length` samples."""
    if length <= 0:
        return np.array([], dtype=np.float32)
    t = np.linspace(0.0, 1.0, length, dtype=np.float64)
    match shape:
        case CurveShape.LINEAR:     v = t
        case CurveShape.EASE_IN:    v = t * t
        case CurveShape.EASE_OUT:   v = 1.0 - (1.0 - t) ** 2
        case CurveShape.EASE_IN_OUT: v = 3 * t * t - 2 * t ** 3
        case CurveShape.EXPO_IN:    v = t ** 4
        case CurveShape.EXPO_OUT:   v = 1.0 - (1.0 - t) ** 4
        case CurveShape.LOG:        v = np.log1p(9.0 * t) / np.log(10.0)
        case _:                     v = t
    return (start + (end - start) * v).astype(np.float32)


def apply_gain_curve(audio: np.ndarray, curve: np.ndarray) -> np.ndarray:
    """Multiply audio by a per-sample gain envelope. Broadcasts to stereo."""
    if audio.ndim == 1:
        return (audio * curve).astype(np.float32)
    return (audio * curve[:, None]).astype(np.float32)


# --- filters -------------------------------------------------------------------

def _butter_order_from_slope(slope_db_oct: int) -> int:
    """6 dB/oct per Butterworth order. 24 dB/oct -> order 4."""
    return max(1, int(round(slope_db_oct / 6)))


def biquad_filter(audio: np.ndarray, sr: int, *,
                  btype: str, cutoff_hz: float, slope_db_oct: int = 24,
                  zerophase: bool = False) -> np.ndarray:
    """Butterworth filter via SOS. btype: 'lowpass' | 'highpass' | 'bandpass'.

    If zerophase=True, uses sosfiltfilt (no phase distortion, double-pass).
    Otherwise sosfilt (causal, half the cpu).
    """
    order = _butter_order_from_slope(slope_db_oct)
    if btype == "bandpass":
        sos = butter(order, [cutoff_hz[0], cutoff_hz[1]], btype="bandpass",
                     fs=sr, output="sos")
    else:
        sos = butter(order, cutoff_hz, btype=btype, fs=sr, output="sos")
    fn = sosfiltfilt if zerophase else sosfilt
    if audio.ndim == 1:
        return fn(sos, audio).astype(np.float32)
    # filter each channel independently
    out = np.empty_like(audio)
    for ch in range(audio.shape[1]):
        out[:, ch] = fn(sos, audio[:, ch])
    return out.astype(np.float32)


def crossover_split(audio: np.ndarray, sr: int, cutoff_hz: float,
                    slope_db_oct: int = 24, zerophase: bool = True
                    ) -> tuple[np.ndarray, np.ndarray]:
    """Split into (low, high). Uses Butterworth LP/HP at the same cutoff.

    Not Linkwitz-Riley flat-sum, but good enough for time-domain swaps where
    one side dominates at any moment.
    """
    low = biquad_filter(audio, sr, btype="lowpass",
                        cutoff_hz=cutoff_hz, slope_db_oct=slope_db_oct,
                        zerophase=zerophase)
    high = biquad_filter(audio, sr, btype="highpass",
                         cutoff_hz=cutoff_hz, slope_db_oct=slope_db_oct,
                         zerophase=zerophase)
    return low, high


def three_band_split(audio: np.ndarray, sr: int, low_hz: float, high_hz: float,
                     slope_db_oct: int = 24, zerophase: bool = True
                     ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split into (low, mid, high) via two crossover points - low_hz (low/mid
    edge) and high_hz (mid/high edge). Same time-domain-swap caveat as
    `crossover_split`: not Linkwitz-Riley flat-sum, good enough for a real
    DJ-mixer-style per-band handoff where only one side dominates a band at
    any moment (see `band_swap` in assemble_beatmatch.py)."""
    low = biquad_filter(audio, sr, btype="lowpass",
                        cutoff_hz=low_hz, slope_db_oct=slope_db_oct,
                        zerophase=zerophase)
    high = biquad_filter(audio, sr, btype="highpass",
                         cutoff_hz=high_hz, slope_db_oct=slope_db_oct,
                         zerophase=zerophase)
    mid = biquad_filter(audio, sr, btype="highpass",
                        cutoff_hz=low_hz, slope_db_oct=slope_db_oct,
                        zerophase=zerophase)
    mid = biquad_filter(mid, sr, btype="lowpass",
                        cutoff_hz=high_hz, slope_db_oct=slope_db_oct,
                        zerophase=zerophase)
    return low, mid, high


# --- time-varying filter + piecewise curves ------------------------------------

def piecewise_cutoff(breakpoints: list[list[float]]):
    """Return cutoff_fn(frac)->Hz by linear interpolation over [[frac, hz], ...] breakpoints."""
    bp = breakpoints or [[0.0, 20000.0], [1.0, 20000.0]]
    fracs = np.array([b[0] for b in bp], dtype=np.float64)
    hzs   = np.array([b[1] for b in bp], dtype=np.float64)
    def fn(f: float) -> float:
        return float(np.interp(f, fracs, hzs))
    return fn


def piecewise_gain_curve(n: int, breakpoints: list[list[float]]) -> np.ndarray:
    """Build a gain envelope (length n) by linear interpolation over [[frac, gain], ...] breakpoints."""
    bp = breakpoints or [[0.0, 1.0], [1.0, 1.0]]
    fracs = np.linspace(0.0, 1.0, n, dtype=np.float32)
    xp = np.array([b[0] for b in bp], dtype=np.float32)
    fp = np.array([b[1] for b in bp], dtype=np.float32)
    return np.interp(fracs, xp, fp).astype(np.float32)


def time_varying_filter(
    audio: np.ndarray,
    sr: int,
    btype: str,
    cutoff_fn,
    order: int = 4,
    block_s: float = 0.05,
) -> np.ndarray:
    """Butterworth filter with time-varying cutoff. State-continuous across blocks.

    cutoff_fn(frac) -> Hz where frac is position in [0, 1] across the audio.
    btype: 'lowpass' | 'highpass'
    """
    n = audio.shape[0]
    block_n = max(1, int(sr * block_s))
    num_blocks = int(np.ceil(n / block_n))
    out = np.empty_like(audio)
    c0 = float(np.clip(cutoff_fn(0.0), 20.0, sr / 2 - 100))
    sos_init = butter(order, c0 / (sr / 2), btype=btype, output="sos")
    zi_tmpl = sosfilt_zi(sos_init)
    n_ch = audio.shape[1] if audio.ndim == 2 else 1
    if audio.ndim == 1:
        zi = zi_tmpl * float(audio[0])
        for b in range(num_blocks):
            s, e = b * block_n, min((b + 1) * block_n, n)
            frac = (s + (e - s) / 2) / n
            cutoff = float(np.clip(cutoff_fn(frac), 20.0, sr / 2 - 100))
            sos = butter(order, cutoff / (sr / 2), btype=btype, output="sos")
            out[s:e], zi = sosfilt(sos, audio[s:e], zi=zi)
    else:
        zi = np.stack([zi_tmpl * float(audio[0, c]) for c in range(n_ch)], axis=-1)
        for b in range(num_blocks):
            s, e = b * block_n, min((b + 1) * block_n, n)
            frac = (s + (e - s) / 2) / n
            cutoff = float(np.clip(cutoff_fn(frac), 20.0, sr / 2 - 100))
            sos = butter(order, cutoff / (sr / 2), btype=btype, output="sos")
            for c in range(n_ch):
                out[s:e, c], zi[..., c] = sosfilt(sos, audio[s:e, c], zi=zi[..., c])
    return out.astype(np.float32)


# --- modulation ------------------------------------------------------------------

def tremolo_curve(
    n: int,
    sr: int,
    rate_start_hz: float,
    rate_end_hz: float | None = None,
    depth_start: float = 0.5,
    depth_end: float | None = None,
    waveform: str = "sine",
) -> np.ndarray:
    """Per-sample LFO gain envelope: 1.0 at zero depth, dipping to 1-depth.

    Rate and depth interpolate linearly from start to end across the segment,
    so a riser can accelerate (rate_start->rate_end) while deepening
    (depth_start->depth_end). waveform: 'sine' | 'triangle' | 'square'.
    """
    if n <= 0:
        return np.array([], dtype=np.float32)
    rate_end_hz = rate_start_hz if rate_end_hz is None else rate_end_hz
    depth_end = depth_start if depth_end is None else depth_end
    progress = np.linspace(0.0, 1.0, n, dtype=np.float64)
    rate = rate_start_hz + (rate_end_hz - rate_start_hz) * progress
    depth = depth_start + (depth_end - depth_start) * progress
    phase = 2 * np.pi * np.cumsum(rate) / sr
    if waveform == "triangle":
        osc = 2.0 * np.abs(2.0 * ((phase / (2 * np.pi)) % 1.0) - 1.0) - 1.0
    elif waveform == "square":
        osc = np.sign(np.sin(phase))
    else:
        osc = np.sin(phase)
    # osc in [-1, 1] -> gain in [1-depth, 1]
    return (1.0 - depth * (0.5 + 0.5 * osc)).astype(np.float32)


def apply_tremolo(audio: np.ndarray, sr: int, settings: dict) -> np.ndarray:
    """Apply a tremolo/LFO block (recipe dict) to audio.

    settings keys: rate_start_hz (required), rate_end_hz, depth_start,
    depth_end, waveform.
    """
    curve = tremolo_curve(
        audio.shape[0],
        sr,
        rate_start_hz=float(settings["rate_start_hz"]),
        rate_end_hz=(None if settings.get("rate_end_hz") is None
                     else float(settings["rate_end_hz"])),
        depth_start=float(settings.get("depth_start", 0.5)),
        depth_end=(None if settings.get("depth_end") is None
                   else float(settings["depth_end"])),
        waveform=str(settings.get("waveform", "sine")),
    )
    return apply_gain_curve(audio, curve)


def autopan(audio: np.ndarray, sr: int, rate_hz: float, depth: float,
            waveform: str = "sine") -> np.ndarray:
    """Equal-power stereo auto-pan via a slow LFO. Pure per-channel gain (no dynamics).

    depth in [0, 1]: 0 = centred, 1 = full L<->R sweep. Mono input is promoted to
    stereo. rate_hz is the pan LFO speed (e.g. 0.01-0.1 Hz for slow drift).
    """
    a = audio
    if a.ndim == 1:
        a = np.stack([a, a], axis=-1)
    n = a.shape[0]
    t = np.arange(n) / sr
    if waveform == "triangle":
        osc = 2.0 * np.abs(2.0 * ((rate_hz * t) % 1.0) - 1.0) - 1.0
    else:
        osc = np.sin(2 * np.pi * rate_hz * t)
    pan = float(np.clip(depth, 0.0, 1.0)) * osc          # -depth..+depth
    ang = (pan + 1.0) * (np.pi / 4.0)                     # 0..pi/2
    out = a.copy()
    out[:, 0] *= np.cos(ang).astype(np.float32)
    out[:, 1] *= np.sin(ang).astype(np.float32)
    return out.astype(np.float32)


def feedback_delay(audio: np.ndarray, sr: int, delay_s: float, feedback: float,
                   wet_db: float = -6.0, high_cut_hz: float = 6000.0,
                   low_cut_hz: float = 120.0, max_repeats: int = 24) -> np.ndarray:
    """Tape-style feedback delay mixed into `audio` (dry + wet echoes).

    Each repeat is delayed by delay_s, scaled by feedback**k, and band-limited
    (low-pass high_cut, high-pass low_cut) for a darkening tape character. The
    wet echoes are summed into a buffer the same length as `audio` (echoes past
    the end are dropped — the caller's fade-out covers the seam). Pure sum of
    filtered, delayed, scaled copies — no dynamics processing.

    Generalised from engine/processors/echo_out_transition_processor._build_delay_tail.
    """
    a = audio if audio.ndim == 2 else np.stack([audio, audio], axis=-1)
    n = a.shape[0]
    delay_n = max(1, int(delay_s * sr))
    wet = np.zeros_like(a)
    repeat = a.copy()
    gain = 1.0  # first repeat is always full-strength; feedback scales LATER taps
    offset = 0
    k = 0
    while gain > 0.01 and offset + delay_n < n and k < max_repeats:
        offset += delay_n
        repeat = biquad_filter(repeat, sr, btype="lowpass", cutoff_hz=high_cut_hz,
                               slope_db_oct=12, zerophase=False)
        repeat = biquad_filter(repeat, sr, btype="highpass", cutoff_hz=low_cut_hz,
                               slope_db_oct=12, zerophase=False)
        end = min(offset + n, n)
        m = end - offset
        if m <= 0:
            break
        wet[offset:offset + m] += (repeat[:m] * gain).astype(np.float32)
        gain *= feedback
        k += 1
    return (a + wet * db_to_lin(wet_db)).astype(np.float32)


# --- mix utilities -------------------------------------------------------------

def db_to_lin(db: float) -> float:
    return float(10 ** (db / 20.0))


def lin_to_db(lin: float) -> float:
    return float(20 * np.log10(max(lin, 1e-9)))


def overlay_at(host: np.ndarray, addend: np.ndarray, offset: int,
               gain_db: float = 0.0) -> np.ndarray:
    """Add `addend` into `host` starting at sample `offset`. In place. Returns host."""
    g = db_to_lin(gain_db)
    if offset < 0:
        addend = addend[-offset:]
        offset = 0
    end = min(offset + len(addend), len(host))
    n = end - offset
    if n <= 0:
        return host
    if addend.ndim != host.ndim:
        raise ValueError(f"shape mismatch: host={host.shape}, addend={addend.shape}")
    if host.ndim == 1:
        host[offset:end] += g * addend[:n]
    else:
        host[offset:end] += g * addend[:n]
    return host


def silence(n_samples: int, channels: int = 2) -> np.ndarray:
    if channels == 1:
        return np.zeros(n_samples, dtype=np.float32)
    return np.zeros((n_samples, channels), dtype=np.float32)
