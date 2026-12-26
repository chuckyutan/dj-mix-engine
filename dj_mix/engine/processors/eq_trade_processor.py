"""EQ-trade transition processor.

Splits audio into 3 frequency bands (low / mid / high) and independently fades
each band from A to B over the overlap region. Each band can have its own fade
curve shape and handoff timing, allowing creative EQ sweeps like:
  - bass swaps early, highs swap last (classic DJ EQ trade)
  - or any other per-band timing combination.
"""
from __future__ import annotations

import gc
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, resample_poly, sosfilt

from dj_mix.paths import default_candidate

from ..mix_config import MixConfig
from ..mixutil import (  # noqa: E402
    check_and_free_memory,
    log_mix_output,
    master_limit,
    save_flac,
)


@dataclass
class MixResult:
    output_path: Path
    duration_sec: float
    params: dict


def _load(path: str | Path, target_sr: int) -> np.ndarray:
    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    if audio.shape[1] == 1:
        audio = np.repeat(audio, 2, axis=1)
    elif audio.shape[1] > 2:
        audio = audio[:, :2]
    if sr != target_sr:
        g = math.gcd(sr, target_sr)
        audio = resample_poly(audio, target_sr // g, sr // g, axis=0).astype(np.float32)
    return audio


def _butter_filter(audio: np.ndarray, sr: int, btype: str,
                   low_hz: float = None, high_hz: float = None,
                   order: int = 4) -> np.ndarray:
    """Apply a static Butterworth filter."""
    nyq = sr / 2.0
    if btype == "lowpass":
        sos = butter(order, low_hz / nyq, btype="low", output="sos")
    elif btype == "highpass":
        sos = butter(order, high_hz / nyq, btype="high", output="sos")
    elif btype == "bandpass":
        low = np.clip(low_hz / nyq, 1e-4, 0.999)
        high = np.clip(high_hz / nyq, 1e-4, 0.999)
        if low >= high:
            high = min(low + 0.01, 0.999)
        sos = butter(order, [low, high], btype="band", output="sos")
    else:
        raise ValueError(f"Unknown btype: {btype}")
    out = np.empty_like(audio)
    for c in range(audio.shape[1]):
        out[:, c] = sosfilt(sos, audio[:, c]).astype(np.float32)
    return out


def _build_fade_curve(n: int, curve_type: str, handoff_at: float) -> tuple[np.ndarray, np.ndarray]:
    """Build (a_fade_out, b_fade_in) arrays of length n.

    handoff_at is the normalized [0,1] position where A=B=0.5 (the equal-gain crosspoint).
    curve_type controls the shape of A's fade-out (B mirrors it as fade-in).

    Shapes:
      ease_out  : A starts fading quickly, slows near the end (cosine A fade-out)
      linear    : straight line
      ease_in   : A fades slowly at first, accelerates near the end (1-cosine A fade-out)
    """
    # Build A's fade-out curve mapped onto [0,1] range, then shift/stretch
    # so that at frac=handoff_at the gain is 0.5.
    # Strategy: generate a base 0->1 curve in [0,1], then:
    #   a_gain = 1 - curve shifted to reach 0.5 at handoff_at
    # We use a cosine s-curve remapped so the 0.5 point is at handoff_at.
    t = np.linspace(0.0, 1.0, n, dtype=np.float64)

    # Remap t: before handoff_at, compress [0, handoff_at]->[0, 0.5];
    # after, compress [handoff_at, 1]->[0.5, 1].
    frac = np.where(
        t <= handoff_at,
        0.5 * t / max(handoff_at, 1e-9),
        0.5 + 0.5 * (t - handoff_at) / max(1.0 - handoff_at, 1e-9),
    )
    frac = np.clip(frac, 0.0, 1.0)

    if curve_type == "ease_out":
        # cosine: fast drop early, slow near 1
        a_fade = (0.5 * (1.0 + np.cos(np.pi * frac))).astype(np.float32)
    elif curve_type == "ease_in":
        # 1-cosine: slow early, fast near 1
        a_fade = (0.5 * (1.0 + np.cos(np.pi * frac))).astype(np.float32)
        # Flip the shape so it accelerates instead of decelerates
        a_fade = 1.0 - (0.5 * (1.0 - np.cos(np.pi * frac))).astype(np.float32)
    else:  # linear
        a_fade = (1.0 - frac).astype(np.float32)

    b_fade = (1.0 - a_fade).astype(np.float32)
    return a_fade, b_fade


def _output_path(config: MixConfig) -> Path:
    configured = config.recipe.get("output_path")
    if configured:
        return Path(configured)
    return default_candidate(f"{config.metadata.id}_{config.metadata.version}_eq_trade.flac")


def process_eq_trade(config: MixConfig) -> MixResult:
    """Per-band EQ crossfade between A and B.

    Recipe params
    -------------
    a_transition_start_s : float
    xfade_s : float
    b_start_src_s : float, default 0.0
    low_hz : float, default 150.0
    high_hz : float, default 3000.0
    low_curve / mid_curve / high_curve : "ease_out" | "linear" | "ease_in"
    low_handoff_at / mid_handoff_at / high_handoff_at : float 0..1
    headroom_db : float, default -1.0
    """
    recipe = config.recipe
    sr = int(recipe.get("sr", 44100))
    bits = int(recipe.get("output_bits", 24))
    headroom_db = float(recipe.get("headroom_db", -1.0))

    low_hz = float(recipe.get("low_hz", 150.0))
    high_hz = float(recipe.get("high_hz", 3000.0))

    low_curve = recipe.get("low_curve", "ease_out")
    mid_curve = recipe.get("mid_curve", "linear")
    high_curve = recipe.get("high_curve", "ease_in")

    low_ho = float(recipe.get("low_handoff_at", 0.5))
    mid_ho = float(recipe.get("mid_handoff_at", 0.5))
    high_ho = float(recipe.get("high_handoff_at", 0.5))

    check_and_free_memory(threshold_gb=4.0, label="eq_trade pre")
    a = _load(config.tracks["a"].path, sr)
    b = _load(config.tracks["b"].path, sr)

    start_n = int(round(float(recipe["a_transition_start_s"]) * sr))
    xfade_n = int(round(float(recipe["xfade_s"]) * sr))
    b_start_n = int(round(float(recipe.get("b_start_src_s", 0.0)) * sr))

    # Clamp to available audio
    xfade_n = min(xfade_n, a.shape[0] - start_n, b.shape[0] - b_start_n)
    if xfade_n <= 0:
        raise ValueError("No overlapping audio for the configured transition")

    a_overlap = a[start_n: start_n + xfade_n]
    b_overlap = b[b_start_n: b_start_n + xfade_n]

    # ── Split into 3 bands ────────────────────────────────────────────────
    a_low  = _butter_filter(a_overlap, sr, "lowpass",  low_hz=low_hz)
    a_mid  = _butter_filter(a_overlap, sr, "bandpass", low_hz=low_hz, high_hz=high_hz)
    a_high = _butter_filter(a_overlap, sr, "highpass", high_hz=high_hz)

    b_low  = _butter_filter(b_overlap, sr, "lowpass",  low_hz=low_hz)
    b_mid  = _butter_filter(b_overlap, sr, "bandpass", low_hz=low_hz, high_hz=high_hz)
    b_high = _butter_filter(b_overlap, sr, "highpass", high_hz=high_hz)

    # ── Per-band crossfade curves ─────────────────────────────────────────
    a_low_fade,  b_low_fade  = _build_fade_curve(xfade_n, low_curve,  low_ho)
    a_mid_fade,  b_mid_fade  = _build_fade_curve(xfade_n, mid_curve,  mid_ho)
    a_high_fade, b_high_fade = _build_fade_curve(xfade_n, high_curve, high_ho)

    # ── Apply fades and sum bands ─────────────────────────────────────────
    xfade_region = (
        a_low  * a_low_fade[:, None]  + b_low  * b_low_fade[:, None]
        + a_mid  * a_mid_fade[:, None]  + b_mid  * b_mid_fade[:, None]
        + a_high * a_high_fade[:, None] + b_high * b_high_fade[:, None]
    ).astype(np.float32)

    # ── Assemble ──────────────────────────────────────────────────────────
    a_prefix = a[:start_n]
    b_suffix = b[b_start_n + xfade_n:]
    mix = np.vstack([a_prefix, xfade_region, b_suffix])
    mix = master_limit(mix, sr=sr, threshold_db=headroom_db)

    out = _output_path(config)
    save_flac(out, mix, sr=sr, bits=bits)
    duration_sec = mix.shape[0] / sr
    # release large audio buffers
    del a, b, a_overlap, b_overlap, a_low, a_mid, a_high, b_low, b_mid, b_high, xfade_region, a_prefix, b_suffix, mix
    gc.collect()

    check_and_free_memory(threshold_gb=4.0, label="eq_trade post")

    print(f"  eq_trade: overlap {recipe['a_transition_start_s']:.2f}s + {recipe['xfade_s']:.1f}s")
    print(f"  Saved: {out}")

    log_mix_output(
        task_id=config.metadata.id,
        output_path=out,
        params=recipe,
        context={
            "sources": [
                {"path": config.tracks["a"].path, "role": "a"},
                {"path": config.tracks["b"].path, "role": "b"},
            ],
            "template": config.metadata.template,
            "version": config.metadata.version,
        },
    )

    return MixResult(out, duration_sec, recipe)
