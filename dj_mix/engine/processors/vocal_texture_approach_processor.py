"""Vocal-to-texture approach processor.

A (typically a pure vocal/acoustic track) gradually transforms into a
drone/noise texture that approximates B's character, before B enters.

Processing chain:
  - A dry layer      : fades out per dry_a_gain_curve; optional tanh
                       saturation via dry_a_drive_db
  - A noise layer    : shaped noise (pink/white) mixed in per noise_gain_curve
  - A reverb layer   : A run through long reverb (wet-only), optionally
                       LPF'd and soft-clipped for noise/grit, rises per
                       reverb_gain_curve
  - B entry layer    : HPF'd intro that opens to full, per b_hpf_curve_hz
                       and b_gain_curve

All gain/filter curves are [[frac, value], ...] breakpoints where frac is
position within the xfade window [0, 1].
"""
from __future__ import annotations

import gc
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from pedalboard import Chorus, Pedalboard, Reverb
from scipy.signal import resample_poly

from dj_mix.paths import default_candidate

from ..mix_config import MixConfig
from ..mixutil import (  # noqa: E402
    check_and_free_memory,
    db_to_lin,
    master_limit,
    piecewise_cutoff,
    piecewise_gain,
    save_flac,
    time_varying_filter,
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


def _apply_filter(audio: np.ndarray, sr: int, kind: str, curve: list) -> np.ndarray:
    if not curve:
        return audio
    return time_varying_filter(
        audio, sr, kind,
        cutoff_fn=piecewise_cutoff([tuple(p) for p in curve]),
    )


def _gain_env(n: int, curve: list) -> np.ndarray:
    return piecewise_gain(n, [tuple(p) for p in curve])


def _pink_noise(n_samples: int) -> np.ndarray:
    """Stereo pink noise (1/f spectrum) normalised to peak ±1."""
    rng = np.random.default_rng(seed=42)
    white = rng.standard_normal((n_samples, 2)).astype(np.float32)
    freqs = np.fft.rfftfreq(n_samples)
    freqs[0] = 1.0
    scale = (1.0 / np.sqrt(freqs)).astype(np.float32)
    pink = np.fft.irfft(
        np.fft.rfft(white, axis=0) * scale[:, None], n=n_samples, axis=0
    ).astype(np.float32)
    peak = np.max(np.abs(pink)) + 1e-8
    return pink / peak


def _saturate(audio: np.ndarray, drive_db: float) -> np.ndarray:
    drive = db_to_lin(drive_db)
    return (np.tanh(audio * drive) / np.tanh(drive)).astype(np.float32)


def _output_path(config: MixConfig) -> Path:
    configured = config.recipe.get("output_path")
    if configured:
        return Path(configured)
    return default_candidate(f"{config.metadata.id}_{config.metadata.version}_vocal_texture.flac")


def process_vocal_texture_approach(config: MixConfig) -> MixResult:
    """Gradually transform A (vocal) into a drone texture approaching B.

    Recipe params
    -------------
    a_transition_start_s : float
        Position in A where the overlap begins.
    b_start_src_s : float, default 0
        Position in B to start from.
    xfade_s : float, optional
        Overlap duration (clamped to available audio if omitted).

    dry_a_gain_curve : [[frac, gain], ...]
        Envelope for the unprocessed A signal. Default fades linearly 1→0.
    reverb_room_size : float, default 0.92
    reverb_damping : float, default 0.25
    reverb_width : float, default 1.0
    reverb_gain_curve : [[frac, gain], ...]
        Envelope for the wet-reverb A layer. Default rises then fades.
    reverb_lpf_hz : float or null
        If set, low-pass the reverb layer at this fixed frequency.
    reverb_hpf_hz : float or null
        If set, high-pass the reverb layer.
    dry_a_drive_db : float, default 0
        Soft-saturation drive on the dry A layer (tanh). Adds grit that
        tracks the vocal signal. 0 = no saturation.
    dry_a_drive_curve : [[frac, blend], ...], optional
        If set, blends between clean (0) and fully saturated (1) over time.
        Use this to ramp in saturation gradually instead of applying it
        instantly from frac 0. Overrides the flat dry_a_drive_db behaviour.
    noise_gain_curve : [[frac, gain], ...]
        Gain envelope for a pink-noise layer mixed into the transition.
        Empty list = no noise. Normalised peak noise at gain 1.0.
    noise_color : "pink" | "white", default "pink"

    reverb_drive_db : float, default 0
        Soft-saturation drive applied to the reverb layer (tanh clip).
        Adds grit/noise character. 0 = no saturation.

    b_hpf_curve_hz : [[frac, hz], ...]
        Time-varying HPF for B entry.
    b_gain_curve : [[frac, gain], ...]

    a_gain_db : float, default 0
    b_gain_db : float, default 0
    limiter_db : float, default -1.0
    """
    recipe = config.recipe
    sr = int(recipe.get("sr", 44100))
    bits = int(recipe.get("output_bits", 24))

    check_and_free_memory(threshold_gb=4.0, label="vocal_texture_approach pre")

    a = _load(config.tracks["a"].path, sr) * db_to_lin(float(recipe.get("a_gain_db", 0.0)))
    b = _load(config.tracks["b"].path, sr) * db_to_lin(float(recipe.get("b_gain_db", 0.0)))

    start_n = int(round(float(recipe["a_transition_start_s"]) * sr))
    b_start_n = int(round(float(recipe.get("b_start_src_s", 0.0)) * sr))

    xfade_n = min(a.shape[0] - start_n, b.shape[0] - b_start_n)
    if recipe.get("xfade_s") is not None:
        xfade_n = min(xfade_n, int(round(float(recipe["xfade_s"]) * sr)))
    if xfade_n <= 0:
        raise ValueError("No overlapping audio for the configured transition")

    a_overlap = a[start_n: start_n + xfade_n]
    b_overlap = b[b_start_n: b_start_n + xfade_n]

    # ── A dry layer ───────────────────────────────────────────────────────
    dry_curve = recipe.get("dry_a_gain_curve", [[0, 1], [1, 0]])
    a_dry = a_overlap * _gain_env(xfade_n, dry_curve)[:, None]
    # Ring modulation: multiply by sine carrier → metallic/drone character
    ring_hz = recipe.get("ring_mod_hz")
    if ring_hz:
        t = np.arange(xfade_n, dtype=np.float32) / sr
        carrier = np.sin(2.0 * np.pi * float(ring_hz) * t).astype(np.float32)
        depth_curve = recipe.get("ring_mod_depth_curve")
        if depth_curve:
            depth_env = _gain_env(xfade_n, depth_curve)
        else:
            depth_env = np.full(xfade_n, float(recipe.get("ring_mod_depth", 0.5)), dtype=np.float32)
        a_dry = a_dry * ((1.0 - depth_env) + depth_env * carrier)[:, None]

    # Chorus: smears and widens the voice into a drone haze
    chorus_mix_curve = recipe.get("chorus_mix_curve")
    chorus_mix_flat = float(recipe.get("chorus_mix", 0.0))
    if chorus_mix_curve or chorus_mix_flat > 0.0:
        chorus_board = Pedalboard([Chorus(
            rate_hz=float(recipe.get("chorus_rate_hz", 0.4)),
            depth=float(recipe.get("chorus_depth", 0.35)),
            centre_delay_ms=float(recipe.get("chorus_centre_delay_ms", 8.0)),
            feedback=float(recipe.get("chorus_feedback", 0.1)),
            mix=1.0,  # fully wet — blend at Python level for time-varying control
        )])
        a_chorused = chorus_board(a_dry.T.copy(), sample_rate=sr).T.astype(np.float32)
        if chorus_mix_curve:
            mix_env = _gain_env(xfade_n, chorus_mix_curve)
        else:
            mix_env = np.full(xfade_n, chorus_mix_flat, dtype=np.float32)
        a_dry = (a_dry * (1.0 - mix_env)[:, None] + a_chorused * mix_env[:, None])

    dry_drive_db = float(recipe.get("dry_a_drive_db", 0.0))
    if dry_drive_db > 0.0:
        a_dry_sat = _saturate(a_dry, dry_drive_db)
        drive_curve = recipe.get("dry_a_drive_curve")
        if drive_curve:
            blend = _gain_env(xfade_n, drive_curve)[:, None]
            a_dry = a_dry * (1.0 - blend) + a_dry_sat * blend
        else:
            a_dry = a_dry_sat

    # ── Noise layer ───────────────────────────────────────────────────────
    noise_curve = recipe.get("noise_gain_curve", [])
    if noise_curve:
        noise_color = recipe.get("noise_color", "pink")
        raw_noise = _pink_noise(xfade_n) if noise_color != "white" else (
            np.random.default_rng(42).standard_normal((xfade_n, 2)).astype(np.float32)
        )
        # Optionally modulate noise amplitude by vocal RMS envelope so the
        # noise feels like it's bleeding out of the voice rather than layered on top.
        if recipe.get("noise_follow_vocal", False):
            smooth_n = int(sr * 0.025)  # 25ms smoothing window
            mono_rms = np.sqrt((a_overlap ** 2).mean(axis=1))
            cs = np.concatenate([[0.0], np.cumsum(mono_rms)])
            half = smooth_n // 2
            lo = np.maximum(0, np.arange(xfade_n) - half)
            hi = np.minimum(xfade_n, np.arange(xfade_n) + half + 1)
            rms_env = (cs[hi] - cs[lo]) / (hi - lo).astype(np.float32)
            rms_env = (rms_env / (rms_env.max() + 1e-8)).astype(np.float32)
            # floor prevents noise from disappearing in silent gaps between phrases
            floor = float(recipe.get("noise_follow_vocal_floor", 0.0))
            rms_env = np.maximum(rms_env, floor).astype(np.float32)
            raw_noise = raw_noise * rms_env[:, None]
        a_noise = raw_noise * _gain_env(xfade_n, noise_curve)[:, None]
    else:
        a_noise = np.zeros_like(a_overlap)

    # ── A reverb/drone layer ──────────────────────────────────────────────
    room_size = float(recipe.get("reverb_room_size", 0.92))
    damping   = float(recipe.get("reverb_damping", 0.25))
    width     = float(recipe.get("reverb_width", 1.0))

    rev_board = Pedalboard([
        Reverb(room_size=room_size, damping=damping, width=width,
               wet_level=1.0, dry_level=0.0),
    ])
    # Pad with silence so reverb tail can develop before audio starts
    pad_n = int(sr * 0.5)
    a_padded = np.vstack([np.zeros((pad_n, 2), dtype=np.float32), a_overlap])
    a_rev_full = rev_board(a_padded.T.copy(), sample_rate=sr).T.astype(np.float32)
    a_reverb = a_rev_full[pad_n: pad_n + xfade_n]

    # Optional fixed filters on reverb layer
    rev_lpf = recipe.get("reverb_lpf_hz")
    rev_hpf = recipe.get("reverb_hpf_hz")
    if rev_lpf:
        a_reverb = _apply_filter(a_reverb, sr, "lowpass",
                                  [[0, float(rev_lpf)], [1, float(rev_lpf)]])
    if rev_hpf:
        a_reverb = _apply_filter(a_reverb, sr, "highpass",
                                  [[0, float(rev_hpf)], [1, float(rev_hpf)]])

    # Optional soft-saturation for noise/grit character
    drive_db = float(recipe.get("reverb_drive_db", 0.0))
    if drive_db > 0.0:
        drive = db_to_lin(drive_db)
        a_reverb = (np.tanh(a_reverb * drive) / np.tanh(drive)).astype(np.float32)

    rev_curve = recipe.get("reverb_gain_curve", [[0, 0], [0.25, 0], [0.6, 0.7], [0.85, 0.5], [1, 0]])
    a_rev_layer = a_reverb * _gain_env(xfade_n, rev_curve)[:, None]

    # ── B entry layer ─────────────────────────────────────────────────────
    b_processed = _apply_filter(b_overlap, sr, "highpass", recipe.get("b_hpf_curve_hz", []))
    b_gain_curve = recipe.get("b_gain_curve", [[0, 0], [1, 1]])
    b_layer = b_processed * _gain_env(xfade_n, b_gain_curve)[:, None]

    # ── Assemble ──────────────────────────────────────────────────────────
    transition = a_dry + a_noise + a_rev_layer + b_layer

    mix = np.vstack([a[:start_n], transition, b[b_start_n + xfade_n:]])
    _headroom = float(recipe.get("headroom_db", recipe.get("limiter_db", -1.0)))
    mix = master_limit(mix, sr=sr, threshold_db=_headroom)
    if "headroom_db" not in recipe:
        mix *= db_to_lin(float(recipe.get("post_gain_db", recipe.get("post_limiter_gain_db", 0.0))))

    out = _output_path(config)
    save_flac(out, mix, sr=sr, bits=bits)
    duration_sec = mix.shape[0] / sr
    # release large audio buffers
    del a, b, a_overlap, b_overlap, a_dry, a_noise, a_reverb, a_rev_layer, b_processed, b_layer, transition, mix
    gc.collect()
    check_and_free_memory(threshold_gb=4.0, label="vocal_texture_approach post")
    return MixResult(out, duration_sec, recipe)
