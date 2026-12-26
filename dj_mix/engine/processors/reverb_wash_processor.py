"""Reverb wash transition processor.

Starting at a_wash_start_s, A's dry signal is faded out over `dry_fade_bars` bars
while a large wet-only reverb is applied to A. The reverb tail is allowed to ring
for `tail_bars` bars after the dry signal is cut. Then optional silence, then B.

All timing is bar-based, computed from the supplied BPM.
"""
from __future__ import annotations

import gc
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from pedalboard import Pedalboard, Reverb
from scipy.signal import resample_poly

from dj_mix.paths import default_candidate

from ..mix_config import MixConfig
from ..mixutil import (  # noqa: E402
    bar_seconds,
    check_and_free_memory,
    db_to_lin,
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


def _output_path(config: MixConfig) -> Path:
    configured = config.recipe.get("output_path")
    if configured:
        return Path(configured)
    return default_candidate(f"{config.metadata.id}_{config.metadata.version}_reverb_wash.flac")


def process_reverb_wash(config: MixConfig) -> MixResult:
    """Apply reverb wash to A's end, let tail ring out, then B enters.

    Recipe params
    -------------
    a_wash_start_s : float
    bpm : float
    tail_bars : int, default 6
    reverb_size : float, default 0.85
    wet_db : float, default -2.0
    dry_fade_bars : int, default 2
    pre_delay_ms : int, default 30
    silence_bars : int, default 0
    b_start_src_s : float, default 0.0
    headroom_db : float, default -1.0
    """
    recipe = config.recipe
    sr = int(recipe.get("sr", 44100))
    bits = int(recipe.get("output_bits", 24))
    headroom_db = float(recipe.get("headroom_db", -1.0))
    bpm = float(recipe["bpm"])
    bar_s = bar_seconds(bpm)

    wash_start_n = int(round(float(recipe["a_wash_start_s"]) * sr))
    dry_fade_bars = int(recipe.get("dry_fade_bars", 2))
    tail_bars = int(recipe.get("tail_bars", 6))
    silence_bars = int(recipe.get("silence_bars", 0))
    reverb_size = float(recipe.get("reverb_size", 0.85))
    wet_db = float(recipe.get("wet_db", -2.0))
    pre_delay_ms = int(recipe.get("pre_delay_ms", 30))

    dry_fade_n = int(round(dry_fade_bars * bar_s * sr))
    tail_n = int(round(tail_bars * bar_s * sr))
    silence_n = int(round(silence_bars * bar_s * sr))

    check_and_free_memory(threshold_gb=4.0, label="reverb_wash pre")
    a = _load(config.tracks["a"].path, sr)
    b = _load(config.tracks["b"].path, sr)

    b_start_n = int(round(float(recipe.get("b_start_src_s", 0.0)) * sr))
    b_start_n = max(0, min(b_start_n, b.shape[0]))

    # A prefix before the wash
    a_prefix = a[:wash_start_n].copy()

    # A wash region: from wash_start to end of dry fade
    # We take enough of A to feed the reverb; pad with zeros so the tail can ring.
    a_wash_src = a[wash_start_n:]  # everything from wash start onwards
    wash_src_n = a_wash_src.shape[0]

    # We'll process A through reverb for the entire remaining chunk + tail_n of padding.
    pre_delay_n = int(round(pre_delay_ms * sr / 1000))
    a_padded = np.vstack([
        np.zeros((pre_delay_n, 2), dtype=np.float32),
        a_wash_src,
        np.zeros((tail_n, 2), dtype=np.float32),
    ])

    # Build reverb (wet only)
    rev_board = Pedalboard([
        Reverb(
            room_size=reverb_size,
            damping=0.3,
            width=1.0,
            wet_level=1.0,
            dry_level=0.0,
            freeze_mode=0.0,
        )
    ])
    a_rev_full = rev_board(a_padded.T.copy(), sample_rate=sr).T.astype(np.float32)
    # Shift back by pre_delay to align with source
    a_rev_aligned = a_rev_full[pre_delay_n:]  # shape: (wash_src_n + tail_n, 2)

    # ── Dry A fade-out envelope (1 -> 0 over dry_fade_bars bars) ─────────
    # We need dry_fade_n samples, clamped to available source
    actual_dry_n = min(dry_fade_n, wash_src_n)
    dry_env = np.linspace(1.0, 0.0, actual_dry_n, dtype=np.float32)

    a_dry_wash = a_wash_src[:actual_dry_n] * dry_env[:, None]
    # After dry fade, A dry is silent (we just drop it)
    # a_dry_remainder is zeros

    # ── Wet signal gain ───────────────────────────────────────────────────
    wet_gain = db_to_lin(wet_db)

    # We want: wash_region = a_dry_wash + a_reverb_wet, then tail = reverb_tail only
    # Total wash + tail length = wash_src_n + tail_n samples in a_rev_aligned
    # The reverb signal covers the entire a_wash_src + tail.

    # Section 1: A dry (fading) + reverb wet — covers from wash_start to end of dry fade
    wash_region_n = wash_src_n  # reverb keeps going through all of original A
    wash_dry = np.zeros((wash_region_n, 2), dtype=np.float32)
    wash_dry[:actual_dry_n] = a_dry_wash

    wash_wet = a_rev_aligned[:wash_region_n] * wet_gain
    wash_region = wash_dry + wash_wet

    # Section 2: pure reverb tail (no more A dry)
    rev_tail = a_rev_aligned[wash_region_n: wash_region_n + tail_n] * wet_gain

    # ── Silence gap ───────────────────────────────────────────────────────
    silence = np.zeros((silence_n, 2), dtype=np.float32)

    # ── B from b_start ────────────────────────────────────────────────────
    b_suffix = b[b_start_n:]

    mix = np.vstack([a_prefix, wash_region, rev_tail, silence, b_suffix])
    mix = master_limit(mix, sr=sr, threshold_db=headroom_db)

    out = _output_path(config)
    save_flac(out, mix, sr=sr, bits=bits)
    duration_sec = mix.shape[0] / sr
    # release large audio buffers
    del a, b, a_prefix, a_wash_src, a_padded, a_rev_full, a_rev_aligned, a_dry_wash, wash_dry, wash_wet, wash_region, rev_tail, silence, b_suffix, mix
    gc.collect()

    check_and_free_memory(threshold_gb=4.0, label="reverb_wash post")

    print(f"  reverb_wash: wash at {recipe['a_wash_start_s']:.2f}s, "
          f"dry fade {dry_fade_bars} bars, tail {tail_bars} bars @ {bpm:.1f} BPM")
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
