"""Bell-loop transition.

A plays straight to a loop point, a 1-bar slice of A loops N times with an
ease-in-out fade-out, B enters partway through the loop, and a HP-filtered
"bell" excerpt of A is dropped on a B bar boundary as a transition marker.

Reproduces the `custom_bell_loop` final recipe without its build script.
"""
from __future__ import annotations

import gc
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfilt

from dj_mix.paths import default_candidate

from ..mix_config import MixConfig
from ..mixutil import (  # noqa: E402
    db_to_lin,
    load_audio,
    master_limit,
    save_flac,
)


@dataclass
class MixResult:
    output_path: Path
    duration_sec: float
    params: dict


def _hp_filter(audio: np.ndarray, sr: int, cutoff_hz: float) -> np.ndarray:
    sos = butter(8, cutoff_hz / (sr / 2), btype="high", output="sos")
    return sosfilt(sos, audio.T).T.astype(np.float32)


def _ease_in_out(n: int) -> np.ndarray:
    t = np.linspace(0.0, 1.0, n, dtype=np.float32)
    return 1.0 - (np.cos(np.pi * t) + 1.0) * 0.5  # 0 -> 1


def _output_path(config: MixConfig) -> Path:
    configured = config.recipe.get("output_path")
    if configured:
        return Path(configured)
    return default_candidate(f"{config.metadata.id}_{config.metadata.version}_bell_loop.flac")


def process_bell_loop_transition(config: MixConfig) -> MixResult:
    recipe = config.recipe
    sr = int(recipe.get("sr", 44100))
    bits = int(recipe.get("output_bits", 24))

    a_full = load_audio(Path(config.tracks["a"].path), sr)
    b_full = load_audio(Path(config.tracks["b"].path), sr)

    a_play_start_s = float(recipe["a_play_start_s"])
    loop_region_s = float(recipe["loop_region_s"])
    loop_cycle_s = float(recipe["loop_cycle_s"])
    loop_count = int(recipe["loop_count"])
    b_bpm = float(recipe["b_bpm"])
    b_bar_s = 60.0 / b_bpm * 4
    b_enter_fraction = float(recipe.get("b_enter_loop_fraction", 0.4))
    fade_start_fraction = float(recipe.get("loop_fade_start_fraction", 0.30))

    # A: straight portion up to the loop point.
    a_start_n = int(round(a_play_start_s * sr))
    loop_src_n = int(round(loop_region_s * sr))
    a_straight = a_full[a_start_n:loop_src_n]

    # A: looped bar with ease-in-out fade-out.
    loop_n = int(round(loop_cycle_s * sr))
    loop_body = np.tile(a_full[loop_src_n:loop_src_n + loop_n], (loop_count, 1))
    loop_total_n = loop_body.shape[0]
    fade = np.ones(loop_total_n, dtype=np.float32)
    fade_start = int(loop_total_n * fade_start_fraction)
    fade[fade_start:] = 1.0 - _ease_in_out(loop_total_n - fade_start)
    loop_body = loop_body * fade[:, None]

    # Bell: HP-filtered A excerpt, 10ms click-prevention tapers.
    bell_start_n = int(round(float(recipe["bell_src_start_s"]) * sr))
    bell_end_n = int(round(float(recipe["bell_src_end_s"]) * sr))
    bell = _hp_filter(
        a_full[bell_start_n:bell_end_n].copy(),
        sr,
        float(recipe["bell_hp_hz"]),
    )
    taper = int(0.010 * sr)
    bell[:taper] *= np.linspace(0, 1, taper, dtype=np.float32)[:, None]
    bell[-taper:] *= np.linspace(1, 0, taper, dtype=np.float32)[:, None]
    del a_full
    gc.collect()

    # B: N bars from source start.
    b_bars_n = int(round(float(recipe["b_play_bars"]) * b_bar_s * sr))
    b_seg = b_full[:min(b_bars_n, b_full.shape[0])]
    del b_full
    gc.collect()

    # Timeline: B enters partway through the loop; bell drops on a B bar.
    loop_total_s = loop_count * loop_cycle_s
    b_start_n_mix = a_straight.shape[0] + int(
        round(loop_total_s * b_enter_fraction * sr),
    )
    bell_start_n_mix = b_start_n_mix + int(
        round(int(recipe["bell_bar"]) * b_bar_s * sr),
    )
    total_n = b_start_n_mix + b_seg.shape[0]

    mix = np.zeros((total_n, 2), dtype=np.float32)
    mix[:a_straight.shape[0]] += a_straight
    loop_out_start = a_straight.shape[0]
    loop_end = min(loop_out_start + loop_body.shape[0], total_n)
    mix[loop_out_start:loop_end] += loop_body[:loop_end - loop_out_start]
    b_end = min(b_start_n_mix + b_seg.shape[0], total_n)
    mix[b_start_n_mix:b_end] += b_seg[:b_end - b_start_n_mix]
    bell_end = min(bell_start_n_mix + bell.shape[0], total_n)
    if bell_start_n_mix < total_n:
        mix[bell_start_n_mix:bell_end] += bell[:bell_end - bell_start_n_mix]
    del a_straight, loop_body, b_seg, bell
    gc.collect()

    if recipe.get("output_peak_ceiling_db") is not None:
        peak = float(np.max(np.abs(mix)))
        if peak > 0:
            mix *= min(
                1.0,
                db_to_lin(float(recipe["output_peak_ceiling_db"])) / peak,
            )
    else:
        # Legacy reproduction path: the approved audio was built with
        # master_limit. New recipes should set output_peak_ceiling_db instead.
        mix = master_limit(
            mix,
            sr=sr,
            threshold_db=float(recipe.get("limiter_db", -1.0)),
            release_ms=float(recipe.get("limiter_release_ms", 120.0)),
        )

    output = _output_path(config)
    output.parent.mkdir(parents=True, exist_ok=True)
    save_flac(output, mix, sr=sr, bits=bits)

    check_path = recipe.get("check_excerpt")
    if check_path:
        check_path = Path(check_path)
        check_path.parent.mkdir(parents=True, exist_ok=True)
        s = max(0, loop_out_start - 30 * sr)
        e = min(total_n, b_start_n_mix + 50 * sr)
        save_flac(check_path, mix[s:e], sr=sr, bits=bits)

    duration_sec = mix.shape[0] / sr
    del mix
    gc.collect()
    return MixResult(output, duration_sec, recipe)
