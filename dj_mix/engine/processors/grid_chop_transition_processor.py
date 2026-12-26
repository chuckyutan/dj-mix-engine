"""Beat-grid chopped-snippet transition (halftime grid chop and similar).

Generalizes a one-off build script:
tapered snippets of B's filtered intro are placed on a fixed BPM grid whose
density escalates across phases (e.g. every 2 bars -> every beat) while A's
filter/gain curves hand off to continuous B playback.

Chop events are generated deterministically from `chop_phases`:

  "grid_bpm": 66.0,
  "chop_src_offsets_s": [0.0, 1.486, ...],   # snippet start points in B source
  "chop_phases": [
    {"start_s": 1.8, "end_s": 20.0, "every_beats": 8, "snippet_beats": 1,
     "gain_start": 0.20, "gain_step": 0.018},
    ...
  ]

Per-phase gain for the i-th event: gain_start + gain_step * min(i, gain_step_cap)
clamped to [gain_min, gain_max]. src offset index: (i + src_index_offset) % len.
Explicit `chop_events` ([[place_s, src_s, dur_s, gain], ...]) may be given
instead of (or in addition to) `chop_phases`.
"""
from __future__ import annotations

import gc
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from dj_mix.paths import default_candidate

from ..mix_config import MixConfig
from ..mixutil import (  # noqa: E402
    db_to_lin,
    load_audio,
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


def _filter(audio: np.ndarray, sr: int, kind: str, curve) -> np.ndarray:
    if not curve:
        return audio
    return time_varying_filter(
        audio,
        sr,
        kind,
        cutoff_fn=piecewise_cutoff([tuple(p) for p in curve]),
    )


def generate_chop_events(
    grid_bpm: float,
    phases: list[dict],
    src_offsets_s: list[float],
) -> list[tuple[float, float, float, float]]:
    """Expand phase specs into (place_s, src_s, dur_s, gain) events."""
    beat_s = 60.0 / grid_bpm
    events: list[tuple[float, float, float, float]] = []
    for phase in phases:
        step_s = beat_s * float(phase["every_beats"])
        dur_s = beat_s * float(phase["snippet_beats"])
        gain_start = float(phase.get("gain_start", 0.5))
        gain_step = float(phase.get("gain_step", 0.0))
        step_cap = phase.get("gain_step_cap")
        gain_min = phase.get("gain_min")
        gain_max = phase.get("gain_max")
        src_index_offset = int(phase.get("src_index_offset", 0))
        t = float(phase["start_s"])
        end_s = float(phase["end_s"])
        i = 0
        while t < end_s:
            steps = i if step_cap is None else min(i, int(step_cap))
            gain = gain_start + gain_step * steps
            if gain_min is not None:
                gain = max(gain, float(gain_min))
            if gain_max is not None:
                gain = min(gain, float(gain_max))
            src_s = src_offsets_s[(i + src_index_offset) % len(src_offsets_s)]
            events.append((round(t, 4), float(src_s), dur_s, gain))
            t += step_s
            i += 1
    return events


def _render_chop_layer(
    source: np.ndarray,
    length: int,
    sr: int,
    events: list[tuple[float, float, float, float]],
    taper_s: float,
) -> np.ndarray:
    out = np.zeros((length, 2), dtype=np.float32)
    taper_n = int(round(taper_s * sr))
    for place_s, src_s, dur_s, gain in events:
        place_n = int(round(place_s * sr))
        src_n = int(round(src_s * sr))
        dur_n = int(round(dur_s * sr))
        if place_n >= length or src_n >= source.shape[0]:
            continue
        dur_n = min(dur_n, length - place_n, source.shape[0] - src_n)
        if dur_n <= taper_n * 2:
            continue
        seg = source[src_n:src_n + dur_n].copy()
        curve = np.ones(dur_n, dtype=np.float32)
        curve[:taper_n] = np.linspace(0, 1, taper_n, dtype=np.float32)
        curve[-taper_n:] = np.linspace(1, 0, taper_n, dtype=np.float32)
        out[place_n:place_n + dur_n] += seg * curve[:, None] * gain
    return out


def _output_path(config: MixConfig) -> Path:
    configured = config.recipe.get("output_path")
    if configured:
        return Path(configured)
    return default_candidate(f"{config.metadata.id}_{config.metadata.version}_grid_chop.flac")


def process_grid_chop_transition(config: MixConfig) -> MixResult:
    recipe = config.recipe
    sr = int(recipe.get("sr", 44100))
    bits = int(recipe.get("output_bits", 24))

    a = load_audio(Path(config.tracks["a"].path), sr) * db_to_lin(
        float(recipe.get("a_gain_db", 0.0)),
    )
    b = load_audio(Path(config.tracks["b"].path), sr) * db_to_lin(
        float(recipe.get("b_gain_db", 0.0)),
    )

    start_n = int(round(float(recipe["a_transition_start_s"]) * sr))
    b_start_n = int(round(float(recipe.get("b_start_src_s", 0.0)) * sr))
    xfade_n = min(a.shape[0] - start_n, b.shape[0] - b_start_n)
    if recipe.get("xfade_s") is not None:
        xfade_n = min(xfade_n, int(round(float(recipe["xfade_s"]) * sr)))
    if xfade_n <= 0:
        raise ValueError("Configured transition has no overlapping source audio")

    a_overlap = a[start_n:start_n + xfade_n]
    b_overlap = b[b_start_n:b_start_n + xfade_n]
    a_proc = _filter(
        _filter(a_overlap, sr, "lowpass", recipe.get("a_lpf_curve_hz")),
        sr,
        "highpass",
        recipe.get("a_hpf_curve_hz"),
    )
    b_proc = _filter(b_overlap, sr, "highpass", recipe.get("b_hpf_curve_hz"))
    del a_overlap, b_overlap
    gc.collect()

    events = [tuple(e) for e in recipe.get("chop_events", [])]
    if recipe.get("chop_phases"):
        events += generate_chop_events(
            grid_bpm=float(recipe["grid_bpm"]),
            phases=recipe["chop_phases"],
            src_offsets_s=[float(s) for s in recipe["chop_src_offsets_s"]],
        )
    chop_layer = _render_chop_layer(
        b_proc,
        xfade_n,
        sr,
        events,
        taper_s=float(recipe.get("chop_taper_s", 0.012)),
    )

    a_gain = piecewise_gain(
        xfade_n,
        [tuple(p) for p in recipe.get("a_gain_curve", [[0, 1], [1, 0]])],
    )
    b_gain = piecewise_gain(
        xfade_n,
        [tuple(p) for p in recipe.get("b_gain_curve", [[0, 0], [1, 1]])],
    )
    chop_gain = piecewise_gain(
        xfade_n,
        [tuple(p) for p in recipe.get("chop_gain_curve", [[0, 1], [1, 1]])],
    )
    transition = (
        a_proc * a_gain[:, None]
        + b_proc * b_gain[:, None]
        + chop_layer * chop_gain[:, None]
    )
    del a_proc, b_proc, chop_layer
    gc.collect()

    mix = np.vstack([a[:start_n], transition, b[b_start_n + xfade_n:]])
    del a, b, transition
    gc.collect()

    if recipe.get("limiter_db") is not None:
        # Legacy reproduction path (one frozen recipe's audio was approved
        # with master_limit). New recipes should omit limiter_db and use
        # output_peak_ceiling_db — no limiter per AGENTS.md.
        mix = master_limit(
            mix,
            sr=sr,
            threshold_db=float(recipe["limiter_db"]),
            release_ms=float(recipe.get("limiter_release_ms", 130.0)),
        )
        mix *= db_to_lin(float(recipe.get("post_gain_db", 0.0)))
    elif recipe.get("output_peak_ceiling_db") is not None:
        peak = float(np.max(np.abs(mix)))
        if peak > 0:
            mix *= min(
                1.0,
                db_to_lin(float(recipe["output_peak_ceiling_db"])) / peak,
            )

    output = _output_path(config)
    output.parent.mkdir(parents=True, exist_ok=True)
    save_flac(output, mix, sr=sr, bits=bits)

    check_path = recipe.get("check_excerpt")
    if check_path:
        check_path = Path(check_path)
        check_path.parent.mkdir(parents=True, exist_ok=True)
        s = max(0, start_n - 18 * sr)
        e = min(mix.shape[0], start_n + xfade_n + 24 * sr)
        save_flac(check_path, mix[s:e], sr=sr, bits=bits)

    duration_sec = mix.shape[0] / sr
    del mix
    gc.collect()
    return MixResult(output, duration_sec, recipe)
