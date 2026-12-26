"""Freeform two-track transition: filter/gain curves, optional texturize, no limiter.

Reproduces the `custom_freeform` final recipes that were previously only
renderable via one-off build scripts. Unlike curve_transition, this processor
applies NO dynamic processing — the only output-stage option is a fixed scalar
gain to meet `output_peak_ceiling_db` (AGENTS.md no-limiter rule).
"""
from __future__ import annotations

import gc
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from dj_mix.paths import default_candidate

from ..mix_config import MixConfig
from ..mixutil import (  # noqa: E402
    db_to_lin,
    piecewise_cutoff,
    piecewise_gain,
    save_flac,
    texturize,
    time_varying_filter,
)


def load_audio(path: Path, sr: int) -> np.ndarray:
    """Stereo float32 loader that resamples when the file sr differs."""
    audio, source_sr = sf.read(str(path), dtype="float32", always_2d=True)
    if audio.shape[1] == 1:
        audio = np.repeat(audio, 2, axis=1)
    elif audio.shape[1] > 2:
        audio = audio[:, :2]
    if source_sr != sr:
        audio = resample_poly(audio, sr, source_sr, axis=0).astype(np.float32)
    return audio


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


def _output_path(config: MixConfig, suffix: str) -> Path:
    configured = config.recipe.get("output_path")
    if configured:
        return Path(configured)
    return default_candidate(f"{config.metadata.id}_{config.metadata.version}_{suffix}.flac")


def process_freeform_transition(config: MixConfig) -> MixResult:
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
    b_start_s = float(recipe.get("b_start_src_s", recipe.get("b_start_s", 0.0)))
    b_start_n = int(round(b_start_s * sr))
    xfade_n = min(a.shape[0] - start_n, b.shape[0] - b_start_n)
    if recipe.get("xfade_s") is not None:
        xfade_n = min(xfade_n, int(round(float(recipe["xfade_s"]) * sr)))
    if xfade_n <= 0:
        raise ValueError("Configured transition has no overlapping source audio")

    a_overlap = a[start_n:start_n + xfade_n]
    b_overlap = b[b_start_n:b_start_n + xfade_n]

    tex = recipe.get("texturize")
    if tex:
        a_processed = texturize(
            a_overlap,
            sr,
            lpf_start_hz=float(tex.get("lpf_start_hz", 22000.0)),
            lpf_end_hz=float(tex.get("lpf_end_hz", 2000.0)),
            reverb_wet_curve=tuple(tex.get("reverb_wet_curve", (0.0, 0.6))),
            room_size=float(tex.get("room_size", 0.85)),
            damping=float(tex.get("damping", 0.4)),
        ) * db_to_lin(float(tex.get("post_gain_db", 0.0)))
    else:
        a_processed = _filter(
            _filter(a_overlap, sr, "lowpass", recipe.get("a_lpf_curve_hz")),
            sr,
            "highpass",
            recipe.get("a_hpf_curve_hz"),
        )
    b_processed = _filter(
        _filter(b_overlap, sr, "lowpass", recipe.get("b_lpf_curve_hz")),
        sr,
        "highpass",
        recipe.get("b_hpf_curve_hz"),
    )
    del a_overlap, b_overlap
    gc.collect()

    a_gain = piecewise_gain(
        xfade_n,
        [tuple(p) for p in recipe.get("a_gain_curve", [[0, 1], [1, 0]])],
    )
    b_gain = piecewise_gain(
        xfade_n,
        [tuple(p) for p in recipe.get("b_gain_curve", [[0, 0], [1, 1]])],
    )
    transition = a_processed * a_gain[:, None] + b_processed * b_gain[:, None]
    del a_processed, b_processed
    gc.collect()

    mix = np.vstack([a[:start_n], transition, b[b_start_n + xfade_n:]])
    del a, b, transition
    gc.collect()

    # No limiter, no dynamics (AGENTS.md). Optional fixed scalar peak ceiling.
    ceiling_db = recipe.get("output_peak_ceiling_db")
    if ceiling_db is not None:
        peak = float(np.max(np.abs(mix)))
        if peak > 0:
            mix *= min(1.0, db_to_lin(float(ceiling_db)) / peak)

    output = _output_path(config, "freeform")
    output.parent.mkdir(parents=True, exist_ok=True)
    save_flac(output, mix, sr=sr, bits=bits)
    duration_sec = mix.shape[0] / sr
    del mix
    gc.collect()
    return MixResult(output, duration_sec, recipe)
