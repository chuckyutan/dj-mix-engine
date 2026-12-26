"""Cut-slam transition processor.

Cuts A at a hard edit point, inserts an optional N-beat silence gap, then B starts.
Tiny click-suppression fade is applied at both cut edges to kill DC/click artefacts.
"""
from __future__ import annotations

import gc
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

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


def _click_taper(audio: np.ndarray, sr: int, fade_ms: int, position: str) -> np.ndarray:
    """Apply a short linear ramp at start or end to suppress clicks at hard cuts."""
    n = int(fade_ms * sr / 1000)
    if n <= 0 or n >= audio.shape[0]:
        return audio
    out = audio.copy()
    if position == "end":
        ramp = np.linspace(1.0, 0.0, n, dtype=np.float32)
        out[-n:] *= ramp[:, None]
    else:
        ramp = np.linspace(0.0, 1.0, n, dtype=np.float32)
        out[:n] *= ramp[:, None]
    return out


def _output_path(config: MixConfig) -> Path:
    configured = config.recipe.get("output_path")
    if configured:
        return Path(configured)
    return default_candidate(f"{config.metadata.id}_{config.metadata.version}_cut_slam.flac")


def process_cut_slam(config: MixConfig) -> MixResult:
    """Hard cut from A to B with optional silence gap and click-suppression fades.

    Recipe params
    -------------
    a_cut_src_s : float
        Where to cut A in source seconds (inclusive up to this point).
    b_start_src_s : float, default 0.0
    gap_beats : int, default 0  (0, 1, or 2)
        Number of silent beats inserted between A end and B start.
    bpm : float
        BPM used to compute beat duration for gap.
    fade_ms : int, default 8
        Click-suppression ramp length in milliseconds on both cut edges.
    headroom_db : float, default -1.0
    """
    recipe = config.recipe
    sr = int(recipe.get("sr", 44100))
    bits = int(recipe.get("output_bits", 24))
    fade_ms = int(recipe.get("fade_ms", 8))
    headroom_db = float(recipe.get("headroom_db", -1.0))
    bpm = float(recipe["bpm"])
    gap_beats = int(recipe.get("gap_beats", 0))

    check_and_free_memory(threshold_gb=4.0, label="cut_slam pre")
    a = _load(config.tracks["a"].path, sr)
    b = _load(config.tracks["b"].path, sr)

    # A prefix: everything up to cut point
    a_cut_n = int(round(float(recipe["a_cut_src_s"]) * sr))
    a_cut_n = max(0, min(a_cut_n, a.shape[0]))
    a_prefix = a[:a_cut_n].copy()

    # Apply click suppression at the cut end of A
    a_prefix = _click_taper(a_prefix, sr, fade_ms, position="end")

    # Optional silence gap
    beat_s = 60.0 / bpm
    gap_n = int(round(gap_beats * beat_s * sr))
    silence = np.zeros((gap_n, 2), dtype=np.float32)

    # B suffix from b_start_src_s
    b_start_n = int(round(float(recipe.get("b_start_src_s", 0.0)) * sr))
    b_start_n = max(0, min(b_start_n, b.shape[0]))
    b_suffix = b[b_start_n:].copy()

    # Apply click suppression at the start of B
    b_suffix = _click_taper(b_suffix, sr, fade_ms, position="start")

    mix = np.vstack([a_prefix, silence, b_suffix])
    mix = master_limit(mix, sr=sr, threshold_db=headroom_db)

    out = _output_path(config)
    save_flac(out, mix, sr=sr, bits=bits)
    duration_sec = mix.shape[0] / sr
    # release large audio buffers
    del a, b, a_prefix, b_suffix, silence, mix
    gc.collect()

    check_and_free_memory(threshold_gb=4.0, label="cut_slam post")

    print(f"  cut_slam: A cut at {recipe['a_cut_src_s']:.2f}s, gap={gap_beats} beats, "
          f"B from {recipe.get('b_start_src_s', 0.0):.2f}s")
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
