"""Loop-roll-drop transition processor.

Loops A's audio starting at a_roll_start_s for start_loop_bars bars, then halves
the loop length halve_steps times (each shorter loop repeated repetitions_per_step
times), creating a classic DJ loop-roll stutter that resolves into B's downbeat.

Assembly:
  A_prefix (up to roll start)
  + loop at start_loop_bars * reps
  + loop at start_loop_bars/2 * reps
  + loop at start_loop_bars/4 * reps
  + ...
  + B from b_drop_src_s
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
    bar_seconds,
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


def _output_path(config: MixConfig) -> Path:
    configured = config.recipe.get("output_path")
    if configured:
        return Path(configured)
    return default_candidate(f"{config.metadata.id}_{config.metadata.version}_loop_roll_drop.flac")


def process_loop_roll_drop(config: MixConfig) -> MixResult:
    """Loop-roll stutter transition dropping into B's downbeat.

    Recipe params
    -------------
    a_roll_start_s : float
        Where the loop roll begins in A source.
    bpm : float
    b_drop_src_s : float, default 0.0
    start_loop_bars : float, default 1.0 (can be 2.0, 1.0, 0.5, 0.25)
    halve_steps : int, default 3 (1..6)
    repetitions_per_step : int, default 2
    headroom_db : float, default -1.0
    """
    recipe = config.recipe
    sr = int(recipe.get("sr", 44100))
    bits = int(recipe.get("output_bits", 24))
    headroom_db = float(recipe.get("headroom_db", -1.0))
    bpm = float(recipe["bpm"])
    bar_s = bar_seconds(bpm)

    roll_start_n = int(round(float(recipe["a_roll_start_s"]) * sr))
    b_drop_n = int(round(float(recipe.get("b_drop_src_s", 0.0)) * sr))
    start_loop_bars = float(recipe.get("start_loop_bars", 1.0))
    halve_steps = max(1, min(6, int(recipe.get("halve_steps", 3))))
    reps_per_step = max(1, int(recipe.get("repetitions_per_step", 2)))

    check_and_free_memory(threshold_gb=4.0, label="loop_roll_drop pre")
    a = _load(config.tracks["a"].path, sr)
    b = _load(config.tracks["b"].path, sr)

    b_drop_n = max(0, min(b_drop_n, b.shape[0]))

    # A prefix: everything before the roll start
    a_prefix = a[:roll_start_n].copy()

    # Initial loop window
    loop_bars = start_loop_bars
    loop_n = int(round(loop_bars * bar_s * sr))

    # Extract full loop from A at roll_start
    loop_end = min(roll_start_n + loop_n, a.shape[0])
    base_loop = a[roll_start_n: loop_end].copy()
    # Pad if A ends before the full loop
    if base_loop.shape[0] < loop_n:
        base_loop = np.vstack([
            base_loop,
            np.zeros((loop_n - base_loop.shape[0], 2), dtype=np.float32)
        ])

    # ── Build the roll section ─────────────────────────────────────────────
    # Step 0: start_loop_bars, step 1: half, step 2: quarter, ...
    roll_parts = []
    current_loop = base_loop.copy()
    current_loop_n = loop_n

    for step in range(halve_steps + 1):  # step 0 = full, step halve_steps = last halved
        # Repeat this loop length `reps_per_step` times
        for _ in range(reps_per_step):
            roll_parts.append(current_loop[:current_loop_n].copy())

        if step < halve_steps:
            # Halve the loop length for the next step
            current_loop_n = max(1, current_loop_n // 2)

    roll_section = np.vstack(roll_parts)

    # B from drop downbeat
    b_suffix = b[b_drop_n:]

    mix = np.vstack([a_prefix, roll_section, b_suffix])
    mix = master_limit(mix, sr=sr, threshold_db=headroom_db)

    out = _output_path(config)
    save_flac(out, mix, sr=sr, bits=bits)
    duration_sec = mix.shape[0] / sr
    total_roll_s = roll_section.shape[0] / sr
    # release large audio buffers
    del a, b, a_prefix, base_loop, roll_parts, roll_section, b_suffix, mix
    gc.collect()

    check_and_free_memory(threshold_gb=4.0, label="loop_roll_drop post")

    print(f"  loop_roll_drop: roll at {recipe['a_roll_start_s']:.2f}s, "
          f"start={start_loop_bars}bars, {halve_steps} halvings x{reps_per_step}reps, "
          f"roll={total_roll_s:.2f}s @ {bpm:.1f} BPM")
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
