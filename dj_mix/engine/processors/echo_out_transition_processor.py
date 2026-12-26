"""Echo-out transition processor.

At the transition point, N beats of A are captured as a "throw" and fed into a
feedback delay. The delay tail rings out over `tail_bars` bars while B fades in
underneath.

Feedback delay is implemented manually: each delay repeat is a shifted+attenuated
copy of the throw, filtered for tape-like darkening. Repeats are accumulated into
a tail buffer.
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


# Delay division to beat fractions
_DELAY_DIVISIONS: dict[str, float] = {
    "1/2":   2.0,
    "1/4":   1.0,
    "1/4D":  1.5,   # dotted quarter
    "3/16":  0.75,
    "1/8":   0.5,
    "1/8D":  0.75,  # dotted eighth (same as 3/16 in 4/4)
}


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
                   cutoff_hz: float, order: int = 4) -> np.ndarray:
    nyq = sr / 2.0
    freq = np.clip(cutoff_hz / nyq, 1e-4, 0.999)
    sos = butter(order, freq, btype=btype, output="sos")
    out = np.empty_like(audio)
    for c in range(audio.shape[1]):
        out[:, c] = sosfilt(sos, audio[:, c]).astype(np.float32)
    return out


def _build_delay_tail(
    throw: np.ndarray,
    delay_n: int,
    feedback: float,
    tail_n: int,
    sr: int,
    high_cut_hz: float,
    low_cut_hz: float,
) -> np.ndarray:
    """Build a feedback delay tail by iterating repeats of `throw`.

    Each repeat is:
      1. Shifted by delay_n samples from the previous
      2. Multiplied by feedback^iteration
      3. High-cut and low-cut filtered (tape darkening)
    All repeats are accumulated into a tail_n-length buffer.
    """
    tail = np.zeros((tail_n, throw.shape[1]), dtype=np.float32)
    repeat = throw.copy()
    offset = 0  # first echo starts delay_n after throw start (throw occupies [0, len(throw)])
    gain = feedback  # first repeat gain

    while gain > 0.01 and offset + delay_n < tail_n:
        offset += delay_n
        # Filter for tape character
        repeat = _butter_filter(repeat, sr, "low", high_cut_hz)
        repeat = _butter_filter(repeat, sr, "high", low_cut_hz)
        repeat_scaled = repeat * gain

        end = min(offset + repeat_scaled.shape[0], tail_n)
        n_write = end - offset
        if n_write <= 0:
            break
        tail[offset: offset + n_write] += repeat_scaled[:n_write]
        gain *= feedback

    return tail


def _output_path(config: MixConfig) -> Path:
    configured = config.recipe.get("output_path")
    if configured:
        return Path(configured)
    return default_candidate(f"{config.metadata.id}_{config.metadata.version}_echo_out_transition.flac")


def process_echo_out_transition(config: MixConfig) -> MixResult:
    """Echo throw + feedback tail with B fading in underneath.

    Recipe params
    -------------
    a_transition_start_s : float
    bpm : float
    b_start_src_s : float, default 0.0
    delay_division : str, default "3/16"
    feedback : float, default 0.55
    wet_db : float, default -3.0
    capture_beats : int, default 2
    tail_bars : int, default 4
    high_cut_hz : float, default 6000.0
    low_cut_hz : float, default 120.0
    b_xfade_bars : float, default 2.0
    headroom_db : float, default -1.0
    """
    recipe = config.recipe
    sr = int(recipe.get("sr", 44100))
    bits = int(recipe.get("output_bits", 24))
    headroom_db = float(recipe.get("headroom_db", -1.0))
    bpm = float(recipe["bpm"])

    beat_s = 60.0 / bpm
    bar_s = bar_seconds(bpm)

    capture_beats = int(recipe.get("capture_beats", 2))
    tail_bars = int(recipe.get("tail_bars", 4))
    b_xfade_bars = float(recipe.get("b_xfade_bars", 2.0))
    feedback = float(recipe.get("feedback", 0.55))
    wet_db = float(recipe.get("wet_db", -3.0))
    high_cut_hz = float(recipe.get("high_cut_hz", 6000.0))
    low_cut_hz = float(recipe.get("low_cut_hz", 120.0))
    delay_div_str = recipe.get("delay_division", "3/16")

    delay_beats = _DELAY_DIVISIONS.get(delay_div_str, 0.75)
    delay_n = int(round(delay_beats * beat_s * sr))
    capture_n = int(round(capture_beats * beat_s * sr))
    tail_n = int(round(tail_bars * bar_s * sr))
    b_xfade_n = int(round(b_xfade_bars * bar_s * sr))

    check_and_free_memory(threshold_gb=4.0, label="echo_out_transition pre")
    a = _load(config.tracks["a"].path, sr)
    b = _load(config.tracks["b"].path, sr)

    transition_start_n = int(round(float(recipe["a_transition_start_s"]) * sr))
    b_start_n = int(round(float(recipe.get("b_start_src_s", 0.0)) * sr))
    b_start_n = max(0, min(b_start_n, b.shape[0]))

    # A prefix: everything before transition
    a_prefix = a[:transition_start_n].copy()

    # Capture window: capture_beats of A starting at transition_start
    cap_end = min(transition_start_n + capture_n, a.shape[0])
    throw = a[transition_start_n: cap_end].copy()
    # Pad throw to exactly capture_n if A ended early
    if throw.shape[0] < capture_n:
        throw = np.vstack([throw, np.zeros((capture_n - throw.shape[0], 2), dtype=np.float32)])

    # ── Build delay tail ──────────────────────────────────────────────────
    wet_gain = db_to_lin(wet_db)
    tail = _build_delay_tail(throw, delay_n, feedback, tail_n, sr, high_cut_hz, low_cut_hz)
    tail_wet = tail * wet_gain

    # ── Transition region ─────────────────────────────────────────────────
    # This region spans tail_n samples starting from transition_start.
    # It contains:
    #   - A dry (continuing after capture, fading out) + delay wet
    #   - B fading in over b_xfade_bars at the end of the tail

    # A dry during tail: A continues after capture, fading out from 1->0 over tail_n
    a_tail_src = a[transition_start_n: transition_start_n + tail_n]
    if a_tail_src.shape[0] < tail_n:
        a_tail_src = np.vstack([
            a_tail_src,
            np.zeros((tail_n - a_tail_src.shape[0], 2), dtype=np.float32)
        ])

    # A dry fades from 1 -> 0 over the whole tail region
    a_dry_fade = np.linspace(1.0, 0.0, tail_n, dtype=np.float32)
    a_dry_layer = a_tail_src * a_dry_fade[:, None]

    # The throw itself sits at the start of the tail region (dry, fully on)
    # The delay wet tail also starts at position 0 within this region
    # (first echo appears at delay_n within tail)
    # We add throw back dry (it's already in a_tail_src) so nothing extra needed.

    # B fade-in: starts at (tail_n - b_xfade_n) within the tail region, rises 0->1
    b_xfade_n_clamped = min(b_xfade_n, tail_n)
    b_start_in_tail = tail_n - b_xfade_n_clamped
    b_fade = np.zeros(tail_n, dtype=np.float32)
    b_fade[b_start_in_tail:] = np.linspace(0.0, 1.0, b_xfade_n_clamped, dtype=np.float32)

    b_for_tail = b[b_start_n: b_start_n + tail_n]
    if b_for_tail.shape[0] < tail_n:
        b_for_tail = np.vstack([
            b_for_tail,
            np.zeros((tail_n - b_for_tail.shape[0], 2), dtype=np.float32)
        ])

    b_layer = b_for_tail * b_fade[:, None]

    # Transition region = A dry (fading) + delay wet tail + B (fading in)
    transition_region = (a_dry_layer + tail_wet + b_layer).astype(np.float32)

    # B suffix: from b_start_n + tail_n (already faded to 1 so continue from full)
    b_suffix = b[b_start_n + tail_n:]

    mix = np.vstack([a_prefix, transition_region, b_suffix])
    mix = master_limit(mix, sr=sr, threshold_db=headroom_db)

    out = _output_path(config)
    save_flac(out, mix, sr=sr, bits=bits)
    duration_sec = mix.shape[0] / sr
    # release large audio buffers
    del a, b, a_prefix, throw, tail, tail_wet, a_tail_src, a_dry_layer, b_for_tail, b_layer, transition_region, b_suffix, mix
    gc.collect()

    check_and_free_memory(threshold_gb=4.0, label="echo_out_transition post")

    print(f"  echo_out: throw at {recipe['a_transition_start_s']:.2f}s, "
          f"delay={delay_div_str}, fb={feedback:.2f}, tail={tail_bars} bars @ {bpm:.1f} BPM")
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
