"""JSON-driven transition processor for free-tempo and custom handoffs."""
from __future__ import annotations

import gc
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
from pedalboard import Compressor, Pedalboard
from scipy.signal import resample_poly

from dj_mix.paths import default_candidate
from dj_mix.rendering.dsp import apply_tremolo

from ..mix_config import MixConfig
from ..mixutil import (  # noqa: E402
    check_and_free_memory,
    db_to_lin,
    equal_power_fade,
    master_limit,
    piecewise_cutoff,
    piecewise_gain,
    save_flac,
    tempo_ramp_resample,
    time_varying_filter,
)


@dataclass
class MixResult:
    output_path: Path
    duration_sec: float
    params: dict


PRESETS = {
    "custom_free_tempo_intro_under_build": {
        "a_lpf_curve_hz": [[0, 19000], [0.46, 11000], [0.74, 3200], [1, 1200]],
        "a_hpf_curve_hz": [[0, 30], [0.50, 30], [0.78, 360], [1, 1200]],
        "b_hpf_curve_hz": [[0, 780], [0.42, 780], [0.68, 180], [0.86, 55], [1, 30]],
        "a_gain_curve": [[0, 1], [0.48, 0.86], [0.78, 0.34], [1, 0]],
        "b_gain_curve": [[0, 0], [0.10, 0.28], [0.52, 0.62], [0.82, 0.94], [1, 1]],
        "limiter_release_ms": 140,
    },
    "custom_free_tempo_bass_handoff": {
        "a_lpf_curve_hz": [[0, 19000], [0.38, 12500], [0.68, 3200], [1, 1200]],
        "a_hpf_curve_hz": [[0, 30], [0.34, 30], [0.62, 320], [1, 1200]],
        "b_hpf_curve_hz": [[0, 980], [0.34, 980], [0.58, 320], [0.82, 80], [1, 30]],
        "a_gain_curve": [[0, 1], [0.38, 0.86], [0.70, 0.38], [1, 0]],
        "b_gain_curve": [[0, 0], [0.38, 0], [0.64, 0.52], [1, 1]],
        "limiter_release_ms": 130,
    },
    "custom_free_tempo_texture_handoff": {
        "a_lpf_curve_hz": [[0, 18000], [0.50, 10000], [0.80, 3000], [1, 1200]],
        "a_hpf_curve_hz": [[0, 30], [0.52, 30], [0.82, 330], [1, 1100]],
        "b_hpf_curve_hz": [[0, 760], [0.34, 760], [0.66, 180], [0.88, 50], [1, 30]],
        "a_gain_curve": [[0, 1], [0.50, 0.87], [0.80, 0.39], [1, 0]],
        "b_gain_curve": [[0, 0], [0.10, 0.30], [0.46, 0.67], [1, 1]],
        "limiter_release_ms": 140,
    },
}


def _load_audio(path: str | Path, target_sr: int) -> np.ndarray:
    audio, source_sr = sf.read(path, dtype="float32", always_2d=True)
    if audio.shape[1] == 1:
        audio = np.repeat(audio, 2, axis=1)
    elif audio.shape[1] > 2:
        audio = audio[:, :2]
    if source_sr != target_sr:
        divisor = math.gcd(source_sr, target_sr)
        audio = resample_poly(
            audio,
            target_sr // divisor,
            source_sr // divisor,
            axis=0,
        ).astype(np.float32)
    return audio


def _filter(audio, sr, kind, curve):
    if not curve:
        return audio
    return time_varying_filter(
        audio,
        sr,
        kind,
        cutoff_fn=piecewise_cutoff([tuple(point) for point in curve]),
    )


def _output_path(config: MixConfig, suffix: str) -> Path:
    configured = config.recipe.get("output_path")
    if configured:
        return Path(configured)
    return default_candidate(f"{config.metadata.id}_{config.metadata.version}_{suffix}.flac")


def _add_chop_events(
    source: np.ndarray,
    length: int,
    sr: int,
    events: list[dict],
) -> np.ndarray:
    out = np.zeros((length, 2), dtype=np.float32)
    for event in events:
        place = int(round(float(event["place_s"]) * sr))
        start = int(round(float(event["source_s"]) * sr))
        duration = int(round(float(event["duration_s"]) * sr))
        duration = min(duration, length - place, source.shape[0] - start)
        taper = min(int(round(float(event.get("taper_s", 0.012)) * sr)), duration // 3)
        if place < 0 or start < 0 or duration <= taper * 2:
            continue
        curve = np.ones(duration, dtype=np.float32)
        curve[:taper] = np.linspace(0, 1, taper, dtype=np.float32)
        curve[-taper:] = np.linspace(1, 0, taper, dtype=np.float32)
        out[place:place + duration] += (
            source[start:start + duration]
            * curve[:, None]
            * float(event.get("gain", 1.0))
        )
    return out


def _warp_chop_layer(audio: np.ndarray, sr: int, settings: dict) -> np.ndarray:
    threshold_db = float(settings.get("threshold_db", -24.0))
    ratio = float(settings.get("ratio", 8.0))
    attack_ms = float(settings.get("attack_ms", 8.0))
    release_ms = float(settings.get("release_ms", 180.0))
    board = Pedalboard([
        Compressor(
            threshold_db=threshold_db,
            ratio=ratio,
            attack_ms=attack_ms,
            release_ms=release_ms,
        ),
    ])
    warped = board(audio.T, sr).T.astype(np.float32)

    rate_start = float(settings.get("rate_start_hz", 1.8))
    rate_end = float(settings.get("rate_end_hz", 3.6))
    depth_start = float(settings.get("depth_start", 0.15))
    depth_end = float(settings.get("depth_end", 0.65))
    progress = np.linspace(0, 1, warped.shape[0], dtype=np.float32)
    rate = rate_start + (rate_end - rate_start) * progress
    depth = depth_start + (depth_end - depth_start) * progress
    phase = 2 * np.pi * np.cumsum(rate) / sr
    pump = 1.0 - depth * (0.5 + 0.5 * np.sin(phase))
    warped *= pump[:, None]

    drive = float(settings.get("drive", 1.6))
    return (np.tanh(warped * drive) / np.tanh(drive)).astype(np.float32)


def _loop_source(
    source: np.ndarray,
    sr: int,
    start_s: float,
    end_s: float,
    length: int,
    crossfade_ms: float,
) -> np.ndarray:
    start = int(round(start_s * sr))
    end = int(round(end_s * sr))
    segment = source[start:end].copy()
    if segment.shape[0] < 2:
        raise ValueError("Loop source segment is empty")
    fade_n = min(
        int(round(crossfade_ms * sr / 1000)),
        segment.shape[0] // 4,
    )
    repeats = math.ceil(length / segment.shape[0])
    looped = np.tile(segment, (repeats, 1))[:length]
    if fade_n > 0:
        for boundary in range(segment.shape[0], length, segment.shape[0]):
            start = max(0, boundary - fade_n)
            end = min(length, boundary + fade_n)
            n = min(boundary - start, end - boundary)
            if n <= 0:
                continue
            before = looped[boundary - n:boundary].copy()
            after = looped[boundary:boundary + n].copy()
            fade = np.linspace(0, 1, n, dtype=np.float32)[:, None]
            blend = before * (1 - fade) + after * fade
            looped[boundary - n:boundary] = blend
            looped[boundary:boundary + n] = blend
    return looped


def process_curve_transition(config: MixConfig) -> MixResult:
    recipe = {**PRESETS.get(config.metadata.template, {}), **config.recipe}
    sr = int(recipe.get("sr", 44100))
    bits = int(recipe.get("output_bits", 24))
    check_and_free_memory(threshold_gb=4.0, label="curve_transition pre")
    a = _load_audio(config.tracks["a"].path, sr) * db_to_lin(
        float(recipe.get("a_gain_db", 0.0)),
    )
    b = _load_audio(config.tracks["b"].path, sr) * db_to_lin(
        float(recipe.get("b_gain_db", 0.0)),
    )

    start_s = float(recipe["a_transition_start_s"])
    if recipe.get("a_ramp_start_s") is not None:
        a, src_to_mix = tempo_ramp_resample(
            a,
            sr,
            ramp_start_src_s=float(recipe["a_ramp_start_s"]),
            ramp_end_src_s=float(recipe["a_ramp_end_s"]),
            bpm_from=float(recipe["a_bpm"]),
            bpm_to=float(recipe["b_bpm"]),
        )
        start_s = src_to_mix(start_s)
    start_n = int(round(start_s * sr))
    b_start_s = float(recipe.get("b_start_s", recipe.get("b_start_src_s", 0.0)))
    b_start_n = int(round(b_start_s * sr))
    requested = recipe.get("xfade_s")
    xfade_n = min(a.shape[0] - start_n, b.shape[0] - b_start_n)
    if requested is not None:
        xfade_n = min(xfade_n, int(round(float(requested) * sr)))
    if xfade_n <= 0:
        raise ValueError("Configured transition has no overlapping source audio")

    a_overlap = a[start_n:start_n + xfade_n]
    b_overlap = b[b_start_n:b_start_n + xfade_n]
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
    if recipe.get("a_tremolo"):
        a_processed = apply_tremolo(a_processed, sr, recipe["a_tremolo"])
    if recipe.get("b_tremolo"):
        b_processed = apply_tremolo(b_processed, sr, recipe["b_tremolo"])
    b_gate_events = recipe.get("b_gate_events", [])
    if b_gate_events:
        gate = np.zeros(xfade_n, dtype=np.float32)
        taper_n = int(round(float(recipe.get("b_gate_taper_ms", 10.0)) * sr / 1000))
        for event in b_gate_events:
            start = int(round(float(event["start_s"]) * sr))
            end = xfade_n if event.get("open_ended") else start + int(
                round(float(event["duration_s"]) * sr),
            )
            start = max(0, min(start, xfade_n))
            end = max(start, min(end, xfade_n))
            if end <= start:
                continue
            gate[start:end] = 1.0
            fade = min(taper_n, (end - start) // 3)
            if fade > 0:
                gate[start:start + fade] *= np.linspace(0, 1, fade, dtype=np.float32)
                if not event.get("open_ended"):
                    gate[end - fade:end] *= np.linspace(1, 0, fade, dtype=np.float32)
        b_processed *= gate[:, None]

    if recipe.get("a_gain_curve_type", "").startswith("late_cosine_power_"):
        power = int(recipe["a_gain_curve_type"].rsplit("_", 1)[1])
        knee = float(recipe.get("a_fade_knee", 0.7))
        clear_n = int(round(float(recipe.get("a_silence_before_open_ms", 0)) * sr / 1000))
        audible_n = max(1, xfade_n - clear_n)
        fraction = np.linspace(0, 1, audible_n, dtype=np.float32)
        a_gain = np.ones(xfade_n, dtype=np.float32)
        tail = fraction >= knee
        progress = (fraction[tail] - knee) / (1 - knee)
        a_gain[np.flatnonzero(tail)] = np.cos(progress * np.pi / 2) ** power
        a_gain[audible_n:] = 0
        b_gain = equal_power_fade(xfade_n, "in")
    elif recipe.get("gain_curve_type") == "equal_power":
        a_gain = equal_power_fade(xfade_n, "out")
        b_gain = equal_power_fade(xfade_n, "in")
    else:
        a_gain = piecewise_gain(
            xfade_n,
            [tuple(point) for point in recipe.get("a_gain_curve", [[0, 1], [1, 0]])],
        )
        b_gain = piecewise_gain(
            xfade_n,
            [tuple(point) for point in recipe.get("b_gain_curve", [[0, 0], [1, 1]])],
        )
    transition = a_processed * a_gain[:, None] + b_processed * b_gain[:, None]
    for layer in recipe.get("additional_layers", []):
        source = a_overlap if layer.get("source") == "a" else b_overlap
        processed = _filter(
            _filter(source, sr, "lowpass", layer.get("lpf_curve_hz")),
            sr,
            "highpass",
            layer.get("hpf_curve_hz"),
        )
        gain = piecewise_gain(
            xfade_n,
            [tuple(point) for point in layer.get("gain_curve", [[0, 0], [1, 0]])],
        )
        transition += processed * gain[:, None]
    for layer in recipe.get("loop_layers", []):
        source = a if layer.get("source") == "a" else b
        looped = _loop_source(
            source,
            sr,
            float(layer["start_src_s"]),
            float(layer["end_src_s"]),
            xfade_n,
            float(layer.get("crossfade_ms", 12.0)),
        )
        looped = _filter(
            _filter(looped, sr, "lowpass", layer.get("lpf_curve_hz")),
            sr,
            "highpass",
            layer.get("hpf_curve_hz"),
        )
        gain = piecewise_gain(
            xfade_n,
            [tuple(point) for point in layer.get("gain_curve", [[0, 1], [1, 1]])],
        )
        transition += looped * gain[:, None]
    events = recipe.get("chop_events", [])
    if events:
        if recipe.get("chop_hpf_curve_hz"):
            chop_source_start = int(
                round(float(recipe.get("chop_source_start_s", b_start_s)) * sr),
            )
            chop_source = b[chop_source_start:chop_source_start + xfade_n]
            chop_source = _filter(
                chop_source,
                sr,
                "highpass",
                recipe.get("chop_hpf_curve_hz"),
            )
        else:
            chop_source = b_processed
        chops = _add_chop_events(chop_source, xfade_n, sr, events)
        chop_gain = piecewise_gain(
            xfade_n,
            [tuple(point) for point in recipe.get("chop_gain_curve", [[0, 1], [1, 1]])],
        )
        transition += chops * chop_gain[:, None]
    for layer in recipe.get("additional_chop_layers", []):
        source = a_overlap if layer.get("source") == "a" else b_overlap
        source = _filter(
            _filter(source, sr, "lowpass", layer.get("lpf_curve_hz")),
            sr,
            "highpass",
            layer.get("hpf_curve_hz"),
        )
        chops = _add_chop_events(
            source,
            xfade_n,
            sr,
            layer.get("events", []),
        )
        if layer.get("warp"):
            chops = _warp_chop_layer(chops, sr, layer["warp"])
        gain = piecewise_gain(
            xfade_n,
            [tuple(point) for point in layer.get("gain_curve", [[0, 1], [1, 1]])],
        )
        transition += chops * gain[:, None]
    if recipe.get("transition_tremolo"):
        transition = apply_tremolo(transition, sr, recipe["transition_tremolo"])
    dry_open_ms = float(recipe.get("dry_open_crossfade_ms", 0))
    if dry_open_ms > 0:
        smooth_n = int(round(dry_open_ms * sr / 1000))
        transition[-smooth_n:] *= np.linspace(1, 0, smooth_n, dtype=np.float32)[:, None]
        b_tail = b[b_start_n + xfade_n - smooth_n:].copy()
        b_tail[:smooth_n] *= np.linspace(0, 1, smooth_n, dtype=np.float32)[:, None]
        mix = np.vstack([a[:start_n], transition[:-smooth_n], b_tail])
    else:
        mix = np.vstack([a[:start_n], transition, b[b_start_n + xfade_n:]])
    # headroom_db is the new unified param; fall back to legacy limiter_db
    _headroom = float(recipe.get(
        "headroom_db",
        recipe.get("limiter_db", -1.0),
    ))
    mix = master_limit(mix, sr=sr, threshold_db=_headroom)
    # post_limiter_gain_db is absorbed into headroom_db when present; skip if headroom_db used
    if "headroom_db" not in recipe:
        mix *= db_to_lin(float(recipe.get("post_gain_db", recipe.get("post_limiter_gain_db", 0))))

    output = _output_path(config, "curve_transition")
    save_flac(output, mix, sr=sr, bits=bits)
    duration_sec = mix.shape[0] / sr
    # release large audio buffers
    del a, b, a_overlap, b_overlap, a_processed, b_processed, transition, mix
    gc.collect()
    check_and_free_memory(threshold_gb=4.0, label="curve_transition post")
    return MixResult(output, duration_sec, recipe)
