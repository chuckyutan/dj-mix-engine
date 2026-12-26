"""Three-track chained transition: A->B then B->C in one continuous render.

Reproduces the `custom_three_track_curve_transition` and
`three_track_texture_bridge` final recipes.

Recipe shape:
  recipe.a_to_b — pair block with {a,b}-prefixed curve/gain/timing keys,
                  optional a_ramp_start_s/a_ramp_end_s/a_bpm/b_bpm tempo ramp.
  recipe.b_to_c — pair block with {b,c}-prefixed keys. b_transition_start_s is
                  in B *source* seconds; the processor offsets it into the
                  A+B mix timeline automatically.
  Output stage (driven by which keys are present):
    output_peak_ceiling_db          — fixed scalar gain to ceiling (no dynamics)
    limiter_release_ms/post_gain_db — legacy master_limit path used by a frozen
                                      recipe (kept only for reproduction)
  splice_smooth_ms — equal-power smoothing of the blend tail into the incoming
                     track at each pair boundary.

Per-pair gain_db (`a_gain_db` etc.) applies to the overlap region only,
matching the build scripts this processor replaces.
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
    equal_power_fade,
    master_limit,
    piecewise_cutoff,
    piecewise_gain,
    save_flac,
    tempo_ramp_resample,
    time_varying_filter,
)


def load_audio(path: Path, sr: int) -> np.ndarray:
    """Stereo float32 loader that resamples when the file sr differs.

    Uses resample_poly(audio, sr, source_sr) — the same call the historical
    build scripts used — so frozen recipes reproduce bit-identically.
    """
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


def _pair_transition(
    a: np.ndarray,
    b: np.ndarray,
    sr: int,
    cfg: dict,
    a_pfx: str,
    b_pfx: str,
    smooth_ms: float = 0.0,
) -> tuple[np.ndarray, float]:
    """Crossfade b into a. Returns (mix, b_source_offset_in_mix_seconds)."""
    start_n = int(round(float(cfg[f"{a_pfx}_transition_start_s"]) * sr))
    b_start_n = int(round(float(cfg[f"{b_pfx}_start_src_s"]) * sr))
    xfade_n = min(
        int(round(float(cfg["xfade_s"]) * sr)),
        a.shape[0] - start_n,
        b.shape[0] - b_start_n,
    )
    if xfade_n <= 0:
        raise ValueError(
            f"{a_pfx}->{b_pfx} transition has no overlapping source audio"
        )
    a_part = a[start_n:start_n + xfade_n] * db_to_lin(
        float(cfg.get(f"{a_pfx}_gain_db", 0.0)),
    )
    b_part = b[b_start_n:b_start_n + xfade_n] * db_to_lin(
        float(cfg.get(f"{b_pfx}_gain_db", 0.0)),
    )
    a_part = _filter(
        _filter(a_part, sr, "lowpass", cfg.get(f"{a_pfx}_lpf_curve_hz")),
        sr,
        "highpass",
        cfg.get(f"{a_pfx}_hpf_curve_hz"),
    )
    b_part = _filter(
        _filter(b_part, sr, "lowpass", cfg.get(f"{b_pfx}_lpf_curve_hz")),
        sr,
        "highpass",
        cfg.get(f"{b_pfx}_hpf_curve_hz"),
    )
    blend = (
        a_part * piecewise_gain(
            xfade_n, [tuple(p) for p in cfg[f"{a_pfx}_gain_curve"]],
        )[:, None]
        + b_part * piecewise_gain(
            xfade_n, [tuple(p) for p in cfg[f"{b_pfx}_gain_curve"]],
        )[:, None]
    )
    del a_part, b_part
    smooth_n = min(int(round(smooth_ms * sr / 1000)), xfade_n)
    if smooth_n > 0:
        blend[-smooth_n:] = (
            blend[-smooth_n:] * equal_power_fade(smooth_n, "out")[:, None]
            + b[b_start_n + xfade_n - smooth_n:b_start_n + xfade_n]
            * equal_power_fade(smooth_n, "in")[:, None]
        )
    mix = np.vstack([a[:start_n], blend, b[b_start_n + xfade_n:]])
    del blend
    gc.collect()
    return mix, start_n / sr - b_start_n / sr


def _output_path(config: MixConfig) -> Path:
    configured = config.recipe.get("output_path")
    if configured:
        return Path(configured)
    return default_candidate(f"{config.metadata.id}_{config.metadata.version}_three_track.flac")


def process_three_track_curve_transition(config: MixConfig) -> MixResult:
    recipe = config.recipe
    sr = int(recipe.get("sr", 44100))
    bits = int(recipe.get("output_bits", 24))
    smooth_ms = float(recipe.get("splice_smooth_ms", 0.0))

    a = load_audio(Path(config.tracks["a"].path), sr)
    b = load_audio(Path(config.tracks["b"].path), sr)
    c = load_audio(Path(config.tracks["c"].path), sr)

    ab_cfg = dict(recipe["a_to_b"])
    if ab_cfg.get("a_ramp_start_s") is not None:
        # Ramp A's tail onto B's tempo grid; transition timing maps through
        # the ramp's source->mix time function.
        ramp_start_n = int(round(float(ab_cfg["a_ramp_start_s"]) * sr))
        a_head = a[:ramp_start_n]
        a_lifted, src_to_mix = tempo_ramp_resample(
            a[ramp_start_n:],
            sr,
            ramp_start_src_s=0.0,
            ramp_end_src_s=float(ab_cfg["a_ramp_end_s"])
            - float(ab_cfg["a_ramp_start_s"]),
            bpm_from=float(ab_cfg["a_bpm"]),
            bpm_to=float(ab_cfg["b_bpm"]),
        )
        a = np.vstack([a_head, a_lifted])
        del a_head, a_lifted
        gc.collect()
        ab_cfg["a_transition_start_s"] = float(ab_cfg["a_ramp_start_s"]) + src_to_mix(
            float(ab_cfg["a_transition_start_s"]) - float(ab_cfg["a_ramp_start_s"]),
        )

    ab_mix, b_offset_s = _pair_transition(a, b, sr, ab_cfg, "a", "b", smooth_ms)
    del a, b
    gc.collect()

    bc_cfg = dict(recipe["b_to_c"])
    bc_cfg["b_transition_start_s"] = (
        float(bc_cfg["b_transition_start_s"]) + b_offset_s
    )
    mix, _ = _pair_transition(ab_mix, c, sr, bc_cfg, "b", "c", smooth_ms)
    del ab_mix, c
    gc.collect()

    if recipe.get("output_peak_ceiling_db") is not None:
        peak = float(np.max(np.abs(mix)))
        if peak > 0:
            mix *= min(
                1.0,
                db_to_lin(float(recipe["output_peak_ceiling_db"])) / peak,
            )
    elif "limiter_release_ms" in recipe or "post_gain_db" in recipe:
        # Legacy reproduction path (a frozen recipe). New recipes should use
        # output_peak_ceiling_db instead — no limiter per AGENTS.md.
        mix = master_limit(
            mix,
            sr=sr,
            threshold_db=float(recipe.get("limiter_db", -1.0)),
            release_ms=float(recipe.get("limiter_release_ms", 150.0)),
        )
        mix *= db_to_lin(float(recipe.get("post_gain_db", 0.0)))

    output = _output_path(config)
    output.parent.mkdir(parents=True, exist_ok=True)
    save_flac(output, mix, sr=sr, bits=bits)

    # Optional check excerpts around each pair boundary.
    ab_start_n = int(round(float(ab_cfg["a_transition_start_s"]) * sr))
    bc_start_n = int(round(float(bc_cfg["b_transition_start_s"]) * sr))
    for key, start_n, xfade_s in (
        ("check_a_to_b", ab_start_n, float(ab_cfg["xfade_s"])),
        ("check_b_to_c", bc_start_n, float(bc_cfg["xfade_s"])),
    ):
        check_path = recipe.get(key)
        if not check_path:
            continue
        check_path = Path(check_path)
        check_path.parent.mkdir(parents=True, exist_ok=True)
        s = max(0, start_n - 16 * sr)
        e = min(mix.shape[0], start_n + int((xfade_s + 24) * sr))
        save_flac(check_path, mix[s:e], sr=sr, bits=bits)

    duration_sec = mix.shape[0] / sr
    del mix
    gc.collect()
    return MixResult(output, duration_sec, recipe)
