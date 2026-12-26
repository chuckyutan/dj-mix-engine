"""Adapters from historical recipe shapes to JSON curve transitions."""
from __future__ import annotations

from copy import deepcopy

from ..mix_config import MixConfig
from .curve_transition_processor import process_curve_transition


def _adapt(config: MixConfig, updates: dict):
    adapted = deepcopy(config)
    adapted.recipe = {**config.recipe, **updates}
    return process_curve_transition(adapted)


def process_bass_swap_crossfade(config: MixConfig):
    r = config.recipe
    center = float(r.get("bass_swap_center", r.get("SWAP_CENTER", 0.6)))
    width = float(r.get("bass_swap_width", r.get("SWAP_WIDTH", 0.25)))
    start = max(0, center - width / 2)
    end = min(1, center + width / 2)
    a_low, a_high = r.get("a_hpf_sweep_hz", [30, r.get("A_HPF_HIGH", 600)])
    b_values = r.get("b_hpf_sweep_hz", [r.get("B_HPF_HIGH", 600), 30])
    b_high, b_low = b_values
    updates = {
        "a_transition_start_s": r.get(
            "a_transition_start_s",
            r.get("A_END_TARGET_S", 0)
            - float(r.get("OVERLAP_BARS", 16)) * 4 * 60 / 123.0,
        ),
        "xfade_s": r.get(
            "xfade_s",
            float(r.get("OVERLAP_BARS", 16)) * 4 * 60 / 123.0,
        ),
        "a_hpf_curve_hz": [[0, a_low], [start, a_low], [end, a_high], [1, a_high]],
        "b_hpf_curve_hz": [[0, b_high], [start, b_high], [end, b_low], [1, b_low]],
        "a_gain_curve": [[0, 1], [1, 0]],
        "b_gain_curve": [[0, 0], [1, 1]],
    }
    return _adapt(config, updates)


def process_overlay_blend(config: MixConfig):
    r = config.recipe
    return _adapt(
        config,
        {
            "a_transition_start_s": r.get("a_transition_start_s", 0),
            "b_start_s": r.get("b_start_s", 0),
            "a_gain_curve": r.get("a_gain_curve", [[0, 1], [1, 1]]),
            "b_gain_curve": r.get("b_gain_curve", [[0, 0], [1, 1]]),
        },
    )


def process_free_tempo_eq_swap(config: MixConfig):
    r = config.recipe
    a_sweep = r.get("a_hpf_sweep_hz", [35, 900])
    b_sweep = r.get("b_lpf_sweep_hz", [1800, 22000])
    return _adapt(
        config,
        {
            "a_hpf_curve_hz": [[0, a_sweep[0]], [1, a_sweep[1]]],
            "b_lpf_curve_hz": [[0, b_sweep[0]], [1, b_sweep[1]]],
            "a_gain_curve": [[0, 1], [1, 0]],
            "b_gain_curve": [[0, 0], [1, 1]],
            "gain_curve_type": "equal_power",
            "limiter_release_ms": 120,
        },
    )


def process_free_tempo_eq_handoff(config: MixConfig):
    r = config.recipe
    return _adapt(
        config,
        {
            "a_hpf_curve_hz": r.get("a_hpf_curve_hz"),
            "b_hpf_curve_hz": r.get("b_hpf_curve_hz"),
            "a_gain_curve": [[0, 1], [1, 0]],
            "b_gain_curve": [[0, 0], [1, 1]],
            "gain_curve_type": "equal_power",
            "limiter_release_ms": r.get("limiter_release_ms", 120),
        },
    )


def process_free_tempo_hpf_handoff(config: MixConfig):
    r = config.recipe
    knee = float(r.get("a_fade_knee", 0.58))
    return _adapt(
        config,
        {
            "b_start_s": r.get("b_start_s", r.get("b_first_downbeat_s", 0)),
            "a_hpf_curve_hz": [[0, 30], [0.48, 30], [0.76, 650], [1, 650]],
            "b_hpf_curve_hz": [[0, r.get("b_intro_hpf_hz", 220)], [1, r.get("b_intro_hpf_hz", 220)]],
            "a_gain_curve": [[0, 1], [knee, 1], [1, 0]],
            "b_gain_curve": [[0, 0], [1, 1]],
        },
    )


def process_free_tempo_bass_swap(config: MixConfig):
    r = config.recipe
    if "pressure_intro_hpf_hz" in r:
        knee = float(r.get("a_fade_knee", 0.7))
        return _adapt(
            config,
            {
                "a_hpf_curve_hz": [[0, 30], [0.45, 30], [0.68, 750], [1, 750]],
                "b_hpf_curve_hz": [[0, r["pressure_intro_hpf_hz"]], [1, r["pressure_intro_hpf_hz"]]],
                "a_gain_curve": [[0, 1], [knee, 1], [1, 0]],
                "b_gain_curve": [[0, 0], [1, 1]],
                "a_gain_curve_type": r.get("a_fade_curve", "late_cosine_power_4"),
                "a_silence_before_open_ms": r.get("a_silence_before_kick_ms", 0),
                "dry_open_crossfade_ms": r.get("kick_open_crossfade_ms", 0),
                "limiter_release_ms": 120,
            },
        )
    return process_bass_swap_crossfade(config)
