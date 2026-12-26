"""Processor for legacy phrase-transition JSON recipes."""
from __future__ import annotations

from copy import deepcopy

from ..mix_config import MixConfig
from .tension_build_with_texturize_processor import (
    process_tension_build_with_texturize,
)


def process_phrase_transition(config: MixConfig):
    recipe = config.recipe
    normalized = {
        "sr": recipe.get("sr", 44100),
        "output_bits": recipe.get("output_bits", 24),
        "a_ramp": {"enabled": False},
        "a_tension": {
            "bars": 0,
            "cut_src_s": recipe["A_END_SRC_S"],
            "cut_method": "exact",
            "texturize": {
                "lpf_start_hz": 22000,
                "lpf_end_hz": 22000,
                "reverb_wet_curve": [0, 0],
            },
        },
        "a_fadeout": {"bars": 0},
        "silence": {"bars": recipe.get("SILENCE_BARS", 0)},
        "b_breakdown": {
            "start_in_src_s": recipe.get("B_START_SRC_S", 0),
            "hpf_enabled": True,
            "highs_only_dur_s": max(
                0,
                recipe.get("B_KICK_TARGET_SRC_S", 0)
                - recipe.get("B_START_SRC_S", 0),
            ),
            "hpf_hold_hz": recipe.get("B_BREAKDOWN_HPF_HZ", 700),
            "hpf_drop_hz": 30,
            "hpf_drop_s": recipe.get("B_DROP_OPEN_S", 0.5),
            "hpf_buffer_s": 0.5,
        },
        "master": {"limiter_threshold_db": -1},
    }
    adapted = deepcopy(config)
    adapted.recipe = normalized
    return process_tension_build_with_texturize(adapted)
