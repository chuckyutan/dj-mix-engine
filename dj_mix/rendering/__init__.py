"""Rendering layer: DSP only, faithful to the input samples.

No generation, no resynthesis. Time-stretch is rubberband; everything else
is biquad / gain automation / mix.
"""

from .assembler import assemble
from .dsp import (
    apply_gain_curve,
    biquad_filter,
    crossover_split,
    make_curve,
)
from .gain import apply_headroom, energy_arc_curve, measure_integrated_lufs, normalize_gain_db
from .io import load_audio, save_audio
from .time_match import stretch_to_bpm
from .transitions import render_fade_gap_in, render_long_blend_with_bass_swap

__all__ = [
    "load_audio", "save_audio",
    "apply_gain_curve", "biquad_filter", "crossover_split", "make_curve",
    "stretch_to_bpm",
    "render_long_blend_with_bass_swap", "render_fade_gap_in",
    "normalize_gain_db", "energy_arc_curve", "apply_headroom", "measure_integrated_lufs",
    "assemble",
]
