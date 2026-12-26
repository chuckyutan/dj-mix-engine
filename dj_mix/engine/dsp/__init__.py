"""engine.dsp — DSP primitives for use across processors and the assembler.

Functions from dj_mix.rendering.dsp are accessible via lazy import to avoid
circular-import issues (assembler ↔ engine.transition). Import them directly:

    from dj_mix.rendering.dsp import piecewise_gain_curve, time_varying_filter

Effect building blocks live in engine.dsp.effects.
"""
