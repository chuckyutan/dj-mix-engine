"""Implements transitions for M1:
- long_blend + bass_swap (beatmatched overlay with low-band handoff)
- fade_gap_in (A fades to silence → gap → B enters at its own tempo)

These are the two M1 primitives. M2+ will add stem-aware moves (acapella overlay,
drum swap) and stretching variants.

Strategy
--------
1. Both tracks are at the same SR.
2. B has been pre-stretched to match A's effective BPM.
3. We pick a swap point inside the blend (default: blend midpoint, snapped
   to a downbeat).
4. Split both A and B into (low, high) via a Butterworth crossover.
5. In the blend region:
     A_high * a_gain_curve  +  B_high * b_gain_curve
     A_low  * a_low_curve   +  B_low  * b_low_curve
   where the *low* curves cross over at the swap point in ~1 beat (clean bass
   handoff), and the *high/full* curves are the long, smooth blend.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .dsp import (
    CurveShape,
    apply_gain_curve,
    crossover_split,
    make_curve,
    silence,
)


@dataclass
class BlendPlan:
    """Concrete time anchors for the blend (in sample units of the working SR)."""
    a_blend_start: int        # in A's sample timeline
    a_blend_end: int          # in A's sample timeline
    b_blend_start: int        # in B's sample timeline (after stretching)
    blend_len: int            # samples
    swap_offset_in_blend: int # samples from blend start where bass swap happens
    bass_swap_beats: int      # bass crossfade length in beats
    samples_per_beat: int


def _to_stereo(x: np.ndarray) -> np.ndarray:
    if x.ndim == 1:
        return np.stack([x, x], axis=1)
    return x


def render_long_blend_with_bass_swap(
    a: np.ndarray,
    b: np.ndarray,
    sr: int,
    plan: BlendPlan,
    *,
    crossover_hz: float = 150.0,
    slope_db_oct: int = 24,
    a_curve: CurveShape = CurveShape.EASE_OUT,
    b_curve: CurveShape = CurveShape.EASE_IN,
    cut_a_at_swap: bool = False,
    cut_a_beats: int = 1,
    headroom_db: float = -1.0,
) -> np.ndarray:
    """Produce the full mix audio (stereo) given pre-stretched A & B and a BlendPlan.

    The mix layout (in mix time) is:
      [0 .. a_blend_start)               : A alone
      [a_blend_start .. a_blend_end)     : A + B blended with bass swap
      [a_blend_end .. mix_end)           : B alone
    """
    a = _to_stereo(a.astype(np.float32, copy=False))
    b = _to_stereo(b.astype(np.float32, copy=False))

    a_pre = a[: plan.a_blend_start]
    a_blend = a[plan.a_blend_start : plan.a_blend_start + plan.blend_len]
    # B before blend: not used. B in blend: b[b_blend_start : b_blend_start + blend_len].
    b_blend = b[plan.b_blend_start : plan.b_blend_start + plan.blend_len]
    b_post = b[plan.b_blend_start + plan.blend_len :]

    # Pad if blend region runs past end of either source.
    if len(a_blend) < plan.blend_len:
        pad = plan.blend_len - len(a_blend)
        a_blend = np.concatenate([a_blend, silence(pad)], axis=0)
    if len(b_blend) < plan.blend_len:
        pad = plan.blend_len - len(b_blend)
        b_blend = np.concatenate([b_blend, silence(pad)], axis=0)

    # --- crossover split ---
    a_low, a_high = crossover_split(a_blend, sr, crossover_hz, slope_db_oct=slope_db_oct,
                                    zerophase=True)
    b_low, b_high = crossover_split(b_blend, sr, crossover_hz, slope_db_oct=slope_db_oct,
                                    zerophase=True)

    # Compute the bass-swap window first; it's also used by the optional vocal cut.
    swap_len = plan.bass_swap_beats * plan.samples_per_beat
    swap_len = min(swap_len, plan.blend_len)
    swap_start = max(0, plan.swap_offset_in_blend - swap_len // 2)
    swap_end = min(plan.blend_len, swap_start + swap_len)
    swap_len_actual = swap_end - swap_start

    # --- high/mid curves (the long blend) ---
    a_h_curve = make_curve(a_curve, plan.blend_len, start=1.0, end=0.0)
    b_h_curve = make_curve(b_curve, plan.blend_len, start=0.0, end=1.0)

    # Optional: cut A's mid/high band sharply at the swap point so vocals
    # disappear in step with the kick. The cut starts at the bass-swap onset
    # and lasts cut_a_beats; everything past it is silence.
    if cut_a_at_swap:
        cut_len = cut_a_beats * plan.samples_per_beat
        cut_end = min(plan.blend_len, swap_start + cut_len)
        actual = cut_end - swap_start
        if actual > 0:
            v_start = float(a_h_curve[swap_start - 1]) if swap_start > 0 else 1.0
            a_h_curve[swap_start:cut_end] = np.linspace(
                v_start, 0.0, actual, dtype=np.float32
            )
            a_h_curve[cut_end:] = 0.0

    a_high_mixed = apply_gain_curve(a_high, a_h_curve)
    b_high_mixed = apply_gain_curve(b_high, b_h_curve)

    a_low_curve = np.ones(plan.blend_len, dtype=np.float32)
    b_low_curve = np.zeros(plan.blend_len, dtype=np.float32)
    if swap_len_actual > 0:
        fade_out = make_curve(CurveShape.EASE_IN_OUT, swap_len_actual, start=1.0, end=0.0)
        fade_in = make_curve(CurveShape.EASE_IN_OUT, swap_len_actual, start=0.0, end=1.0)
        a_low_curve[swap_start:swap_end] = fade_out
        a_low_curve[swap_end:] = 0.0
        b_low_curve[swap_start:swap_end] = fade_in
        b_low_curve[swap_end:] = 1.0
    a_low_mixed = apply_gain_curve(a_low, a_low_curve)
    b_low_mixed = apply_gain_curve(b_low, b_low_curve)

    blend = a_high_mixed + b_high_mixed + a_low_mixed + b_low_mixed

    # --- assemble the full mix ---
    total = len(a_pre) + plan.blend_len + len(b_post)
    out = silence(total, channels=2)
    out[: len(a_pre)] = a_pre
    out[len(a_pre) : len(a_pre) + plan.blend_len] = blend
    out[len(a_pre) + plan.blend_len :] = b_post[: total - len(a_pre) - plan.blend_len]

    # Apply headroom gain
    gain = 10 ** (headroom_db / 20.0)
    out *= gain

    return out.astype(np.float32, copy=False)


# -------------------------------------------------------------------------------
# fade_gap_in: A fades to silence over fade_out_samples ending at a_exit_sample,
# then a gap of silence, then B enters at its own tempo from b_start_sample.
# No beatmatching, no stretching — purely an A-side exit + cold-cut B-entry.
# -------------------------------------------------------------------------------

def render_fade_gap_in(
    a: np.ndarray,
    b: np.ndarray,
    sr: int,
    *,
    a_exit_sample: int,            # A's music ends at this sample (after fade)
    fade_out_samples: int,         # length of A's fade
    gap_samples: int,              # signed: + silence between A and B; - overlap
    b_start_sample: int = 0,       # where to take B from
    fade_curve: CurveShape = CurveShape.EASE_IN_OUT,
    headroom_db: float = -1.0,
) -> np.ndarray:
    """Render A's fade-out + (gap or overlap) + B's cold entry.

    Layout (mix time):
      A is placed at samples [0, a_exit_sample)
        - full from 0 to (a_exit_sample - fade_out_samples)
        - fading from (a_exit_sample - fade_out_samples) to a_exit_sample
      B starts at mix sample (a_exit_sample + gap_samples)
        - if gap_samples > 0: silence between A's end and B's start
        - if gap_samples == 0: B starts the instant A's fade reaches zero
        - if gap_samples < 0: B starts |gap_samples| before A's exit (overlap;
          they are summed during the overlap region)
    """
    a = _to_stereo(a.astype(np.float32, copy=False))
    b = _to_stereo(b.astype(np.float32, copy=False))

    fade_start = max(0, a_exit_sample - fade_out_samples)
    a_full = a[:a_exit_sample].copy()
    actual_fade_len = a_exit_sample - fade_start
    if actual_fade_len > 0:
        curve = make_curve(fade_curve, actual_fade_len, start=1.0, end=0.0)
        a_full[fade_start:a_exit_sample] = apply_gain_curve(
            a_full[fade_start:a_exit_sample], curve
        )

    b_audio = b[b_start_sample:]
    b_mix_start = a_exit_sample + gap_samples
    if b_mix_start < 0:
        # Overlap larger than the entire A track — shouldn't happen with sane params.
        raise ValueError(f"B would start before mix time 0 (b_mix_start={b_mix_start})")

    total = max(a_exit_sample, b_mix_start + len(b_audio))
    out = silence(total, channels=2)
    out[:a_exit_sample] = a_full
    b_end = min(total, b_mix_start + len(b_audio))
    out[b_mix_start:b_end] += b_audio[: b_end - b_mix_start]

    out = out * (10 ** (headroom_db / 20.0))
    return out.astype(np.float32, copy=False)


# -------------------------------------------------------------------------------
# phrase_teaser_into_b: layer B's vocal phrase over A's ending while A fades,
# then B (full) enters from its own start. The phrase content comes from B's
# vocals stem; it acts as a teaser, then fades out as B settles in.
# -------------------------------------------------------------------------------
