"""TransitionProcessor — assembler-side processor dispatch.

Handles templates that require DSP beyond simple LPF/HPF crossfades.
The assembler calls render_a_overlap() for the outgoing (A-side) segment of
a transition; the B-side (HPF + gain curve) is already handled by the
assembler's standard crossfade logic using recipe.b_hpf_curve_hz /
recipe.b_gain_curve.

Adding a new template
---------------------
1. Add its name to PROCESSOR_TEMPLATES.
2. Implement `_render_<template>(self, a, recipe, sr) -> np.ndarray`.
3. Add a dispatch branch in render_a_overlap().

The method receives a_overlap (already trimmed to xfade_n samples) and must
return an ndarray of identical shape ready to be written into the output buffer.
The assembler handles LUFS normalisation (Pass 1) and energy arc (Pass 3) —
do NOT apply a master limiter inside these methods.
"""
from __future__ import annotations

import numpy as np

from .dsp.effects import chorus_blend, pink_noise, reverb_wet, ring_mod, saturate

PROCESSOR_TEMPLATES: frozenset[str] = frozenset({
    "vocal_texture_approach",
    "freeform_transition",
    "custom_freeform",
})


class TransitionProcessor:
    """Stateless dispatcher for assembler-integrated transition rendering."""

    def needs_processor(self, recipe: dict) -> bool:
        """Return True if this recipe's template requires processor rendering."""
        return recipe.get("template") in PROCESSOR_TEMPLATES

    def render_a_overlap(
        self,
        a_overlap: np.ndarray,
        recipe: dict,
        sr: int,
    ) -> np.ndarray:
        """Render the A-side of a transition overlap segment.

        Args:
            a_overlap: Raw A audio for the xfade window, shape (xfade_n, 2),
                       already LUFS-normalised by the assembler.
            recipe:    The recipe dict (recipe key contents, not the full JSON).
            sr:        Sample rate.

        Returns:
            Processed A segment, same shape as a_overlap.
        """
        template = recipe.get("template")
        if template == "vocal_texture_approach":
            return self._render_vocal_texture_approach(a_overlap, recipe, sr)
        if template in ("freeform_transition", "custom_freeform"):
            return self._render_freeform(a_overlap, recipe, sr)
        raise ValueError(
            f"TransitionProcessor has no renderer for template '{template}'. "
            f"Registered templates: {sorted(PROCESSOR_TEMPLATES)}"
        )

    # ------------------------------------------------------------------
    # freeform_transition / custom_freeform
    # ------------------------------------------------------------------

    def _render_freeform(
        self,
        a: np.ndarray,
        recipe: dict,
        sr: int,
    ) -> np.ndarray:
        """A-side processing for freeform/custom_freeform recipes.

        Applies texturize (LPF sweep + reverb wash) when recipe.texturize is
        present, otherwise applies a_lpf_curve_hz / a_hpf_curve_hz. Then
        multiplies by a_gain_curve.

        Note: a_gain_db is intentionally NOT applied here — the assembler
        has already LUFS-normalised the source track in Pass 1.
        """
        from dj_mix.rendering.dsp import piecewise_cutoff, piecewise_gain_curve, time_varying_filter  # noqa: PLC0415

        from .dsp.effects import texturize  # noqa: PLC0415

        n = a.shape[0]
        tex = recipe.get("texturize")
        if tex:
            a_proc = texturize(
                a,
                sr,
                lpf_start_hz=float(tex.get("lpf_start_hz", 22000.0)),
                lpf_end_hz=float(tex.get("lpf_end_hz", 2000.0)),
                reverb_wet_curve=tuple(tex.get("reverb_wet_curve", (0.0, 0.6))),
                room_size=float(tex.get("room_size", 0.85)),
                damping=float(tex.get("damping", 0.4)),
            )
            post_db = float(tex.get("post_gain_db", 0.0))
            if post_db != 0.0:
                from .dsp.effects import _db_to_lin  # noqa: PLC0415
                a_proc = (a_proc * _db_to_lin(post_db)).astype(np.float32)
        else:
            a_proc = a
            lpf = recipe.get("a_lpf_curve_hz")
            hpf = recipe.get("a_hpf_curve_hz")
            if lpf:
                a_proc = time_varying_filter(a_proc, sr, "lowpass", piecewise_cutoff(lpf))
            if hpf:
                a_proc = time_varying_filter(a_proc, sr, "highpass", piecewise_cutoff(hpf))

        a_gain_bp = recipe.get("a_gain_curve")
        if a_gain_bp:
            a_proc = (a_proc * piecewise_gain_curve(n, a_gain_bp)[:, None]).astype(np.float32)

        return a_proc

    # ------------------------------------------------------------------
    # vocal_texture_approach
    # ------------------------------------------------------------------

    def _render_vocal_texture_approach(
        self,
        a: np.ndarray,
        recipe: dict,
        sr: int,
    ) -> np.ndarray:
        """Dry + ring/chorus + noise + reverb layer stack for A."""
        from dj_mix.rendering.dsp import piecewise_cutoff, piecewise_gain_curve, time_varying_filter  # noqa: PLC0415

        n = a.shape[0]

        def env(key: str, default: list) -> np.ndarray:
            return piecewise_gain_curve(n, recipe.get(key) or default)

        # ── dry layer ────────────────────────────────────────────────
        a_dry = a * env("dry_a_gain_curve", [[0, 1], [1, 0]])[:, None]

        # ring modulation
        ring_hz = recipe.get("ring_mod_hz")
        if ring_hz:
            depth_curve = recipe.get("ring_mod_depth_curve")
            depth_env = (
                piecewise_gain_curve(n, depth_curve)
                if depth_curve
                else np.full(n, float(recipe.get("ring_mod_depth", 0.5)), dtype=np.float32)
            )
            a_dry = ring_mod(a_dry, sr, float(ring_hz), depth=depth_env)

        # chorus
        chorus_mix_curve = recipe.get("chorus_mix_curve")
        chorus_mix_flat = float(recipe.get("chorus_mix", 0.0))
        if chorus_mix_curve or chorus_mix_flat > 0.0:
            mix_env = (
                piecewise_gain_curve(n, chorus_mix_curve)
                if chorus_mix_curve
                else np.full(n, chorus_mix_flat, dtype=np.float32)
            )
            a_dry = chorus_blend(
                a_dry, sr, mix_env,
                rate_hz=float(recipe.get("chorus_rate_hz", 0.4)),
                depth=float(recipe.get("chorus_depth", 0.35)),
                centre_delay_ms=float(recipe.get("chorus_centre_delay_ms", 8.0)),
                feedback=float(recipe.get("chorus_feedback", 0.1)),
            )

        # dry saturation
        dry_drive_db = float(recipe.get("dry_a_drive_db", 0.0))
        if dry_drive_db > 0.0:
            sat = saturate(a_dry, dry_drive_db)
            drive_curve = recipe.get("dry_a_drive_curve")
            if drive_curve:
                blend = piecewise_gain_curve(n, drive_curve)[:, None]
                a_dry = a_dry * (1.0 - blend) + sat * blend
            else:
                a_dry = sat

        # ── noise layer ──────────────────────────────────────────────
        noise_curve = recipe.get("noise_gain_curve") or []
        if noise_curve:
            color = recipe.get("noise_color", "pink")
            raw = (
                pink_noise(n)
                if color != "white"
                else np.random.default_rng(42).standard_normal((n, 2)).astype(np.float32)
            )
            if recipe.get("noise_follow_vocal", False):
                smooth_n = int(sr * 0.025)
                mono_rms = np.sqrt((a ** 2).mean(axis=1))
                cs = np.concatenate([[0.0], np.cumsum(mono_rms)])
                half = smooth_n // 2
                lo = np.maximum(0, np.arange(n) - half)
                hi = np.minimum(n, np.arange(n) + half + 1)
                rms_env = ((cs[hi] - cs[lo]) / (hi - lo)).astype(np.float32)
                rms_env = rms_env / (rms_env.max() + 1e-8)
                floor = float(recipe.get("noise_follow_vocal_floor", 0.0))
                rms_env = np.maximum(rms_env, floor)
                raw = raw * rms_env[:, None]
            a_noise = raw * piecewise_gain_curve(n, noise_curve)[:, None]
        else:
            a_noise = np.zeros_like(a)

        # ── reverb layer ─────────────────────────────────────────────
        a_rev = reverb_wet(
            a, sr,
            room_size=float(recipe.get("reverb_room_size", 0.92)),
            damping=float(recipe.get("reverb_damping", 0.25)),
            width=float(recipe.get("reverb_width", 1.0)),
        )

        rev_lpf = recipe.get("reverb_lpf_hz")
        rev_hpf = recipe.get("reverb_hpf_hz")
        if rev_lpf:
            cutoff_fn = piecewise_cutoff([[0, float(rev_lpf)], [1, float(rev_lpf)]])
            a_rev = time_varying_filter(a_rev, sr, "lowpass", cutoff_fn)
        if rev_hpf:
            cutoff_fn = piecewise_cutoff([[0, float(rev_hpf)], [1, float(rev_hpf)]])
            a_rev = time_varying_filter(a_rev, sr, "highpass", cutoff_fn)

        rev_drive_db = float(recipe.get("reverb_drive_db", 0.0))
        if rev_drive_db > 0.0:
            a_rev = saturate(a_rev, rev_drive_db)

        rev_curve = recipe.get(
            "reverb_gain_curve",
            [[0, 0], [0.25, 0], [0.6, 0.7], [0.85, 0.5], [1, 0]],
        )
        a_rev_layer = a_rev * piecewise_gain_curve(n, rev_curve)[:, None]  # type: ignore[name-defined]

        return (a_dry + a_noise + a_rev_layer).astype(np.float32)
