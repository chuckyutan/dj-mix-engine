#!/usr/bin/env python3
"""Generic JSON-driven overlay renderer: base mix + overlay-spec → layered raw FLAC.

Reusable across mixes. Where assemble_mix.py / assemble_beatmatch.py build the
*base* (the main track chain), this tool paints atmospheric LAYERS on top of a
finished base — the "lay textures throughout the mix" pass. All musical decisions
live in a JSON overlay-spec, so a new mix needs no bespoke Python.

Three layer roles (all optional lists in the spec):
  - "beds"     : drones that run *continuously* under a region, key-matched. The
                 source is auto-tiled (equal-power crossfades) to fill [start_s,end_s].
  - "textures" : short grain / percussion / dub points placed at start_s for duration_s.
  - "colors"   : section colour, same placement model as textures.

Per-layer processing (permitted ops only — scalar gain, EQ/filter, fades, LFO gain;
NO compressor/limiter/AGC):
  track          source filename under projects/<project>/tracks/used/
  start_s        output placement (seconds)
  end_s          (beds) region end; tiling fills start_s..end_s
  duration_s     (textures/colors) excerpt length
  source_start_s offset into the source file
  gain_db        scalar gain (the "strength curve" knob)
  hpf_hz         static high-pass (sit above the kick / de-emphasise pitch)   [opt]
  lpf_sweep      [start_hz, end_hz] slow low-pass "breathing" over the segment [opt]
  autopan        [rate_hz, depth]   slow equal-power L/R drift                 [opt]
  tremolo        {rate_start_hz, depth_start, ...} amplitude LFO               [opt]
  tile_xfade_s   (beds) crossfade between repeats (default 8)                  [opt]
  fade           [fade_in_s, fade_out_s] segment edge fades                    [opt]
  energy_follow  {min_db, max_db, smoothing_s|attack_s/release_s} — REPLACES         [opt]
                 gain_db with a gain curve derived from the HOST MIX's own loudness
                 under this layer's placement window: quiet host moments -> min_db,
                 loud/energetic host moments -> max_db (percentile-normalised).
                 Prefer attack_s/release_s (asymmetric envelope follower, fast rise/
                 slow fall) over smoothing_s — a symmetric moving average flinches
                 at every brief dip/near-silence in the host instead of tracking the
                 song's actual build/climax/release arc.
  beat_lock      {arc_spec, host_track?} — for BEDS only. Instead of a flat
                 crossfaded tile, the bed's own downbeats are rubberband-warped
                 onto the mix's ACTUAL beat grid (rebuilt from the given arc-spec
                 + its tracks' analysis JSONs — no audio decoding needed for the
                 grid itself), re-locking every time the source loops. Keeps a
                 rhythmic overlay (a real track with its own kick, used as texture)
                 phase-locked to the main mix throughout — not just tempo-matched
                 on average, which drifts out of phase over a multi-minute
                 placement. Omit `host_track` to lock onto the shared beatmatched-
                 body master grid (for a bed placed over that section); set
                 `host_track` to a specific track's exact `"file"` value from the
                 arc-spec to lock onto ITS OWN native grid instead — required when
                 the bed sits over a blend/native-tempo track (one that plays
                 before the beatmatched grid even starts), where no master grid
                 exists yet.
  kick_pulse     {lo_hz, hi_hz, decay_s, grain_s, gain_db, subdiv} — for
                 beat_lock BEDS only. The source material's own low-end pulse
                 may decay almost instantly (no real sustain), but still needs
                 to read as a rhythmic hit synced to the mix - this extracts a
                 short grain (grain_s) of the bed's low band right at each grid
                 downbeat (guaranteed sync, since the grid IS the mix's real
                 beat grid), freezes/loops that grain under an exponential
                 decay (decay_s) to manufacture an artificial sustain, and
                 mixes it back in at gain_db. `subdiv` adds extra evenly-spaced
                 hits per bar (e.g. 4 = one per beat, not just the downbeat).
  note           free text (kept in the output manifest)

Top-level spec key "base_ducks" (list, applied once before any beds): a static
EQ dip on the BASE mix itself over a fixed time window - {"id", "start_s",
"end_s", "lo_hz", "hi_hz", "cut_db", "fade_s"}. Use when an overlay needs to
occupy a band the host's own kick/pulse already fills and boosting the overlay
further would just mean both compete in the same space - carve room out of the
host there instead. Still a fixed scalar gain over a fixed window (not a
sidechain/compressor keyed off transients), so it stays within the no-dynamics
rule.

Movement helpers come from dj_mix.rendering.dsp (time_varying_filter, autopan,
apply_tremolo) so they stay canonical and shared.

Run:
    dj-mix overlays \
        --project '<Project>' \
        --spec    'projects/<Project>/recipes/overlays/<mix>_overlays.json' \
        --base    'projects/<Project>/renders/candidates/active/<mix>_base_raw.flac' \
        --output  'projects/<Project>/renders/candidates/active/<mix>_overlay_raw.flac'

(--base / --output fall back to the spec's "base" / "output" fields.) A level
report (added-vs-base dB per layer) is written next to the output under
checks/<output-stem>/diagnostics/overlay_level_report.json.
"""
from __future__ import annotations

import argparse
import datetime
import gc
import json
from pathlib import Path

import numpy as np

from dj_mix.paths import ROOT, log_choice
from dj_mix.rendering.beatgrid import (
    compute_master_abs_downbeats,
    compute_morph_abs_downbeats,
    compute_track_abs_downbeats,
    regular_grid,
    timewarp_to_grid,
)
from dj_mix.rendering.dsp import (
    CurveShape,
    apply_gain_curve,
    apply_tremolo,
    autopan,
    biquad_filter,
    crossover_split,
    db_to_lin,
    feedback_delay,
    make_curve,
    piecewise_cutoff,
    time_varying_filter,
)
from dj_mix.rendering.io import load_audio, save_audio
from dj_mix.rendering.warp_cache import (
    load_cached_warp,
    save_cached_warp,
    warp_cache_key,
)

SR = 44100


def _edge_fades(seg: np.ndarray, fin_s: float, fout_s: float) -> np.ndarray:
    n = seg.shape[0]
    curve = np.ones(n, dtype=np.float32)
    fi, fo = min(int(fin_s * SR), n), min(int(fout_s * SR), n)
    if fi > 0:
        curve[:fi] *= make_curve(CurveShape.EASE_IN_OUT, fi, 0.0, 1.0)
    if fo > 0:
        curve[-fo:] *= make_curve(CurveShape.EASE_IN_OUT, fo, 1.0, 0.0)
    return apply_gain_curve(seg, curve)


def _apply_base_duck(mix: np.ndarray, duck: dict, sr: int) -> None:
    """Cut a frequency band of the BASE mix itself within [start_s, end_s], in
    place. A static (non-dynamic) EQ dip - a fixed scalar gain on one band for
    a fixed time window, not a sidechain/compressor - so it stays within the
    no-dynamics rule. Use this instead of boosting an overlay past the point
    where it clashes with the host's own kick: carve out room in the host
    where the overlay needs it, rather than fighting for the same band twice.

    Spec: {"start_s", "end_s", "lo_hz", "hi_hz", "cut_db", "fade_s"} or
    {"fade_in_s", "fade_out_s"} instead of a symmetric "fade_s" - e.g. a long
    fade_in_s spanning the whole window with fade_out_s=0 makes the cut ramp
    in gradually and then hold, for a slow handoff from the host's own kick to
    an overlay's kick rather than a hard switch at start_s. The band
    [lo_hz, hi_hz] is attenuated by cut_db (negative = quieter).
    """
    s0 = int(float(duck["start_s"]) * sr)
    s1 = int(float(duck["end_s"]) * sr)
    s0, s1 = max(s0, 0), min(s1, mix.shape[0])
    if s1 <= s0:
        return
    seg = mix[s0:s1]
    lo_hz = float(duck.get("lo_hz", 20.0))
    hi_hz = float(duck.get("hi_hz", 200.0))
    band = biquad_filter(seg, sr, btype="highpass", cutoff_hz=lo_hz,
                         slope_db_oct=24, zerophase=True)
    band = biquad_filter(band, sr, btype="lowpass", cutoff_hz=hi_hz,
                         slope_db_oct=24, zerophase=True)
    cut_lin = db_to_lin(float(duck.get("cut_db", -6.0)))
    delta = band * (cut_lin - 1.0)
    fade_s = float(duck.get("fade_s", 4.0))
    fin_s = float(duck.get("fade_in_s", fade_s))
    fout_s = float(duck.get("fade_out_s", fade_s))
    delta = _edge_fades(delta, fin_s, fout_s)
    seg += delta


def _apply_base_texture(mix: np.ndarray, tex: dict, sr: int) -> None:
    """Re-texture a frequency band of the BASE mix itself within [start_s,
    end_s], in place - NOT a level cut like `_apply_base_duck`, but a fixed
    waveshaper (tanh soft-clip) + extra lowpass applied to the band, so a
    host's kick loses its hard transient/edge and gains a warmer, hazier
    grain instead of just getting quieter or removed outright. The curve is a
    static per-sample nonlinearity (no threshold/attack/release), so this
    stays within the no-dynamics rule same as `_apply_base_duck`.

    Spec: {"start_s", "end_s", "lo_hz", "hi_hz", "drive_db", "soften_hz",
    "gain_db", "fade_s"} or {"fade_in_s", "fade_out_s"}. `drive_db` sets how
    hard the band is driven into the tanh curve before makeup gain (higher =
    grittier/hazier); `soften_hz` is an extra lowpass applied to the band
    before the drive stage to dull the attack's click; `gain_db` re-levels
    the processed band before it replaces the original (negative = quieter
    than the original kick, to sit further under an overlay)."""
    s0 = int(float(tex["start_s"]) * sr)
    s1 = int(float(tex["end_s"]) * sr)
    s0, s1 = max(s0, 0), min(s1, mix.shape[0])
    if s1 <= s0:
        return
    seg = mix[s0:s1]
    lo_hz = float(tex.get("lo_hz", 20.0))
    hi_hz = float(tex.get("hi_hz", 200.0))
    band = biquad_filter(seg, sr, btype="highpass", cutoff_hz=lo_hz,
                         slope_db_oct=24, zerophase=True)
    band = biquad_filter(band, sr, btype="lowpass", cutoff_hz=hi_hz,
                         slope_db_oct=24, zerophase=True)
    soften_hz = tex.get("soften_hz")
    if soften_hz:
        band = biquad_filter(band, sr, btype="lowpass", cutoff_hz=float(soften_hz),
                             slope_db_oct=12, zerophase=True)
    drive_lin = db_to_lin(float(tex.get("drive_db", 12.0)))
    peak = float(np.max(np.abs(band))) + 1e-9
    shaped = np.tanh(band * drive_lin / peak) * peak  # fixed curve, unity-ish peak
    shaped *= db_to_lin(float(tex.get("gain_db", 0.0)))
    delta = shaped - band
    fade_s = float(tex.get("fade_s", 4.0))
    fin_s = float(tex.get("fade_in_s", fade_s))
    fout_s = float(tex.get("fade_out_s", fade_s))
    delta = _edge_fades(delta, fin_s, fout_s)
    seg += delta


def _tile_to(excerpt: np.ndarray, length_n: int, xfade_s: float) -> np.ndarray:
    if excerpt.shape[0] >= length_n:
        return excerpt[:length_n].copy()
    xf = min(int(xfade_s * SR), excerpt.shape[0] // 2)
    t = np.linspace(0.0, np.pi / 2, xf, dtype=np.float32)
    fout, fin = (np.cos(t) ** 2)[:, None], (np.sin(t) ** 2)[:, None]
    out = excerpt.copy()
    while out.shape[0] < length_n:
        nxt = excerpt
        head = out[-xf:] * fout + nxt[:xf] * fin
        out = np.concatenate([out[:-xf], head, nxt[xf:]], axis=0)
    return out[:length_n].copy()


def _common_fx(seg: np.ndarray, layer: dict) -> np.ndarray:
    if layer.get("hpf_hz"):
        # steeper slope (default 48dB/oct, up from 24) so a low cutoff can sit
        # close to a host's kick fundamental without still leaking meaningful
        # energy into the kick's body/punch region just above it - keeps the
        # kick from reading as blurred/smeared under an overlay.
        seg = biquad_filter(seg, SR, btype="highpass",
                            cutoff_hz=float(layer["hpf_hz"]),
                            slope_db_oct=int(layer.get("hpf_slope_db_oct", 48)),
                            zerophase=False)
    if layer.get("lpf_sweep"):
        a, b = layer["lpf_sweep"]
        seg = time_varying_filter(seg, SR, "lowpass",
                                  piecewise_cutoff([[0.0, float(a)], [1.0, float(b)]]))
    if layer.get("presence_boost"):
        # high-shelf boost (crossover split + extra gain on the high side,
        # recombined) - brings forward a track's upper texture/detail
        # (crackle, grain, transient character) WITHOUT touching the low end,
        # for material where hpf_hz can't be used (e.g. a bass-driven layer)
        # but its own fine detail is still getting buried under the host.
        # Spec: {"split_hz", "boost_db"}. `boost_db` is either a fixed number
        # or a [start_db, end_db] pair that ramps linearly over the bed's own
        # duration - e.g. taper it off as the SOURCE's own natural arc gets
        # louder on its own and no longer needs the lift. Fixed curve, no
        # dynamics (the ramp is time-based, not audio-reactive).
        pb = layer["presence_boost"]
        low, high = crossover_split(seg, SR, float(pb.get("split_hz", 2000.0)),
                                    slope_db_oct=12, zerophase=False)
        boost_db = pb.get("boost_db", 6.0)
        if isinstance(boost_db, (list, tuple)):
            b0, b1 = float(boost_db[0]), float(boost_db[1])
            boost_lin = db_to_lin(b0) + (db_to_lin(b1) - db_to_lin(b0)) * \
                       np.linspace(0.0, 1.0, seg.shape[0], dtype=np.float32)
            seg = low + high * boost_lin[:, None]
        else:
            seg = low + high * db_to_lin(float(boost_db))
    if layer.get("autopan"):
        rate, depth = layer["autopan"]
        seg = autopan(seg, SR, float(rate), float(depth))
    if layer.get("tremolo"):
        seg = apply_tremolo(seg, SR, layer["tremolo"])
    if layer.get("reverb"):
        # poor-man's reverb: a short, dark, moderately-fed-back delay applied
        # to the WHOLE bed (not just a single duplicate like `double`) - many
        # closely-spaced decaying repeats smear into a wash/tail rather than
        # reading as a distinct echo. Fixed feedback_delay params, no
        # dynamics. Spec: {"delay_ms", "feedback", "wet_db", "high_cut_hz",
        # "low_cut_hz"}.
        rv = layer["reverb"]
        seg = feedback_delay(seg, SR, float(rv.get("delay_ms", 90.0)) / 1000.0,
                             feedback=float(rv.get("feedback", 0.45)),
                             wet_db=float(rv.get("wet_db", -10.0)),
                             high_cut_hz=float(rv.get("high_cut_hz", 5000.0)),
                             low_cut_hz=float(rv.get("low_cut_hz", 100.0)))
    if layer.get("double"):
        # literal second copy of this bed's own (already-processed) audio,
        # shifted later by delay_ms and turned down (gain_db) so it reads as
        # a distinct trailing voice, not just a comb-filtered thickening of
        # the first one - then an echo tail (feedback_delay) is applied to
        # ONLY that trailing copy so it recedes/decays into the mix instead
        # of stopping dead, while the lead copy stays completely dry. Fixed
        # delay/gain/echo params throughout, no dynamics. Spec: {"delay_ms",
        # "gain_db", "echo_delay_ms", "echo_feedback", "echo_wet_db",
        # "high_cut_hz", "low_cut_hz"}.
        dbl = layer["double"]
        delay_n = int(float(dbl.get("delay_ms", 60.0)) / 1000.0 * SR)
        trailing = np.zeros_like(seg)
        if delay_n < seg.shape[0]:
            trailing[delay_n:] = seg[:seg.shape[0] - delay_n]
        trailing = trailing * db_to_lin(float(dbl.get("gain_db", -6.0)))
        trailing = feedback_delay(trailing, SR,
                                  float(dbl.get("echo_delay_ms", 260.0)) / 1000.0,
                                  feedback=float(dbl.get("echo_feedback", 0.35)),
                                  wet_db=float(dbl.get("echo_wet_db", -8.0)),
                                  high_cut_hz=float(dbl.get("high_cut_hz", 6000.0)),
                                  low_cut_hz=float(dbl.get("low_cut_hz", 80.0)))
        seg = seg + trailing
    return seg


def _asymmetric_follow(x: np.ndarray, attack_w: int, release_w: int) -> np.ndarray:
    """Envelope follower with independent attack/release time constants (in blocks).
    Rises toward a new higher value quickly (attack_w), falls back down slowly
    (release_w) — tracks a song's built-up arc instead of flinching at a brief dip."""
    a = 1.0 - np.exp(-1.0 / max(attack_w, 1))
    r = 1.0 - np.exp(-1.0 / max(release_w, 1))
    out = np.empty_like(x)
    out[0] = x[0]
    for i in range(1, len(x)):
        coeff = a if x[i] > out[i - 1] else r
        out[i] = out[i - 1] + coeff * (x[i] - out[i - 1])
    return out


def _energy_gain_curve(host_seg: np.ndarray, n: int, min_db: float, max_db: float,
                       smoothing_s: float = 4.0, attack_s: float | None = None,
                       release_s: float | None = None, invert: bool = False,
                       invert_last_s: float = 0.0, invert_blend_s: float = 3.0) -> np.ndarray:
    """Per-sample linear gain curve tracking the HOST mix's own musical ARC under a
    layer's placement window: quiet/building moments -> min_db, the track's own
    energetic highlights -> max_db. host_seg is the pristine base mix audio for
    exactly this window (may be shorter than n if it runs past the mix end).

    With attack_s/release_s given, uses an asymmetric envelope follower (fast rise,
    slow fall) instead of flat symmetric smoothing — this tracks a song's build-up/
    climax/release shape rather than reacting to every brief dip or momentary near-
    silence (a real breakdown gap shouldn't yank the layer down and back up with it;
    the layer should ride through on its last well-established level)."""
    hop = max(1, int(0.5 * SR))
    m = host_seg.shape[0]
    if m < hop * 4:
        return np.full(n, db_to_lin((min_db + max_db) / 2.0), dtype=np.float32)
    nblk = m // hop
    rms = np.array([np.sqrt(np.mean(host_seg[i * hop:(i + 1) * hop].mean(axis=1) ** 2) + 1e-12)
                    for i in range(nblk)])
    db = 20.0 * np.log10(rms + 1e-12)
    if attack_s is not None or release_s is not None:
        attack_w = max(1, int((attack_s if attack_s is not None else 1.0) / 0.5))
        release_w = max(1, int((release_s if release_s is not None else 12.0) / 0.5))
        db = _asymmetric_follow(db, attack_w, release_w)
    else:
        w = max(1, int(smoothing_s / 0.5))
        if w > 1:
            db = np.convolve(db, np.ones(w) / w, mode="same")
    lo, hi = np.percentile(db, 10), np.percentile(db, 90)
    norm = np.clip((db - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    norm_inv = 1.0 - norm
    if invert_last_s > 0.0:
        # blend from the normal mapping into the INVERTED mapping over just the
        # tail of the bed's own window - e.g. ride the host's highlights for
        # most of the bed, then flip to receding-as-host-swells right at a
        # handoff so the layer visibly steps out of the way at the join,
        # without needing two separate beds. block_t is in samples (block-rate).
        block_t = (np.arange(nblk) + 0.5) * hop
        tail_start = n - invert_last_s * SR
        blend_n = max(invert_blend_s * SR, 1e-6)
        mix = np.clip((block_t - tail_start) / blend_n, 0.0, 1.0)
        if invert:
            mix = 1.0 - mix  # already-inverted base curve blends BACK to normal at the tail
        norm = norm * (1.0 - mix) + norm_inv * mix
    elif invert:
        # host QUIET -> max_db, host LOUD -> min_db: for a layer meant to fill
        # in a host's own dip/breakdown rather than ride its highlights.
        norm = norm_inv
    curve_db = min_db + norm * (max_db - min_db)
    # resample block-rate curve to per-sample length n
    block_centers = (np.arange(nblk) + 0.5) * hop
    sample_pos = np.arange(n)
    curve_db_persample = np.interp(sample_pos, block_centers, curve_db,
                                   left=curve_db[0], right=curve_db[-1])
    return (10.0 ** (curve_db_persample / 20.0)).astype(np.float32)


def _apply_gain(seg: np.ndarray, layer: dict, base: np.ndarray | None,
                start_sample: int) -> np.ndarray:
    ef = layer.get("energy_follow")
    if ef and base is not None:
        s, e = start_sample, min(start_sample + seg.shape[0], base.shape[0])
        host = base[s:e]
        curve = _energy_gain_curve(host, seg.shape[0], float(ef.get("min_db", -10.0)),
                                   float(ef.get("max_db", 0.0)),
                                   float(ef.get("smoothing_s", 4.0)),
                                   ef.get("attack_s"), ef.get("release_s"),
                                   bool(ef.get("invert", False)),
                                   float(ef.get("invert_last_s", 0.0)),
                                   float(ef.get("invert_blend_s", 3.0)))
        return (seg * curve[:, None]).astype(np.float32)
    return (seg * db_to_lin(float(layer["gain_db"]))).astype(np.float32)


def _apply_notch(seg: np.ndarray, layer: dict, start_sample: int) -> np.ndarray:
    """Carve a short, fixed dip into this bed's own gain at one or more
    specific absolute mix times - for the case where energy_follow (esp.
    `invert`) generally does the opposite of what's wanted at one particular
    moment (e.g. the host has a real structural dip and this bed should duck
    WITH it there, even though it's normally inverted to swell into the
    host's quiet spots). A fixed Gaussian-shaped gain notch, applied after
    energy_follow - no dynamics, just a scripted one-off dip at a known time.

    Spec (bed-level, list): [{"at_s", "depth_db", "width_s"}, ...]. `at_s` is
    absolute mix time, `depth_db` how far it dips (negative), `width_s` the
    notch's standard deviation (bigger = broader/gentler dip). For an
    asymmetric shape (e.g. snap out instantly right at a drop, then ease back
    in slowly over the following stretch), give `width_in_s` (stdev BEFORE
    at_s) and `width_out_s` (stdev AFTER at_s) instead of a single `width_s` -
    a small width_in_s + large width_out_s reads as "gone at the drop, fades
    back in gradually", not a symmetric dip."""
    notches = layer.get("notch")
    if not notches:
        return seg
    if isinstance(notches, dict):
        notches = [notches]
    n = seg.shape[0]
    t = (np.arange(n) + start_sample) / SR
    curve = np.ones(n, dtype=np.float32)
    for nt in notches:
        at_s = float(nt["at_s"])
        depth_lin = db_to_lin(float(nt.get("depth_db", -12.0)))
        if "width_in_s" in nt or "width_out_s" in nt:
            w_in = float(nt.get("width_in_s", nt.get("width_s", 4.0)))
            w_out = float(nt.get("width_out_s", nt.get("width_s", 4.0)))
            width_s = np.where(t < at_s, max(w_in, 1e-6), max(w_out, 1e-6))
        else:
            width_s = max(float(nt.get("width_s", 4.0)), 1e-6)
        gauss = np.exp(-0.5 * ((t - at_s) / width_s) ** 2)
        curve *= (1.0 - gauss * (1.0 - depth_lin))
    return (seg * curve[:, None]).astype(np.float32)


def _looped_native_audio(loop_chunk: np.ndarray, reps: int, seam_n: int) -> np.ndarray:
    """Repeat a bar-aligned native-tempo chunk `reps` times with a short equal-power
    crossfade at each seam (click-safety for a hard loop at a downbeat transient)."""
    if reps <= 1:
        return loop_chunk.copy()
    seam_n = min(seam_n, loop_chunk.shape[0] // 4)
    if seam_n <= 0:
        return np.concatenate([loop_chunk] * reps, axis=0)
    t = np.linspace(0.0, np.pi / 2, seam_n, dtype=np.float32)
    fout, fin = (np.cos(t) ** 2)[:, None], (np.sin(t) ** 2)[:, None]
    out = loop_chunk.copy()
    for _ in range(reps - 1):
        head = out[-seam_n:] * fout + loop_chunk[:seam_n] * fin
        out = np.concatenate([out[:-seam_n], head, loop_chunk[seam_n:]], axis=0)
    return out


def _apply_kick_pulse(warped: np.ndarray, target_abs: np.ndarray, kp: dict) -> np.ndarray:
    """Extract this bed's low-band transient at each grid downbeat, freeze/loop
    a short grain of it under an exponential decay to manufacture an artificial
    sustain — a rhythmic "pulse" that's guaranteed to land exactly on the mix's
    beat grid (since `target_abs` IS that grid) even if the source material's
    own kick decays almost instantly on its own. Returns ONLY the synthesized
    pulse track (not warped+pulse) - the caller adds it in AFTER any hpf_hz on
    the bed, so a hpf meant to silence the bed's own natural low end doesn't
    also eat the synthesized pulse it's paired with (see `silent_until_s`).

    Spec (bed-level, under beat_lock beds only): {"lo_hz", "hi_hz", "decay_s",
    "grain_s", "gain_db", "subdiv", "snap", "punch_ms", "punch_gain_db",
    "punch_hz", "silent_until_s", "fade_in_s"}. `subdiv` repeats the pulse
    `subdiv` times per bar (e.g. 4 for a pulse on every beat, not just the
    downbeat). `snap`/`punch_*` add attack punch (see below) on top of the
    base sustained body - raise these when the grain-loop alone reads as a
    soft wash rather than a hit. `silent_until_s`/`fade_in_s` (both relative to
    this bed's own start_s) mute all hits before silent_until_s and then ramp
    per-hit gain from 0 to 1 over the following fade_in_s - pairs with a
    matching base_ducks fade-in so the mix crossfades from the HOST's own kick
    to this synthesized one over that same window, instead of an instant swap."""
    lo_hz = float(kp.get("lo_hz", 30.0))
    hi_hz = float(kp.get("hi_hz", 150.0))
    decay_s = float(kp.get("decay_s", 0.35))
    grain_s = float(kp.get("grain_s", 0.08))
    gain_lin = db_to_lin(float(kp.get("gain_db", 6.0)))
    subdiv = max(int(kp.get("subdiv", 1)), 1)
    silent_until_s = float(kp.get("silent_until_s", 0.0))
    fade_in_s = float(kp.get("fade_in_s", 0.0))
    # snap: 0 = pure slow decay (soft/washy), 1 = mostly fast decay (short, punchy
    # body). Blends two exponentials instead of one, so the hit snaps down fast
    # at first then still leaves an audible sustained tail.
    snap = float(np.clip(kp.get("snap", 0.5), 0.0, 1.0))
    punch_ms = float(kp.get("punch_ms", 15.0))
    punch_gain_lin = db_to_lin(float(kp.get("punch_gain_db", 8.0)))
    punch_lo, punch_hi = kp.get("punch_hz", [250.0, 2500.0])
    # search_s: if the source material's own phase doesn't line up with the
    # host grid (the whole reason this bed needs beat_lock in the first
    # place), grabbing the grain from EXACTLY the grid sample often lands on
    # a quiet moment between the source's own real hits. Instead search a
    # window around each grid time for the source's own loudest transient and
    # pull the grain from there - still PLACED on the grid time, just SOURCED
    # from wherever the real hit actually is nearby. 0 disables (old behavior).
    search_n = int(float(kp.get("search_s", 0.0)) * SR)

    band = biquad_filter(warped, SR, btype="highpass", cutoff_hz=lo_hz,
                         slope_db_oct=24, zerophase=True)
    band = biquad_filter(band, SR, btype="lowpass", cutoff_hz=hi_hz,
                         slope_db_oct=24, zerophase=True)
    # separate mid/high band for the attack "click" - a kick's punch reads as a
    # brief broadband transient riding on top of the low-end body, not just a
    # louder low end; without it a boosted low band alone sounds like a soft thud.
    click_band = biquad_filter(warped, SR, btype="highpass", cutoff_hz=float(punch_lo),
                               slope_db_oct=24, zerophase=True)
    click_band = biquad_filter(click_band, SR, btype="lowpass", cutoff_hz=float(punch_hi),
                               slope_db_oct=24, zerophase=True)

    hits = target_abs - target_abs[0]
    if subdiv > 1:
        extra = []
        for a, b in zip(hits[:-1], hits[1:]):
            step = (b - a) / subdiv
            extra.extend(a + step * k for k in range(1, subdiv))
        hits = np.sort(np.concatenate([hits, extra]))

    decay_n = int(decay_s * SR)
    grain_n = max(int(grain_s * SR), 1)
    t_norm = np.linspace(0.0, 1.0, decay_n, dtype=np.float32)
    fast = np.exp(-14.0 * t_norm)
    slow = np.exp(-3.5 * t_norm)
    env = (snap * fast + (1.0 - snap) * slow)
    env /= env[0]  # keep unit peak at onset regardless of the blend

    punch_n = max(int(punch_ms / 1000.0 * SR), 1)
    punch_env = np.exp(-6.0 * np.linspace(0.0, 1.0, punch_n, dtype=np.float32))[:, None]

    pulse = np.zeros_like(warped)
    n_total = warped.shape[0]
    for t in hits:
        if t < silent_until_s:
            continue
        hit_gain = 1.0
        if fade_in_s > 0.0:
            hit_gain = float(np.clip((t - silent_until_s) / fade_in_s, 0.0, 1.0))
        idx = int(round(t * SR))
        if idx >= n_total:
            continue
        src_idx = idx
        if search_n > 0:
            lo = max(idx - search_n, 0)
            hi = min(idx + search_n, n_total)
            window = band[lo:hi]
            if window.shape[0] > 0:
                local_peak = lo + int(np.argmax(np.max(np.abs(window), axis=1)))
                pre_n = max(int(grain_n * 0.15), 1)
                src_idx = max(local_peak - pre_n, 0)
        grain = band[src_idx:src_idx + grain_n]
        if grain.shape[0] < grain_n:
            grain = np.concatenate([grain, np.zeros((grain_n - grain.shape[0], 2), np.float32)])
        seam_n = min(grain_n // 4, int(0.01 * SR))
        # _looped_native_audio's crossfaded seams overlap successive copies, so
        # each extra repeat only adds (grain_n - seam_n) net samples, not
        # grain_n - reps computed against the raw grain_n would undershoot
        # decay_n. Solve for the rep count that actually reaches decay_n.
        reps = max(int(np.ceil((decay_n - grain_n) / max(grain_n - seam_n, 1))) + 2, 1)
        sustained = _looped_native_audio(grain, reps, seam_n)
        if sustained.shape[0] < decay_n:
            pad = np.zeros((decay_n - sustained.shape[0], 2), np.float32)
            sustained = np.concatenate([sustained, pad], axis=0)
        sustained = sustained[:decay_n]
        n = min(decay_n, n_total - idx)
        pulse[idx:idx + n] += sustained[:n] * env[:n, None] * hit_gain
        pn = min(punch_n, n_total - idx)
        pulse[idx:idx + pn] += click_band[src_idx:src_idx + pn] * punch_env[:pn] * punch_gain_lin * hit_gain
    return pulse * gain_lin


def _render_beatlocked_bed(layer: dict, used: Path, cache: dict, project: Path,
                           master_abs: np.ndarray,
                           base: np.ndarray | None = None,
                           warp_cache_dir: Path | None = None,
                           stats: dict | None = None) -> tuple[int, np.ndarray]:
    """Warp this bed's own downbeats onto the mix's real master grid across its
    whole [start_s, end_s] window, re-locking on every loop repeat — a rhythmic
    overlay track stays phase-locked to the main mix throughout, not just tempo-
    matched on average (which drifts). Uses the ORIGINAL (native-tempo) source
    file; any prior manual pre-stretch is unnecessary once beat_lock is used.

    The rubberband stretch (`timewarp_to_grid`) is the expensive step and is
    cached by content hash of (source file, target_rel grid) via warp_cache_dir
    — a re-render only redoes it for beds whose actual target grid changed."""
    track_path = _resolve_track_path(layer["track"], used)
    analysis = json.loads((project / "analysis" / (Path(layer["track"]).stem + ".json"))
                          .read_text())
    grid = regular_grid(analysis)
    start_s, end_s = float(layer["start_s"]), float(layer["end_s"])
    i0 = int(np.searchsorted(master_abs, start_s))
    i1 = int(np.searchsorted(master_abs, end_s)) + 1
    target_abs = master_abs[max(i0 - 1, 0):min(i1 + 1, len(master_abs))]
    if len(target_abs) < 2:
        # fall back to the plain (non-locked) tiled bed if the window has no grid
        return _render_bed({**layer, "beat_lock": None}, used, cache)
    phase_offset_s = float(layer["beat_lock"].get("phase_offset_s", 0.0))
    if phase_offset_s:
        # shift which point in the source loop lands on each host downbeat,
        # without moving the bed's own start_s/end_s placement in the mix.
        target_abs = target_abs + phase_offset_s
    target_rel = target_abs - target_abs[0]

    key = None
    warped = None
    if warp_cache_dir is not None:
        key = warp_cache_key(source_path=track_path, sr=SR, extra="beatlocked_bed",
                             target_grid_rel=target_rel)
        warped = load_cached_warp(warp_cache_dir, key)
        if warped is not None and stats is not None:
            stats["hits"] = stats.get("hits", 0) + 1

    own_bars = len(grid) - 1
    loop_bar_s = grid[-1] - grid[0]
    # ext_grid (the actual `grid_s` passed to timewarp_to_grid below) always
    # starts at 0 by construction (loop_grid = grid[:-1] - grid[0]), so
    # out_first = target_rel[0] + ext_grid[0]*r0 = 0 unconditionally — true on
    # both the cache-hit and cache-miss paths, so it's safe to hoist out here.
    out_first = 0.0

    if warped is None:
        y = _src(layer["track"], used, cache)
        bar0_n, barend_n = int(grid[0] * SR), int(grid[-1] * SR)
        loop_chunk = y[bar0_n:barend_n]
        n_bars_needed = len(target_abs) - 1
        reps = int(np.ceil(n_bars_needed / max(own_bars, 1))) + 1

        seam_n = int(0.05 * SR)  # 50ms equal-power crossfade at each loop seam
        ext_audio = _looped_native_audio(loop_chunk, reps, seam_n)
        loop_grid = grid[:-1] - grid[0]
        ext_grid = np.concatenate([loop_grid + k * loop_bar_s for k in range(reps)] +
                                  [[reps * loop_bar_s]])
        ext_grid = ext_grid[:n_bars_needed + 1]
        # ext_audio was built with `reps` full loops (rounded up + 1 for safety), but
        # ext_grid above is truncated to just the bars actually needed. timewarp_to_grid
        # extrapolates a "tail" from the last used grid point to the END of whatever
        # audio buffer it's given, at the adjacent bar's stretch ratio - if ext_audio is
        # left at its full untrimmed length, that tail swallows all the unused trailing
        # loop repetitions and bleeds the bed far past its intended end_s (observed: an
        # 8-minute bed bled ~12 extra minutes into subsequent tracks). Trim ext_audio to
        # just past the last used grid point (one bar of margin) so the tail stays small.
        # NB: loop_bar_s is the length of ONE FULL LOOP (all own_bars bars), not one bar.
        one_bar_s = loop_bar_s / max(own_bars, 1)
        margin_n = int(one_bar_s * SR)
        ext_audio = ext_audio[:int(ext_grid[-1] * SR) + margin_n]

        warped, out_first = timewarp_to_grid(ext_audio, SR, ext_grid, target_rel)
        if warp_cache_dir is not None:
            save_cached_warp(warp_cache_dir, key, warped, SR)

    kick_pulse_track = None
    if layer.get("kick_pulse"):
        kick_pulse_track = _apply_kick_pulse(warped, target_abs, layer["kick_pulse"])

    start_sample = int(round(target_abs[0] * SR - out_first * SR))
    seg = _common_fx(warped, layer)
    if kick_pulse_track is not None:
        # Added AFTER hpf_hz/lpf_sweep so a hpf meant to silence the bed's own
        # natural low end (e.g. to keep it quiet before kick_pulse's
        # silent_until_s handoff point) doesn't also remove the pulse itself.
        seg = seg + kick_pulse_track
    fi, fo = layer.get("fade", (16.0, 20.0))
    seg = _edge_fades(seg, float(fi), float(fo))
    seg = _apply_gain(seg, layer, base, start_sample)
    seg = _apply_notch(seg, layer, start_sample)
    return start_sample, seg


def _render_bed(layer: dict, used: Path, cache: dict,
                base: np.ndarray | None = None) -> tuple[int, np.ndarray]:
    y = _src(layer["track"], used, cache)
    s0 = int(layer["source_start_s"] * SR)
    region_n = int((layer["end_s"] - layer["start_s"]) * SR)
    seg = _tile_to(y[s0:], region_n, float(layer.get("tile_xfade_s", 8.0)))
    seg = _common_fx(seg, layer)
    fi, fo = layer.get("fade", (16.0, 20.0))
    seg = _edge_fades(seg, float(fi), float(fo))
    start_sample = int(layer["start_s"] * SR)
    seg = _apply_gain(seg, layer, base, start_sample)
    seg = _apply_notch(seg, layer, start_sample)
    return start_sample, seg


def _render_point(layer: dict, used: Path, cache: dict,
                  base: np.ndarray | None = None) -> tuple[int, np.ndarray]:
    y = _src(layer["track"], used, cache)
    s0 = int(layer["source_start_s"] * SR)
    n = int(layer["duration_s"] * SR)
    seg = y[s0:s0 + n].copy()
    if seg.shape[0] < n:
        seg = np.concatenate([seg, np.zeros((n - seg.shape[0], 2), np.float32)])
    seg = _common_fx(seg, layer)
    fi, fo = layer.get("fade", (8.0, 12.0))
    seg = _edge_fades(seg, float(fi), float(fo))
    start_sample = int(layer["start_s"] * SR)
    seg = _apply_gain(seg, layer, base, start_sample)
    seg = _apply_notch(seg, layer, start_sample)
    return start_sample, seg


def _resolve_track_path(track: str, used: Path) -> Path:
    """Overlay-only source material lives under tracks/used/overlays/ (kept out
    of the bare tracks/used/ root, which is reserved for the main track chain),
    with tracks/considering/ as a legacy fallback for anything not yet moved."""
    for candidate in (used / track, used / "overlays" / track,
                     used.parent / "considering" / track):
        if candidate.exists():
            return candidate
    return used / track  # let the caller's own error surface naturally


def _src(track: str, used: Path, cache: dict) -> np.ndarray:
    if track not in cache:
        path = _resolve_track_path(track, used)
        y, _ = load_audio(path, SR)
        cache[track] = y
    return cache[track]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    ap.add_argument("--spec", required=True)
    ap.add_argument("--base")
    ap.add_argument("--output")
    ap.add_argument("--peak-ceiling-dbfs", type=float, default=-1.0)
    ap.add_argument("--cache-dir", default=None,
                     help="Warp cache dir for beat_lock beds (default: "
                          "<project>/renders/.warp_cache). Skips the rubberband "
                          "stretch for any bed whose target grid hasn't changed.")
    ap.add_argument("--no-cache", action="store_true")
    args = ap.parse_args()
    from dj_mix import gate
    gate.enter(heavy=True)

    proj = ROOT / "projects" / args.project
    used = proj / "tracks/used"
    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    base_path = Path(args.base or spec["base"])
    out_path = Path(args.output or spec["output"])
    warp_cache_dir = None if args.no_cache else Path(args.cache_dir or (proj / "renders" / ".warp_cache"))

    print(f"Loading base: {base_path}")
    mix, _ = load_audio(base_path, SR)
    total = mix.shape[0]
    print(f"Base duration: {total / SR:.1f}s")

    for duck in spec.get("base_ducks", []):
        _apply_base_duck(mix, duck, SR)
        print(f"  [duck] {duck.get('id','?')}: {duck.get('lo_hz',20)}-{duck.get('hi_hz',200)}Hz "
              f"{duck.get('cut_db',-6.0):+.1f}dB over {duck['start_s']}-{duck['end_s']}s")

    for tex in spec.get("base_textures", []):
        _apply_base_texture(mix, tex, SR)
        print(f"  [texture] {tex.get('id','?')}: {tex.get('lo_hz',20)}-{tex.get('hi_hz',200)}Hz "
              f"drive {tex.get('drive_db',12.0):+.1f}dB over {tex['start_s']}-{tex['end_s']}s")

    base = mix.copy()                      # keep for the level report (post-duck/texture)

    # pre-build the requested beat grid once per (arc_spec, host_track) pair
    grid_cache: dict = {}

    def _abs_grid_for(layer: dict) -> np.ndarray:
        bl = layer["beat_lock"]
        adir = proj / "analysis"
        if bl.get("morph_to_host_track"):
            key = (bl["arc_spec"], bl["host_track"], bl["morph_to_host_track"],
                  layer["start_s"], layer["end_s"])
            if key not in grid_cache:
                arc = json.loads((ROOT / bl["arc_spec"]).read_text())
                grid_cache[key] = compute_morph_abs_downbeats(
                    arc, adir, bl["host_track"], bl["morph_to_host_track"],
                    float(layer["start_s"]), float(layer["end_s"]))
            return grid_cache[key]
        key = (bl["arc_spec"], bl.get("host_track"))
        if key not in grid_cache:
            arc = json.loads((ROOT / bl["arc_spec"]).read_text())
            grid_cache[key] = (compute_track_abs_downbeats(arc, adir, bl["host_track"])
                              if bl.get("host_track")
                              else compute_master_abs_downbeats(arc, adir))
        return grid_cache[key]

    cache: dict = {}
    warp_stats: dict = {}
    n_beatlocked = sum(1 for b in spec.get("beds", []) if b.get("beat_lock"))
    rendered = []
    groups = [("bed", spec.get("beds", []), _render_bed),
              ("texture", spec.get("textures", []), _render_point),
              ("color", spec.get("colors", []), _render_point)]
    for kind, layers, fn in groups:
        for layer in layers:
            if kind == "bed" and layer.get("beat_lock"):
                master_abs = _abs_grid_for(layer)
                dst, seg = _render_beatlocked_bed(layer, used, cache, proj, master_abs, base,
                                                  warp_cache_dir=warp_cache_dir, stats=warp_stats)
            else:
                dst, seg = fn(layer, used, cache, base)
            end = min(dst + seg.shape[0], total)
            if end > dst:
                mix[dst:end] += seg[:end - dst]
            pk = 20.0 * np.log10(float(np.max(np.abs(seg))) + 1e-12)
            rendered.append({"layer": kind, **{k: v for k, v in layer.items()
                             if k not in ("lpf_sweep", "autopan", "tremolo")},
                             "post_layer_peak_dbfs": round(pk, 2)})
            print(f"  [{kind}] {layer.get('id','?')}: peak {pk:.1f} dBFS")
            del seg
            gc.collect()
    cache.clear()

    peak_db = 20.0 * np.log10(float(np.max(np.abs(mix))) + 1e-12)
    gain_db = (args.peak_ceiling_dbfs - peak_db) if peak_db > args.peak_ceiling_dbfs else 0.0
    if gain_db:
        print(f"Fixed safety gain {gain_db:.2f} dB (keep raw < {args.peak_ceiling_dbfs} dBFS)")
        mix *= db_to_lin(gain_db)
        base *= db_to_lin(gain_db)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    save_audio(out_path, mix, SR, subtype="PCM_24")
    final_peak = 20.0 * np.log10(float(np.max(np.abs(mix))) + 1e-12)

    # --- built-in level report (added vs base) -------------------------------
    diff = mix - base
    del mix
    gc.collect()

    def rms_db(x):
        return 20.0 * np.log10(float(np.sqrt(np.mean(x ** 2)) + 1e-12))

    rows = []
    for r in rendered:
        s = int(r["start_s"] * SR)
        dur = r.get("duration_s") or (r["end_s"] - r["start_s"])
        e = min(int((r["start_s"] + dur) * SR), diff.shape[0])
        if e <= s:
            continue
        bm, am = rms_db(base[s:e]), rms_db(diff[s:e])
        rows.append({"id": r["id"], "layer": r["layer"], "start_s": r["start_s"],
                     "base_rms_db": round(bm, 1), "added_rms_db": round(am, 1),
                     "added_vs_base_db": round(am - bm, 1),
                     "added_peak_db": round(20.0 * np.log10(float(np.max(np.abs(diff[s:e]))) + 1e-12), 1),
                     "gain_db": r.get("gain_db")})
    report = {"base": str(base_path), "overlay": str(out_path),
              "overall_added_rms_db": round(rms_db(diff), 1),
              "overall_added_peak_db": round(20.0 * np.log10(float(np.max(np.abs(diff))) + 1e-12), 1),
              "rows": rows}
    del base
    diag = proj / "renders/candidates/checks" / out_path.stem / "diagnostics"
    diag.mkdir(parents=True, exist_ok=True)
    (diag / "overlay_level_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    del diff
    gc.collect()

    manifest = {"base": str(base_path), "output": str(out_path), "sr": SR,
                "fixed_gain_db": round(gain_db, 3), "final_peak_dbfs": round(final_peak, 2),
                "provenance": spec.get("provenance", {}),
                "processing": ["source excerpts", "tiled continuous beds (equal-power xfade)",
                               "static + time-varying HPF/LPF", "scalar gain",
                               "auto-pan (L/R gain LFO)", "tremolo (gain LFO)", "fades",
                               "no limiter/compressor/AGC"],
                "layers": rendered}
    man_path = out_path.with_suffix("").with_name(out_path.stem + "_layers.json")
    man_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n✓ {out_path}\n  peak {final_peak:.2f} dBFS")
    print(f"  level report → {diag / 'overlay_level_report.json'}")
    print(f"  layer manifest → {man_path}")
    if warp_cache_dir is not None and n_beatlocked:
        print(f"  warp cache: {warp_stats.get('hits', 0)}/{n_beatlocked} beat_lock beds "
              f"reused unchanged ({warp_cache_dir})")

    log = {"event": "output", "task_id": f"{out_path.stem}_overlays",
           "output_path": str(out_path),
           "params": {"n_layers": len(rendered), "final_peak_dbfs": round(final_peak, 2),
                      "fixed_gain_db": round(gain_db, 3),
                      "note": "render_overlays.py; beds/textures/colors; no limiter"},
           "ts": datetime.datetime.now().astimezone().isoformat()}
    log_choice(log)


if __name__ == "__main__":
    main()
