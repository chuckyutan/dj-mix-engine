#!/usr/bin/env python3
"""Beatmatching full-mix assembler: arc-spec + analysis → one continuous FLAC.

This is the *beat-aware* sibling of assemble_mix.py. Where assemble_mix.py only
crossfades tracks at their native tempo (correct for ambient / beatless mixes),
this assembler time-warps the 4/4 tracks onto a single, smoothly-evolving master
beat grid so kicks stay phase-locked through every overlap — the offline
equivalent of what a DJ does by riding a master tempo (or what Rekordbox/Serato
"sync" does): every sounding track follows one grid, and that grid's tempo drifts
gently across the set to build energy.

Design (why it locks):
- A *master grid* is one sequence of downbeat timestamps on the output timeline.
  Its per-bar tempo follows a piecewise-linear curve from `beatmatch.tempo_anchors`
  (anchored at track positions). Because EVERY beatmatched track is warped onto
  this same grid, two overlapping tracks share identical bar boundaries — they
  cannot drift relative to each other, even while the master tempo itself moves.
- Each beatmatched track is warped with rubberband (pyrubberband.timemap_stretch)
  so its own regular bar grid (built from tempo_bpm + downbeat phase, which is
  robust to per-downbeat detection jitter) maps one-to-one onto consecutive master
  downbeats. Crossfades are sized in BARS, so joins are grid-aligned by construction.
- Slow / atmospheric tracks that should NOT be tempo-warped (intro, breakdown) are
  left at native tempo and joined with the classic seconds-based crossfade. Mark
  those joins `"mode": "blend"`; mark 4/4 joins `"mode": "beatmatch"`.

Reusable across mixes: all musical decisions live in the arc-spec. A mix with no
`beatmatch` block / all-blend transitions renders exactly like assemble_mix.py.

Arc-spec additions consumed here (everything else as in gen_recipes.py's schema):
{
  "project": "...", "tracks_dir": "tracks/used",
  "mix_name": "...",         # REQUIRED. Used by tracklist.py and the render logs.
  "arc_note": "..."          # REQUIRED. The MIX-level rationale, as opposed to the
                             #   per-transition "note": what the set is doing as a
                             #   whole, what carries the arc (tempo? energy? density?),
                             #   where the valleys and peaks are and why they are
                             #   there. A reader should be able to follow it without
                             #   the JSON. Per-join notes explain a handover; this
                             #   explains why the handovers add up to something.
  "tracks": [{"file": "...flac", ...}, ...],
  "transitions": [
    {"xfade_s": 28, "mode": "blend",     "a_lpf": false, "b_hpf": true},
    {"xfade_bars": 16, "mode": "beatmatch", "a_lpf": false, "b_hpf": true},
    ...                                  # len == len(tracks) - 1
  ],
  "beatmatch": {
    "beats_per_bar": 4,                  # default 4
    "xfade_bars": 16,                    # default bar-overlap for beatmatch joins
    "tempo_anchors": [                   # master BPM at given 1-based track indices
      {"track": 5, "bpm": 126}, {"track": 11, "bpm": 130},
      {"track": 16, "bpm": 134}, {"track": 19, "bpm": 130}
    ]
  }
}

Crafted-transition knobs (all OPTIONAL, per-transition, CONFIG-ONLY — no code needed
to reuse on future mixes). Design each join from the analysis (phrase boundaries +
energy) instead of a uniform crossfade:
  "b_entry_bar": 16          # start the INCOMING track at this bar (skip its intro so
                             #   B enters on a groove/phrase downbeat). Trims B up front.
  "b_hpf_open": [400, 20]    # B enters high-passed at 400 Hz, opening to 20 Hz across
                             #   the crossfade (bloom-in). Richer than the static "b_hpf".
  "a_lpf_close": [20000,420] # outgoing A's low-pass sweeps 20 kHz -> 420 Hz as it leaves.
  "a_echo": {                # tempo-synced feedback-delay throw on A's exit (dub tail)
     "beats": 1,             #   delay time = beats * (60 / local master BPM)
     "feedback": 0.4,        #   0..1 repeat decay
     "wet_db": -6,           #   echo mix level
     "high_cut": 6000,       #   tape darkening (optional)
     "low_cut": 150 }
  "band_swap": {             # real DJ-mixer-style 3-band handoff: split into low/mid/
     "low_hz": 150,          #   high (crossover edges low_hz, high_hz) and hand each
     "high_hz": 2000,        #   band from A to B independently - own at_frac (0=join
     "low":  {"at_frac": 0.4, "span_bars": 4, "steps": 4},   # start..1=join end) and
     "mid":  {"at_frac": 0.6, "span_bars": 16},              # span_bars (handoff
     "high": {"at_frac": 0.3, "span_bars": 24}               # length) per band.
  }                          #   Typical shape: low swaps fast+early-ish (avoid
                             #   double-kick), mid swaps slow+late (protects the
                             #   track's melodic identity), high opens fast+earliest
                             #   (sparkle doesn't compete for space). Tune at_frac/
                             #   span_bars per band from the two tracks' own analysis
                             #   (hpss_percussive_ratio_mean, spectral_centroid_mean,
                             #   tempo_confident) rather than one blanket setting.
                             #   Optional per-band "steps": N - replaces that band's
                             #   default single continuous equal-power ramp with N
                             #   discrete DJ-like jabs (quick snap + flat hold, quick
                             #   snap + flat hold, ...) instead of one smooth glide.
                             #   Real DJs nudge a channel/EQ in steps timed to the
                             #   beat, not one continuous fader sweep - use this on
                             #   whichever band should read as a hands-on move rather
                             #   than an automated fade (e.g. "low":{"steps": 3} for a
                             #   kick handoff that snaps in on downbeats). Omit for
                             #   the original smooth curve (unchanged default).
  "note": "..."              # REQUIRED. Why this join is shaped the way it is: what the
                             #   two tracks are doing at the handover, what the measurement
                             #   said, what was deliberately accepted. Not a restatement of
                             #   the other fields — those are already right here. Keep it in
                             #   step with the values; a note that contradicts the spec gets
                             #   trusted and misleads. See docs/beatmatch.md.
  "a_trim_bar": 188          # truncate the OUTGOING track's usable length to this bar —
                             #   use when a track's own recorded fade-out arrives before
                             #   you want to leave (exit on the plateau, not the fade).
  FEATHER-IN: any band in band_swap may carry
     "feather": {"floor_db": -50, "exp": 1.5}    (or put it once at band_swap level
                             #   to apply to every band without "steps"). B's rising
                             #   ramp for that band then follows feather_ramp(): a
                             #   DECIBEL-domain rise, level_db = floor*(1 - x**exp),
                             #   instead of sin^2 in amplitude. B stays below -20 dB
                             #   for ~70% of the span (defaults) instead of ~5%, so it
                             #   creeps in rather than jumping in. A's falling ramp for
                             #   that band becomes the amplitude complement 1-gB: A
                             #   holds near full and leaves late, and correlated
                             #   (beat-matched) layers cannot pile up into peaks (the
                             #   power complement did: +3.9 dB on one join). Ignored on
                             #   a band that has "steps" (a hard bass swap stays hard).
                             #   span_bars should be longer than for sin^2 (the audible
                             #   part is the last third of the ramp).
                             #   RECOMMENDED DEFAULT: {"floor_db": -40, "exp": 1.0}
                             #   with span_bars >= 16. A lower floor with a curved
                             #   rise (-50 dB, exp 1.5) was heard as a sudden SURGE:
                             #   B is near-silent for most of the ramp and then
                             #   climbs -14 -> 0 dB in the last 20% (~7 s) and
                             #   -7 -> 0 in ~4 s; on one real join the mid band
                             #   rose +5 dB in 2-3 s.
                             #   Linear-in-dB from -40 makes -20 -> 0 dB take half
                             #   the ramp (~1.4 dB/s over 16 bars at 128 BPM). exp>1
                             #   back-loads the rise; keep it <= 1 unless the span
                             #   is very long. Check rise rates on the render
                             #   (<= ~3 dB/s per band per second).
  DECOUPLED BAND: a band may also carry "b_at_frac" (+ "b_span_bars").
     Then A leaves that band on at_frac/span_bars and B arrives on b_at_frac/
     b_span_bars, independently (with "feather": A falls dB-linearly to the floor,
     B rises dB-linearly from it). Used for deliberate quiet valleys: A's kick thins
     out early while B is still in its own beatless intro, and B's kick is brought
     up slowly over its own entry instead of dropping in. The two curves do NOT
     sum to constant level - that dip is the point; measure it.
  "b_pretease_feather": {"floor_db": -50, "exp": 1.5}   # same curve for the pretease:
                             #   B's highs rise from floor_db to b_pretease_gain_db
                             #   in dB instead of EASE_IN_OUT in amplitude.
  "b_pretease_bars": 8,      # extend B's entrance EARLIER by N bars as a quiet, highs-only
     "b_pretease_hpf_hz": 800,   # preview under A (A stays untouched/full through this
     "b_pretease_gain_db": -18  # zone). The real xfade_bars crossfade (with all its usual
                             #   knobs above) still happens afterward, right up to A's end.
                             #   Use for "connectedness" on a join that otherwise feels
                             #   like a hard switch — B's atmosphere/hats bleed in early,
                             #   then the full handoff arrives on schedule.
  "b_entry_gain_db": -6      # B's equal-power fade-in starts from this floor level
                             #   (not silence) and ramps to full - for a join where B
                             #   should already read as "present" at the join (e.g. a
                             #   bass drop), not sneaking in from zero.
  "a_fade": false            # skip A's synthetic equal-power fade-out entirely - A
                             #   plays at its own unmodified level right up to the
                             #   join (use when A already has its own real fade-out/
                             #   decay in the source, so ours would just double up).
  "b_fade": false            # skip B's synthetic equal-power fade-in entirely - B
                             #   plays at its own unmodified level through the whole
                             #   overlap window (use when B's own entrance already
                             #   reads as an arrival in the source, e.g. its own
                             #   natural fade-in/build). Combine with a long xfade_s
                             #   and NOT a_fade:false to get "only A fades out, B is
                             #   just already playing underneath" - the overlap
                             #   window becomes A's fade-out timed against wherever
                             #   B's own material happens to be at that point.
  "b_flat_gain_db": -6       # only read when b_fade:false - a fixed (non-ramping)
                             #   attenuation applied to B for the whole overlap
                             #   window, then B returns to its normal level once
                             #   playing alone past the join. Use when a b_fade:false
                             #   layer (playing at full strength for a long overlap)
                             #   buries A instead of sitting under it.
  "a_flat_gain_db": -5       # only read when a_fade:false - the mirror of the above
                             #   for the outgoing side: a fixed (non-ramping)
                             #   attenuation on A for the whole overlap window. Per-
                             #   segment LUFS normalisation only equalises the two
                             #   tracks' AVERAGE levels, so an a_fade:false A running
                             #   over a breakdown/valley in B out-shouts it by exactly
                             #   the depth of that dip - this puts A back underneath.
  "a_flat_gain_attack_s": 8  # ease DOWN into a_flat_gain_db over the first N seconds
                             #   of the overlap instead of stepping to it the instant
                             #   B arrives (which reads as A being yanked down rather
                             #   than B arriving).
Hands-on MOVES (dj_mix/rendering/moves.py). The knobs above are what a mixer's
faders and EQ do; these are what a DJ does with the platter and the send effects.
They go in "a_moves" (outgoing side) or "b_moves" (incoming side) and are applied
AFTER the fades/filters, in the fixed order stutter -> gap -> reverb -> duck ->
spin -> brake. Durations take "beats" (tempo-relative, preferred) or "seconds".
All are length-preserving, so they never disturb placement:
  "a_moves": {
    "tape_stop":   {"beats": 6, "curve": 2.5},        # motor cut: pitch AND tempo
                             #   fall together to a halt. curve>1 holds speed then
                             #   drops fast, like a real platter. Covers less source
                             #   in the same time - it does not stretch the segment.
    "backspin":    {"beats": 3, "accel": 4},          # pull the record backwards,
                             #   accelerating - rewinds into a rising whoosh. Ends a
                             #   phrase hard before the next track's downbeat.
    "reverb_throw": {"at_frac": 0.8, "beats": 2,      # hit the send on the last hit
                     "decay_s": 4, "wet_db": -4,      #   of a phrase so it blooms
                     "kill_dry": false},              #   while the source drops away.
    "reverb_freeze": {"at_frac": 0.6, "hold_s": 5,    # same but the grabbed slice is
                      "decay_s": 6, "wet_db": -4},    #   re-injected so the tail
                             #   SUSTAINS - the pad you park under a breakdown.
    "silence_drop": {"at_frac": 0.92, "beats": 2},    # cut everything for a moment.
                             #   Oldest trick there is; the ear fills the gap and the
                             #   next downbeat lands twice as hard. Edges are
                             #   micro-faded because a hard cut clicks.
    "beat_repeat": {"at_frac": 0.75, "beats": 1,      # stutter one slice in place.
                    "repeats": 6, "shrink": true,     #   shrink=true halves it each
                    "decay_db": 0},                   #   time (the accelerating roll
                             #   that collapses into the drop).
    "duck_by_b":   {"depth_db": -9, "attack_ms": 5,   # sidechain A to B's kick, so
                    "release_ms": 180}                #   the outgoing track breathes
                             #   around it instead of two low ends fighting. The
                             #   detector is low-passed to follow the kick only.
  }
  "b_pitch_semitones": 2     # shift the INCOMING track's pitch (length unchanged) for
                             #   harmonic mixing - nudge a clashing key into line.
                             #   NOT cached, and rubberband is nondeterministic, so a
                             #   join using this will not render bit-identically twice.
  "a_loop": {"bars": 4,      # RELOOP: repeat the outgoing track's last N bars to hold
             "times": 2,     #   on a phrase before handing over. Unlike everything
             "crossfade_ms": 20}  # else here this MAKES material, so it is applied at
                             #   load time and the grid grows with it. Loop seams are
                             #   equal-power crossfaded; set crossfade_ms 0 for a hard,
                             #   deliberately audible cut.
             # "crossfade_beats": 1   instead of crossfade_ms: a real
             #   overlapped equal-power seam crossfade of N beats (the end of each
             #   pass fades into the loop start's own source pre-roll,
             #   moves.loop_tail preroll=True). The 20 ms legacy seam is a dip.
             # CHOOSING THE LOOP (development.choose_loop):
             #   never loop/cut before the track's per-band CLIMAX has fully
             #   played; loop a phrase-aligned 16-32 bar region AFTER it (or the
             #   steadiest late section), 1-3 repeats, per-band seam step <= 1.2 dB
             #   (beat-resolution levels each side of the seam), flat in-loop
             #   trajectory (<= 2 dB drift per band), most similar end<->start
             #   (chroma+mel). a_trim_bar = loop end. If none passes: no loop,
             #   shorten the overlap / use the track's own outro instead.

LIVE-SET GESTURES (dj_mix/rendering/perform.py). Same moves as the live-set
engine, usable on ordinary joins. All opt-in; all deterministic.
  tracks[i]: {"warp": "varispeed"}      # match tempo like a record (speed AND pitch
                             #   move) instead of rubberband. Use when stretching eats
                             #   the low end. Prints the
                             #   pitch shift; keep it within 4 %. A "blend" track is
                             #   never warped, so it has no effect there.
  tracks[i]: {"low_out": [{"at_bar": 64, "bars": 8,     # take the low end out and put
                  "out_bars": 0, "in_bars": 0, "hz": 150}]}  # the SAME low back.
                             #   at_bar is a bar of the source file's own analysis
                             #   (0-based, before b_entry_bar trimming). Live sets do
                             #   this about 4 times per 10 min, mostly 8/16 bars, and
                             #   far more often than they replace the low.
  "band_swap": {"low": {"ladder": true, "at_frac": 0.5, "span_bars": 40, "each_bars": 16}}
                             #   the low band changes hands in five slices, top first,
                             #   sub last: nobody hears WHEN it changed. Needs an
                             #   overlap at least span_bars long.
  "fade": "feather", "feather": {"floor_db": -40, "exp": 1.0}
                             #   on a join WITHOUT band_swap: B rises in dB from the
                             #   floor, A leaves on the power complement. "feather"
                             #   alone does nothing there (the join gets the plain
                             #   equal-power fade), so existing specs keep their
                             #   sound, but it warns.

Choose values per join by key distance + arc: same-key -> long xfade_bars, no filters,
let it ring; distant -> b_hpf_open + a_lpf_close; peak entries -> short xfade + a_echo;
both tracks kick-heavy -> band_swap. Movement/effect DSP is shared in
dj_mix/rendering/dsp.py (time_varying_filter, feedback_delay, three_band_split).
Leaving all knobs off = a phrase-length equal-power crossfade.

Run from repo root with the project venv:

    dj-mix beatmatch \
        --spec 'projects/<Project>/recipes/configs/_arc_spec.json' \
        --output 'projects/<Project>/renders/candidates/active/<mix>_raw.flac'

Per-segment LUFS scalar gain (no dynamics) and the headroom stage are identical to
assemble_mix.py. No limiter / compressor anywhere — master with `dj-mix master`.

BEAT GRIDS: every warped track is placed by regular_grid(), i.e. by
the analysis `downbeats_s`. Run grid_refit.py on the project first - it refits
downbeats/beats/tempo from the kick waveform (originals kept as *_orig) and adds a
"grid_fit" stability report. This assembler prints a WARNING (and changes nothing)
for every warped track without "grid_fit", or flagged no_grid.

After every render run verify_mix.py (holes + attribution, per-band handoff, B
entry levels, rise rates, kick phase, master tempo curve, valleys) on the raw or
master with this run's --dump-offsets file.

Every run appends one {"event": "output", ...} line to data/mix_choices.jsonl
(AGENTS.md: outputs are logged there; runtime/learning.py reads that log, and
render_regression.py snapshots/restores it so test renders do not pollute it).
"""
from __future__ import annotations

import argparse
import datetime
import gc
import json
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np
import soundfile as sf
import soxr

from dj_mix import gate
from dj_mix.liveset.engine import MAX_VARISPEED
from dj_mix.mix import join_lock
from dj_mix.paths import ROOT, log_choice
from dj_mix.rendering import moves as mv
from dj_mix.rendering import perform
from dj_mix.rendering import rubberband_io as rb_io
from dj_mix.rendering.dsp import (
    CurveShape,
    biquad_filter,
    db_to_lin,
    feedback_delay,
    make_curve,
    piecewise_cutoff,
    three_band_split,
    time_varying_filter,
)
from dj_mix.rendering.gain import normalize_gain_db
from dj_mix.rendering.warp_cache import (
    load_cached_warp,
    save_cached_warp,
    warp_cache_key,
)

SR = 44100
HPF = [[0.0, 320.0], [1.0, 20.0]]   # b_hpf curve (matches gen_recipes.py)
LPF = [[0.0, 20000.0], [1.0, 350.0]]  # a_lpf curve


def equal_power(n: int):
    t = np.linspace(0.0, np.pi / 2, n, dtype=np.float32)
    return np.cos(t) ** 2, np.sin(t) ** 2


def staircase_ramp(seg_len: int, n_steps: int, edge_frac: float = 0.08,
                    bold_gamma: float = 0.45) -> np.ndarray:
    """0->1 staircase over `seg_len` samples with `n_steps` discrete holds, each
    joined by a quick snap (edge_frac of the step's length - kept short/sharp,
    not a gentle glide). Step SIZES are front-loaded via `bold_gamma` (<1): the
    first jump is a big, decisive move (most of the distance in one go), later
    jumps are small trims/corrections - like a DJ who commits to a bold push
    then just nudges it into place, rather than N polite, evenly-sized steps."""
    n_steps = max(1, int(n_steps))
    frac = np.linspace(0.0, 1.0, n_steps + 1, dtype=np.float64)
    levels = frac ** bold_gamma  # gamma<1 -> concave -> big first jump, small tail jumps
    levels[0] = 0.0
    levels[-1] = 1.0
    block = seg_len / n_steps
    out = np.empty(seg_len, dtype=np.float32)
    for k in range(n_steps):
        s = int(round(k * block))
        e = min(int(round((k + 1) * block)), seg_len)
        if e <= s:
            continue
        L = e - s
        lvl0, lvl1 = levels[k], levels[k + 1]
        edge = max(1, min(L, int(L * edge_frac)))
        seg = np.full(L, lvl0, dtype=np.float32)
        t = np.linspace(0.0, np.pi / 2, edge, dtype=np.float32)
        ease = np.sin(t) ** 2
        seg[L - edge:] = lvl0 + (lvl1 - lvl0) * ease
        out[s:e] = seg
    out[-1] = 1.0
    return out


def feather_ramp(n: int, floor_db: float = -40.0, exp: float = 1.0,
                 top_db: float = 0.0) -> np.ndarray:
    """0->1 (amplitude) rising curve that is linear-ish in DECIBELS, not in amplitude.

    level_db(x) = top_db + (floor_db - top_db) * (1 - x**exp),  x = 0..1 across the ramp.
    exp=1 is straight dB-linear; exp>1 lingers longer near the floor before rising.
    Defaults: -40 dB, exp 1.0 - below -20 dB for the first half, -20 -> 0 dB over
    the second half. A -50 dB / exp 1.5 curve (below -20 dB for ~71%, -6 dB only
    at ~92%) packs the audible rise into the last ~20% of the ramp and is heard
    as a surge (measured on a real join: mid band +5 dB in 2-3 s).

    Why: the default sin^2 amplitude ramp is
    already at -16 dB after 10% of its span and -8 dB after 25% - measured on a
    full mix, B's mid band went from below -40 dB to -3 dB in 4-8 bars on every
    join, which listeners hear as B "jumping in". The feather keeps B well
    under the mix for most of the handoff and lets it surface at the end.
    The first sample is forced to exactly 0 so a feathered entrance starts silent."""
    x = np.linspace(0.0, 1.0, max(n, 1), dtype=np.float64)
    db = top_db + (floor_db - top_db) * (1.0 - x ** float(exp))
    g = (10.0 ** (db / 20.0)).astype(np.float32)
    g[0] = 0.0
    return g


def band_handoff_gain(n: int, center_frac: float, span_n: int, rising: bool,
                       steps: int | None = None,
                       feather: dict | None = None) -> np.ndarray:
    """Gain curve for one side of a band handoff: flat, then a ramp of `span_n`
    samples centred at `center_frac` of the window, then flat again.
    rising=False -> 1 -> 0 (A gives up the band); rising=True -> 0 -> 1 (B takes it).
    Default (steps=None) is one continuous equal-power ramp. Pass `steps` (an int,
    e.g. 3-5) for a DJ-like stepped handoff instead: `steps` discrete jabs with
    quick snaps and flat holds between them, rather than one smooth glide."""
    center = int(center_frac * n)
    half = span_n // 2
    s, e = max(center - half, 0), min(center + half, n)
    g = np.zeros(n, dtype=np.float32) if rising else np.ones(n, dtype=np.float32)
    if e > s:
        if steps:
            ramp = staircase_ramp(e - s, int(steps))
            g[s:e] = ramp if rising else (1.0 - ramp)
        elif feather:
            # B rises along the feather (dB-domain) curve; A is its AMPLITUDE
            # complement, 1 - gB: A stays near full until B has actually
            # surfaced, then leaves in the last ~15% of the span.
            # Chosen on measurement: the POWER
            # complement sqrt(1 - gB^2) was tried first and is constant-power only
            # for uncorrelated material; two beat-matched tracks are strongly
            # correlated in the hats/kick bands, and on one join it added +3.9 dB
            # of peak over either track alone (overlap peak -1.0 dBFS vs -4.6 with
            # sin^2). 1 - gB is constant AMPLITUDE (no peak build-up when the two
            # line up) and dips at most -3 dB in power, only briefly near the end
            # of the ramp, for fully uncorrelated material.
            ramp = feather_ramp(e - s, float(feather.get("floor_db", -40.0)),
                                float(feather.get("exp", 1.0)))
            g[s:e] = ramp if rising else (1.0 - ramp)
        else:
            t = np.linspace(0.0, np.pi / 2, e - s, dtype=np.float32)
            g[s:e] = (np.sin(t) ** 2) if rising else (np.cos(t) ** 2)
    if rising:
        g[e:] = 1.0
    else:
        g[e:] = 0.0
    return g


# ---------------------------------------------------------------------------
# Per-join DSP. These are the knobs a single join is made of, lifted out of the
# mixing loop so one join can be rendered on its own (candidate A/B testing)
# without re-deriving the whole timeline. They are pure: given a segment, the
# transition dict and the join's local bar length, they return the shaped
# segment. Everything positional — the master grid, cumulative offsets, the
# overlap sizes — stays in main(), because none of it is knowable per-join.
# ---------------------------------------------------------------------------

def pretease_samples(r: dict, ov: int, bar_s: float, bpb: int,
                      join_label: str, fade_desc: str, symptom: str) -> int:
    """Length of B's early, quiet, highs-only preview, clamped to fit in `ov`.

    Computed identically on both edges of a join; the two callers differ only in
    how they describe what gets clamped, hence the message parameters.
    """
    if not r.get("b_pretease_bars"):
        return 0
    raw_pretease_n = int(float(r["b_pretease_bars"]) * bar_s * SR)
    if raw_pretease_n >= ov:
        print(f"  WARNING: join {join_label} b_pretease_bars="
              f"{r['b_pretease_bars']} at {60.0 / bar_s * bpb:.1f}bpm = "
              f"{raw_pretease_n / SR:.1f}s, which meets/exceeds the "
              f"{ov / SR:.1f}s overlap - {fade_desc} is being "
              f"clamped to ~{max(ov - raw_pretease_n, 0) / SR:.1f}s "
              f"(near-zero = {symptom} instead of a fade). "
              f"Shrink b_pretease_bars or widen xfade_s/xfade_bars.")
    return min(raw_pretease_n, ov - 1)


def apply_band_swap(seg: np.ndarray, bw: dict, xfade_n: int, bar_s: float,
                     rising: bool) -> np.ndarray:
    """3-band handoff: split at low_hz/high_hz and give each band its own
    at_frac / span_bars / steps. `rising=True` is B taking a band, False is A
    giving it up. Summed low->mid->high in that fixed order — float32 addition
    is not associative, so the order is load-bearing."""
    low, mid, high = three_band_split(seg, SR, float(bw.get("low_hz", 150.0)),
                                      float(bw.get("high_hz", 2000.0)))
    parts = []
    lad = bw.get("low", {}).get("ladder")
    for band_audio, band_name in ((low, "low"), (mid, "mid"), (high, "high")):
        bs = bw.get(band_name, {})
        fth = bs.get("feather", bw.get("feather"))
        if lad and band_name == "low":
            span_n = int(float(bs.get("span_bars", 40)) * bar_s * SR)
            each_n = int(float(bs.get("each_bars", 16)) * bar_s * SR)
            start = int(float(bs.get("at_frac", 0.5)) * xfade_n) - span_n // 2
            if start < 0 or start + span_n > xfade_n:
                print(f"  WARNING: low ladder ({span_n / SR:.0f}s) does not fit the "
                      f"{xfade_n / SR:.0f}s overlap - squeezed to fit. Widen xfade_bars.")
                keep = min(1.0, xfade_n / max(span_n, 1))
                span_n, each_n = int(span_n * keep), int(each_n * keep)
                start = min(max(start, 0), xfade_n - span_n)
            parts.append(perform.ladder(band_audio, start, span_n, each_n, rising))
            continue
        if "b_at_frac" in bs:
            # DECOUPLED band: A leaves on at_frac/span_bars, B arrives
            # on b_at_frac/b_span_bars - for quiet valleys, where A's kick should
            # thin out early and B's should rise later, over B's own kick entry.
            # Each side is its own dB-linear curve when "feather" is set (A falls
            # from 0 dB to the floor; B rises from the floor), cos^2/sin^2 if not.
            if rising:
                c, sp = float(bs["b_at_frac"]), float(bs.get("b_span_bars", bs.get("span_bars", 2.0)))
            else:
                c, sp = float(bs.get("at_frac", 0.5)), float(bs.get("span_bars", 2.0))
            span_n = max(1, int(sp * bar_s * SR))
            if fth and not rising:
                g = np.ones(xfade_n, dtype=np.float32)
                cc = int(c * xfade_n); h = span_n // 2; s0, e0 = max(cc - h, 0), min(cc + h, xfade_n)
                if e0 > s0:
                    g[s0:e0] = feather_ramp(e0 - s0, float(fth.get("floor_db", -40.0)), float(fth.get("exp", 1.0)))[::-1]
                g[e0:] = 0.0
            else:
                g = band_handoff_gain(xfade_n, c, span_n, rising=rising,
                                      steps=None if fth else bs.get("steps"), feather=fth if fth else None)
            parts.append(band_audio * g[:, None])
            continue
        span_n = max(1, int(float(bs.get("span_bars", 2.0)) * bar_s * SR))
        g = band_handoff_gain(xfade_n, float(bs.get("at_frac", 0.5)), span_n,
                              rising=rising, steps=bs.get("steps"),
                              feather=fth if fth else None)
        parts.append(band_audio * g[:, None])
    return sum(parts)


def join_feather(r: dict, n: int, rising: bool) -> np.ndarray | None:
    """The whole-signal feather of a join without band_swap, when "fade": "feather"."""
    if r.get("fade") != "feather":
        return None
    f = r.get("feather") or {}
    f = f if isinstance(f, dict) else {"floor_db": f}
    up = feather_ramp(n, float(f.get("floor_db", -40.0)), float(f.get("exp", 1.0)))
    return up if rising else np.sqrt(np.clip(1.0 - up ** 2, 0.0, 1.0))


def apply_b_entry_curve(seg: np.ndarray, r: dict, xfade_n: int,
                         bar_s: float, bpb: int = 4) -> np.ndarray:
    """Shape the INCOMING track's overlap window (B side of a join).

    The gain stage is a three-way exclusive chain: band_swap wins over
    b_fade:false, which wins over the default equal-power fade-in. That
    precedence is not obvious from the arc-spec, and changing it would silently
    re-voice every join that sets more than one of them.
    """
    if r.get("b_pitch_semitones"):
        # Source transformation, so it runs before anything shapes the segment.
        seg = mv.pitch_shift(seg, SR, float(r["b_pitch_semitones"]))
    if r.get("b_hpf_open"):                         # B enters filtered, opens up
        a0, a1 = r["b_hpf_open"]
        seg = time_varying_filter(seg, SR, "highpass",
                                  piecewise_cutoff([[0.0, float(a0)], [1.0, float(a1)]]))
    elif r.get("b_hpf"):
        seg = time_varying_filter(seg, SR, "highpass", piecewise_cutoff(HPF))
    if r.get("band_swap"):
        seg = apply_band_swap(seg, r["band_swap"], xfade_n, bar_s, rising=True)
    elif r.get("b_fade") is False:
        # B plays at its own, unmodified level through the whole overlap
        # window - no synthetic fade-in curve at all. For material whose
        # entrance already reads as an arrival in the source audio itself
        # (e.g. its own natural fade-in/build), so our equal-power ramp
        # would just be a redundant second fade-in stacked on top of it.
        if r.get("b_flat_gain_db") is not None:
            # Still no fade CURVE (constant level throughout, not a ramp),
            # but B sits at this fixed attenuation for the whole overlap
            # window instead of its raw 0 dB - for when B (playing at full
            # strength) buries A during the shared window. B returns to its
            # own unmodified level once it's playing alone past the join.
            flat_lin = db_to_lin(float(r["b_flat_gain_db"]))
            gain = np.full(seg.shape[0], flat_lin, dtype=np.float32)
            release_s = r.get("b_flat_gain_release_s")
            if release_s:
                # Ease the flat attenuation back up to 0dB over the last
                # release_s seconds instead of snapping off at the exact
                # join instant - a hard step here (even a modest -6dB one)
                # reads as a sudden jump right where A's own tail is also
                # ending, compounding into one large audible spike.
                release_n = min(seg.shape[0], int(float(release_s) * SR))
                if release_n > 0:
                    _, ease = equal_power(release_n)
                    gain[-release_n:] = flat_lin + (1.0 - flat_lin) * ease
            seg = seg * gain[:, None]
    elif (fth := join_feather(r, xfade_n, True)) is not None:
        seg = seg * fth[:, None]
    else:
        _, fin = equal_power(xfade_n)
        if r.get("b_entry_gain_db") is not None:
            # B's incoming fade starts at a floor level (not silence) and
            # ramps up to full through the window - for a join where B
            # should already read as "present" (e.g. at a bass drop) rather
            # than sneaking in from zero. Rescales the same equal-power
            # 0->1 curve onto [floor, 1] so the shape/timing is unchanged,
            # just the starting level.
            floor = db_to_lin(float(r["b_entry_gain_db"]))
            fin = floor + (1.0 - floor) * fin
        seg = seg * fin[:, None]
    return apply_moves(seg, r.get("b_moves"), bar_s, bpb)


def raw_overlap(mode: str, offset_a: int, len_a: int, offset_b: int,
                 xfade_s: float) -> int:
    """Overlap between two placed tracks, BEFORE either side clamps it.

    Deliberately unclamped: each side clamps against its OWN length, and those
    differ whenever one track is shorter than the overlap. Returning one
    pre-clamped value here would quietly change behaviour on exactly those joins.
    """
    if mode == "beatmatch":
        return max(0, (offset_a + len_a) - offset_b)
    return int(float(xfade_s) * SR)


def apply_incoming_edge(y: np.ndarray, r: dict, ov: int, bar_s: float, bpb: int,
                         join_label: str) -> None:
    """Shape the head of the INCOMING track in place (B side of a join).

    Mutates `y`. Shared by the full-mix loop and the single-join renderer so the
    two cannot drift — they did once, and a whole knob (duck_by_b) silently did
    nothing in one of them for it.
    """
    if ov <= 0:
        return
    pretease_n = pretease_samples(r, ov, bar_s, bpb, join_label,
                                  "the real fade-in", "an abrupt jump-in")
    xfade_n = ov - pretease_n
    if pretease_n > 0:                          # early, quiet, highs-only preview of B
        tease = y[:pretease_n]
        tease = biquad_filter(tease, SR, btype="highpass",
                              cutoff_hz=float(r.get("b_pretease_hpf_hz", 800.0)),
                              slope_db_oct=24, zerophase=False)
        top = float(r.get("b_pretease_gain_db", -18.0))
        pf = r.get("b_pretease_feather")
        if pf:   # dB-domain rise from the floor up to b_pretease_gain_db
            fcurve = feather_ramp(pretease_n, float(pf.get("floor_db", -40.0)),
                                  float(pf.get("exp", 1.0)), top_db=top)
            tease = (tease * fcurve[:, None]).astype(np.float32)
        else:
            fcurve = make_curve(CurveShape.EASE_IN_OUT, pretease_n, 0.0, 1.0)
            tease = (tease * db_to_lin(top) * fcurve[:, None]).astype(np.float32)
        y[:pretease_n] = tease
    seg = y[pretease_n:pretease_n + xfade_n]
    seg = apply_b_entry_curve(seg, r, xfade_n, bar_s, bpb)
    y[pretease_n:pretease_n + xfade_n] = seg.astype(np.float32)


def apply_outgoing_edge(y: np.ndarray, r: dict, ov: int, bar_s: float, bpb: int,
                         bpm: float, join_label: str,
                         b_raw: np.ndarray | None = None) -> None:
    """Shape the tail of the OUTGOING track in place (A side of a join).

    `b_raw` is the incoming track BEFORE its own entry curve is applied — the
    sidechain detector wants B's real kick, not B's faded-in version. Pass it
    whenever the join uses duck_by_b.
    """
    if ov <= 0:
        return
    L = len(y)
    pretease_n = pretease_samples(r, ov, bar_s, bpb, join_label,
                                  "A's real fade-out", "an abrupt cutoff")
    xfade_n = ov - pretease_n
    # A stays untouched through the pretease zone (B is only a quiet highs
    # preview there); the real fade-out only covers the last xfade_n samples.
    trig = None
    if r.get("a_moves", {}).get("duck_by_b") and b_raw is not None:
        trig = b_raw[:xfade_n]
    seg = y[L - xfade_n:]
    seg = apply_a_exit_curve(seg, r, xfade_n, bar_s, bpm, bpb, trig)
    y[L - xfade_n:] = seg.astype(np.float32)


def _beats_or_s(cfg: dict, bar_s: float, bpb: int, default_s: float) -> float:
    """Move durations may be given in beats (tempo-relative, preferred) or seconds."""
    if "beats" in cfg:
        return float(cfg["beats"]) * (bar_s / bpb)
    return float(cfg.get("seconds", default_s))


# Moves that ARE how A leaves, rather than something layered on top of it. A
# brake, a spin and a gap all rewrite the last seconds of the outgoing track, so
# they are alternatives to the equal-power fade-out, not additions to it: run them
# after the fade and they land on audio already pulled down to near-silence, where
# a tape stop is 30 dB quieter than it should be and simply is not audible.
# Measured on a real join: with the fade, max delta -36.3 dBFS; without, -6.4.
EXIT_MOVES = ("tape_stop", "backspin", "silence_drop")


def has_exit_move(r: dict) -> bool:
    return any(k in (r.get("a_moves") or {}) for k in EXIT_MOVES)


def exit_move_owns_exit(r: dict) -> bool:
    """True when a brake/spin/gap should REPLACE whatever else fades A out.

    band_swap counts as a fade-out too, which cost a round of debugging: its
    falling curve is exactly 0.0 past each band's handoff point, so a tape stop or
    a silence drop applied afterwards operates on literal zeros and the render
    comes back BITWISE IDENTICAL — the gesture reported as "this knob did nothing"
    on precisely the joins that used band_swap, and worked on the ones that did not.
    An explicit "a_fade": true opts back into stacking them.
    """
    return has_exit_move(r) and r.get("a_fade") is not True


def apply_moves(seg: np.ndarray, moves: dict, bar_s: float, bpb: int,
                 duck_trigger: np.ndarray | None = None) -> np.ndarray:
    """Hands-on gestures, applied AFTER the fades and filters.

    Ordering is fixed and deliberate: stutter, then the gap, then the reverb tail,
    then the platter moves. Each one is the kind of thing that lands ON TOP of a
    finished transition, and a brake or spin has to be last because it rewrites the
    time base of everything before it in its window.

    All of these preserve length, so the caller's write-back is unaffected.
    """
    if not moves:
        return seg
    n0 = len(seg)
    for name in ("tape_stop", "backspin", "silence_drop", "beat_repeat"):
        cfg = moves.get(name)
        if not cfg:
            continue
        want = _beats_or_s(cfg, bar_s, bpb, 1.0)
        if int(want * SR) > n0:
            print(f"  WARNING: a_moves.{name} asks for {want:.1f}s but the window is "
                  f"only {n0 / SR:.1f}s, so moves.py returns the audio untouched and "
                  f"the knob does nothing. Shorten it or widen the crossfade.")
    if (c := moves.get("beat_repeat")):
        seg = mv.beat_repeat(seg, SR, at_frac=float(c.get("at_frac", 0.8)),
                             slice_s=_beats_or_s(c, bar_s, bpb, 0.25),
                             repeats=int(c.get("repeats", 4)),
                             decay_db=float(c.get("decay_db", 0.0)),
                             shrink=bool(c.get("shrink", False)))
    if (c := moves.get("silence_drop")):
        seg = mv.silence_drop(seg, SR, at_frac=float(c.get("at_frac", 0.9)),
                              dur_s=_beats_or_s(c, bar_s, bpb, 0.5),
                              fade_ms=float(c.get("fade_ms", 8.0)))
    if (c := moves.get("reverb_throw")):
        seg = mv.reverb_throw(seg, SR, at_frac=float(c.get("at_frac", 0.85)),
                              source_s=_beats_or_s(c, bar_s, bpb, 0.5),
                              decay_s=float(c.get("decay_s", 3.0)),
                              wet_db=float(c.get("wet_db", -8.0)),
                              damp_hz=float(c.get("damp_hz", 6000.0)),
                              kill_dry=bool(c.get("kill_dry", False)))
    if (c := moves.get("reverb_freeze")):
        seg = mv.reverb_freeze(seg, SR, at_frac=float(c.get("at_frac", 0.7)),
                               source_s=_beats_or_s(c, bar_s, bpb, 0.3),
                               hold_s=float(c.get("hold_s", 4.0)),
                               decay_s=float(c.get("decay_s", 6.0)),
                               wet_db=float(c.get("wet_db", -6.0)),
                               kill_dry=bool(c.get("kill_dry", True)))
    if duck_trigger is not None and (c := moves.get("duck_by_b")):
        seg = mv.sidechain_duck(seg, duck_trigger, SR,
                                depth_db=float(c.get("depth_db", -6.0)),
                                attack_ms=float(c.get("attack_ms", 5.0)),
                                release_ms=float(c.get("release_ms", 180.0)),
                                trigger_lpf=c.get("trigger_lpf", 150.0))
    if (c := moves.get("backspin")):
        seg = mv.backspin(seg, SR, _beats_or_s(c, bar_s, bpb, 1.0),
                          accel=float(c.get("accel", 3.0)),
                          gain_db=float(c.get("gain_db", -3.0)))
    if (c := moves.get("tape_stop")):
        seg = mv.tape_stop(seg, SR, _beats_or_s(c, bar_s, bpb, 1.5),
                           curve=float(c.get("curve", 2.0)),
                           end_gain_db=float(c.get("end_gain_db", -60.0)))
    return seg


def apply_a_exit_curve(seg: np.ndarray, r: dict, xfade_n: int, bar_s: float,
                        bpm: float, bpb: int = 4,
                        duck_trigger: np.ndarray | None = None) -> np.ndarray:
    """Shape the OUTGOING track's overlap window (A side of a join).

    `seg` may be a VIEW into the track buffer, and the a_fade_tail_s branch
    mutates it in place while the other branches return a fresh array. Both are
    correct because the caller assigns the result back; do NOT defensively copy
    at the top, which would change which of those two things happens.
    """
    if r.get("a_lpf_close"):                        # A's highs roll off as it leaves
        c0, c1 = r["a_lpf_close"]
        seg = time_varying_filter(seg, SR, "lowpass",
                                  piecewise_cutoff([[0.0, float(c0)], [1.0, float(c1)]]))
    elif r.get("a_lpf"):
        seg = time_varying_filter(seg, SR, "lowpass", piecewise_cutoff(LPF))
    if r.get("a_echo"):                             # tempo-synced delay throw on exit
        e = r["a_echo"]
        dly = float(e.get("beats", 1.0)) * 60.0 / bpm
        seg = feedback_delay(seg, SR, dly, float(e.get("feedback", 0.4)),
                             wet_db=float(e.get("wet_db", -6.0)),
                             high_cut_hz=float(e.get("high_cut", 6000.0)),
                             low_cut_hz=float(e.get("low_cut", 150.0)))
    if exit_move_owns_exit(r):
        # Deliberately first: neither band_swap nor the equal-power fade may run,
        # because either one silences A before the gesture is applied to it.
        pass
    elif r.get("band_swap"):
        seg = apply_band_swap(seg, r["band_swap"], xfade_n, bar_s, rising=False)
    elif r.get("a_fade") is False:
        # A plays at its own, unmodified level right up to the join - no
        # synthetic fade-out. For a join where A already has its own real
        # fade-out/decay in the source, or where only B's own entrance
        # should shape the transition.
        if r.get("a_flat_gain_db") is not None:
            # Mirror of b_flat_gain_db, for the other side: still no fade
            # CURVE (constant level, not a ramp), but A sits at this fixed
            # attenuation for the whole overlap window instead of its raw
            # 0 dB - for when A (playing at full strength) buries B during
            # the shared window. Needed whenever a_fade:false is used to let
            # A run to its own ending over a quiet stretch of B: per-segment
            # LUFS normalisation equalises the two tracks' AVERAGE levels, so
            # A ends up dominating wherever B happens to dip below its own
            # average (a breakdown/valley) by exactly that dip's depth.
            flat_lin = db_to_lin(float(r["a_flat_gain_db"]))
            gain = np.full(seg.shape[0], flat_lin, dtype=np.float32)
            attack_s = r.get("a_flat_gain_attack_s")
            if attack_s:
                # Ease down INTO the attenuation over the first attack_s
                # seconds rather than stepping to it at the moment B enters -
                # a hard step at exactly the instant the other track arrives
                # reads as A being yanked down rather than B arriving.
                attack_n = min(seg.shape[0], int(float(attack_s) * SR))
                if attack_n > 0:
                    _, ease = equal_power(attack_n)
                    gain[:attack_n] = 1.0 - (1.0 - flat_lin) * ease
            seg = seg * gain[:, None]
        if r.get("a_fade_tail_s"):
            # Still no fade across most of the window, but the last
            # a_fade_tail_s seconds ease out instead of hard-stopping when
            # the source audio simply ends - avoids an abrupt full-level
            # cutoff while keeping A present/unmodified for the rest of the
            # long overlap (e.g. a "layer" join with a_fade:false).
            tail_n = min(xfade_n, int(float(r["a_fade_tail_s"]) * SR))
            if tail_n > 0:
                _, tail_fade = equal_power(tail_n)
                tail_gain = 1.0 - tail_fade
                seg[-tail_n:] = seg[-tail_n:] * tail_gain[:, None]
    elif (fth := join_feather(r, xfade_n, False)) is not None:
        seg = seg * fth[:, None]
    else:
        fout, _ = equal_power(xfade_n)
        seg = seg * fout[:, None]
    return apply_moves(seg, r.get("a_moves"), bar_s, bpb, duck_trigger)


def load_norm(path: Path, target_lufs: float, clamp_db: float, peak_ceiling: float):
    gate.enter()          # one-off per-project scripts wait their turn here too
    a, sr_in = sf.read(str(path), dtype="float32", always_2d=True)
    if a.shape[1] == 1:
        a = np.repeat(a, 2, axis=1)
    if sr_in != SR:
        a = soxr.resample(a, sr_in, SR, quality="VHQ")
    g = normalize_gain_db(a, SR, target_lufs=target_lufs)
    g = float(np.clip(g, -clamp_db, clamp_db))
    peak_db = 20.0 * np.log10(float(np.max(np.abs(a))) + 1e-12)
    g = min(g, peak_ceiling - peak_db)
    a = (a * db_to_lin(g)).astype(np.float32)
    return a, g


def regular_grid(analysis: dict) -> np.ndarray:
    """Robust per-track downbeat grid (seconds): phase from first detected downbeat,
    spacing from the median bar length — immune to per-downbeat detection jitter."""
    db = np.asarray(analysis["downbeats_s"], dtype=np.float64)
    dur = float(analysis["duration_s"])
    if len(db) >= 2:
        bar = float(np.median(np.diff(db)))
        phase = float(db[0]) % bar
    else:
        bpb = int(analysis.get("beats_per_bar", 4))
        bar = bpb * 60.0 / float(analysis["tempo_bpm"])
        phase = float(db[0]) if len(db) else 0.0
    n = int(np.floor((dur - phase) / bar)) + 1
    return phase + np.arange(max(n, 2)) * bar


def timewarp_to_grid(y: np.ndarray, grid_s: np.ndarray, master_s: np.ndarray):
    """Warp track `y` so its bar grid `grid_s` lands on master downbeats `master_s`
    (same length). Intro before the first downbeat and outro after the last are
    stretched at the adjacent bar's ratio. Returns (warped_audio, out_first_db_s)
    where out_first_db_s is the first downbeat's time within the warped buffer."""
    n_in = len(y)
    g = grid_s * SR                                  # input sample positions
    m = (master_s - master_s[0])                     # local master timeline (s, from 0)
    # ratios per bar (output/input)
    r0 = (m[1] - m[0]) / (grid_s[1] - grid_s[0])
    rl = (m[-1] - m[-2]) / (grid_s[-1] - grid_s[-2])
    out_db = m + (grid_s[0] * r0)                    # first downbeat at grid_s[0]*r0
    out_first = float(out_db[0])
    pts = [(0, 0)]
    for j in range(len(g)):
        pts.append((int(round(g[j])), int(round(out_db[j] * SR))))
    tail_in = n_in
    tail_out = out_db[-1] * SR + (n_in - g[-1]) * rl
    pts.append((int(tail_in), int(round(tail_out))))
    # enforce strictly increasing, clamp to track length
    clean = []
    for ix, ox in pts:
        ix = min(max(ix, 0), n_in)
        if clean and ix <= clean[-1][0]:
            continue
        if clean and ox <= clean[-1][1]:
            ox = clean[-1][1] + 1
        clean.append((ix, ox))
    warped = rb_io.timemap_stretch(y, SR, clean).astype(np.float32)
    return warped, out_first



class Timeline(NamedTuple):
    """Everything the mixing stage needs, already placed on the output timeline.

    Split out so a caller that wants ONE join (candidate A/B testing) can get the
    same warped buffers and offsets the full render uses, instead of trying to
    re-derive them from two files. It cannot be re-derived: a track's warp depends
    on the master grid of its whole run, and its offset on the cursor accumulated
    through every preceding track. Preparing the whole timeline and then rendering
    a single join is the only way to get bit-identical results — and with a warm
    warp cache it costs about 40 s for a two-hour mix, so it is cheap enough."""
    tracks_spec: list
    trans: list
    n: int
    modes: list
    bpb: int
    bm_idx: list
    warped: list
    offset: list
    lengths: list
    total: int
    local_bpm: object          # callable(join_i) -> float
    cache_hits: int


def prepare_timeline(spec: dict, args, used: Path, adir: Path,
                      cache_dir: Path | None) -> Timeline:
    """Load, trim, warp and place every track. No mixing, no output."""
    gate.enter(heavy=True)
    tracks_spec = spec["tracks"]
    trans = spec["transitions"]
    n = len(tracks_spec)
    assert len(trans) == n - 1, "transitions must be tracks-1"

    bm = spec.get("beatmatch", {})
    bpb = int(bm.get("beats_per_bar", 4))
    default_xbars = int(bm.get("xfade_bars", 16))
    anchors = sorted(bm.get("tempo_anchors", []), key=lambda a: a["track"])

    modes = [t.get("mode", "blend") for t in trans]
    # a track is "beatmatched" (warped) if it touches any beatmatch join
    is_bm = [False] * n
    for i, mode in enumerate(modes):
        if mode == "beatmatch":
            is_bm[i] = is_bm[i + 1] = True

    for i, r in enumerate(trans):
        if r.get("feather") and not r.get("band_swap") and r.get("fade") != "feather":
            print(f'  WARNING: join {i}->{i + 1} has "feather" but no band_swap, so it is '
                  f'IGNORED (plain fade). Add "fade": "feather" to use it.')

    print("Loading + normalising tracks ...")
    audio, ana, grids = [], [], []
    for idx, ts in enumerate(tracks_spec):
        p = used / ts["file"]
        y, gdb = load_norm(p, args.target_lufs_seg, args.lufs_clamp_db, args.peak_ceiling)
        a = json.loads((adir / (Path(ts["file"]).stem + ".json")).read_text())
        grid = regular_grid(a)
        # b_entry_bar (from the INCOMING join): skip this track's intro so it enters
        # on a groove/phrase downbeat instead of its ambient head. Trim audio+grid.
        b_entry = int(trans[idx - 1].get("b_entry_bar", 0)) if idx > 0 else 0
        if b_entry > 0 and b_entry < len(grid) - 1:
            cut = int(grid[b_entry] * SR)
            y = y[cut:].copy()
            grid = grid[b_entry:] - grid[b_entry]
        # a_trim_bar (from the OUTGOING join): cut this track's usable tail short —
        # leave on its plateau instead of riding its own recorded fade-out.
        a_trim = int(trans[idx].get("a_trim_bar", 0)) if idx < n - 1 else 0
        if a_trim > 0 and a_trim < len(grid) - 1:
            cut = int(grid[a_trim] * SR)
            y = y[:cut].copy()
            grid = grid[:a_trim + 1]
        # a_loop MAKES material, so the grid has to grow with it or every later
        # offset is wrong. It runs AFTER a_trim_bar on purpose: a_trim_bar picks the
        # exit point in the SOURCE, and the reloop then holds on that chosen tail.
        # (Looping first and trimming afterwards would just cut the loop straight
        # back off, which is what it did before this ordering was fixed.)
        loop_cfg = trans[idx].get("a_loop") if idx < n - 1 else None
        if loop_cfg:
            bar_len = float(np.median(np.diff(grid))) if len(grid) > 2 else 2.0
            loop_bars = float(loop_cfg.get("bars", 4))
            times = int(loop_cfg.get("times", 1))
            xb = loop_cfg.get("crossfade_beats")
            xms = float(xb) * bar_len / bpb * 1000.0 if xb is not None else float(loop_cfg.get("crossfade_ms", 20.0))
            y = mv.loop_tail(y, SR, loop_s=loop_bars * bar_len, times=times,
                             crossfade_ms=xms, preroll=xb is not None)
            grid = np.concatenate([grid, grid[-1] + bar_len * np.arange(
                1, int(round(loop_bars * times)) + 1)])
        loop_note = f" loop{loop_cfg.get('bars', 4)}x{loop_cfg.get('times', 1)}" if loop_cfg else ""
        print(f"  {ts['file'][:44]:44s} {len(y)/SR:6.1f}s norm {gdb:+5.1f}dB "
              f"bars={len(grid)-1} {'BM' if is_bm[idx] else 'blend'}"
              f"{f' +entry@bar{b_entry}' if b_entry else ''}"
              f"{f' trim@bar{a_trim}' if a_trim else ''}"
              f"{loop_note}")
        audio.append(y); ana.append(a); grids.append(grid)

    # Grid provenance (print only - never changes the render). regular_grid() trusts
    # the analysis downbeats; unrefit detector grids have been off by up to 0.4% /
    # 217 ms on real tracks. grid_refit.py rewrites them from the kicks and leaves "grid_fit".
    for idx in range(n):
        if not is_bm[idx]:
            continue
        gf = ana[idx].get("grid_fit")
        if gf is None:
            print(f"  WARNING grid not refit from the kicks: {tracks_spec[idx]['file'][:50]} "
                  f"- run dj-mix grid-refit --project '{spec['project']}'")
        elif gf.get("no_grid"):
            print(f"  WARNING no usable beat grid (grid_refit no_grid): {tracks_spec[idx]['file'][:50]} "
                  f"- join it with mode blend or drop it")

    # ---- master grid(s) over each beatmatched run ----------------------------
    # bars_i is intrinsic to each track (downbeat count - 1), independent of tempo,
    # so master start-bar of every beatmatched track is known up front (no circularity).
    # A "run" is a maximal stretch of CONSECUTIVE tracks joined only by "beatmatch"
    # transitions. Two bm tracks can still both have is_bm=True while belonging to
    # different runs - e.g. a non-bm "blend" breather track (native tempo, not
    # warped) sitting between them - so each run gets its own independent bar/tempo
    # curve; runs never share bar numbering (would otherwise collide in one array).
    bm_idx = [i for i in range(n) if is_bm[i]]
    start_bar = {}
    run_of = {}
    run_master = {}       # run_id -> master downbeat-time array (s, local to that run)
    run_bpm_curve = {}    # run_id -> bpm per bar (s, local to that run)
    if bm_idx:
        b = 0
        rid = -1
        run_tracks = []  # (i, bars_i) accumulated for the CURRENT run

        def _flush_run(run_tracks, rid):
            if not run_tracks:
                return
            total_bars = start_bar[run_tracks[-1][0]] + run_tracks[-1][1] + 1
            ax = [start_bar[a["track"] - 1] for a in anchors if (a["track"] - 1) in run_of and run_of[a["track"] - 1] == rid]
            ay = [float(a["bpm"]) for a in anchors if (a["track"] - 1) in run_of and run_of[a["track"] - 1] == rid]
            if not ax:
                ax, ay = [0], [128.0]
            bars = np.arange(total_bars + 2)
            bpm_curve = np.interp(bars, ax, ay)
            bar_len = bpb * 60.0 / bpm_curve
            run_master[rid] = np.concatenate([[0.0], np.cumsum(bar_len)])
            run_bpm_curve[rid] = bpm_curve

        for k, i in enumerate(bm_idx):
            is_run_start = (k == 0) or (bm_idx[k] != bm_idx[k - 1] + 1) or (modes[bm_idx[k - 1]] != "beatmatch")
            if is_run_start:
                _flush_run(run_tracks, rid)
                rid += 1
                b = 0
                run_tracks = []
            run_of[i] = rid
            start_bar[i] = b
            bars_i = len(grids[i]) - 1
            run_tracks.append((i, bars_i))
            if k < len(bm_idx) - 1:
                j = bm_idx[k + 1]
                continues_run = (j == i + 1) and (modes[i] == "beatmatch")
                if continues_run:
                    xb = int(trans[i].get("xfade_bars", default_xbars))
                    xb += int(trans[i].get("b_pretease_bars", 0))
                    xb = min(xb, bars_i - 1)
                    b += bars_i - xb
        _flush_run(run_tracks, rid)

    # ---- place every track on the output timeline ---------------------------
    warped = [None] * n
    out_first = [0.0] * n      # first-downbeat time inside each (warped) buffer
    rel_grid = [None] * n      # each track's downbeats inside its own placed buffer (s)
    offset = [0] * n           # output sample offset per track
    base_time_by_run = {}      # run_id -> output time (s) of that run's bar 0

    cur = 0
    cache_hits = 0
    for i in range(n):
        if is_bm[i]:
            rid = run_of[i]
            master = run_master[rid]
            sb = start_bar[i]
            mseg = master[sb: sb + len(grids[i])]
            mseg_rel = mseg - mseg[0]
            b_entry = int(trans[i - 1].get("b_entry_bar", 0)) if i > 0 else 0
            a_trim = int(trans[i].get("a_trim_bar", 0)) if i < n - 1 else 0
            key = extra = None
            vari = tracks_spec[i].get("warp") == "varispeed"
            if vari:                                # deterministic, so never cached
                cached = None
            elif cache_dir is not None:
                extra = (f"entry={b_entry}|trim={a_trim}|lufs={args.target_lufs_seg}|"
                         f"clamp={args.lufs_clamp_db}|peak={args.peak_ceiling}")
                key = warp_cache_key(source_path=used / tracks_spec[i]["file"], sr=SR,
                                      extra=extra, target_grid_rel=mseg_rel,
                                      source_grid=grids[i])
                cached = load_cached_warp(cache_dir, key)
            else:
                cached = None
            if cached is not None:
                warped[i] = cached
                r0 = (mseg_rel[1] - mseg_rel[0]) / (grids[i][1] - grids[i][0])
                out_first[i] = float(grids[i][0] * r0)  # mseg_rel[0] is always 0
                cache_hits += 1
            elif vari:
                warped[i], out_first[i], dev = perform.varispeed_to_grid(audio[i], grids[i], mseg, SR)
                print(f"  varispeed {tracks_spec[i]['file'][:44]:44s} up to {dev * 100:.1f}% "
                      f"= {12 * np.log2(1 + dev):.2f} semitones"
                      f"{'  WARNING over 4%: audible pitch change' if dev > MAX_VARISPEED else ''}")
            else:
                warped[i], out_first[i] = timewarp_to_grid(audio[i], grids[i], mseg)
                if cache_dir is not None:
                    save_cached_warp(cache_dir, key, warped[i], SR)
            rel_grid[i] = out_first[i] + mseg_rel
            if rid not in base_time_by_run:
                # first track of this run: anchor its entrance at the running cursor
                # (same mechanism as the very first beatmatched track ever - just
                # re-triggered per run, so a blend bridge track's real elapsed time
                # correctly pushes the next run's start forward instead of being
                # ignored by bar-only math).
                base_time_by_run[rid] = cur / SR
            off = int(round((base_time_by_run[rid] + master[sb] - out_first[i]) * SR))
            offset[i] = off
            cur = off + len(warped[i])
            # If the NEXT track hands off via a "blend" transition (not another bm
            # track continuing this run's bar math), that overlap was never
            # subtracted anywhere - the bar-based run math only accounts for
            # overlaps between consecutive bm tracks. Do it here so the next
            # (non-bm) track's xfade_s actually lands inside this track's tail
            # instead of starting right after it with near-zero real overlap.
            if i < n - 1 and modes[i] != "beatmatch":
                xf = float(trans[i].get("xfade_s", 24))
                cur = max(cur - int(xf * SR), off + 1)
        else:
            warped[i] = audio[i]
            offset[i] = cur
            rel_grid[i] = np.asarray(grids[i], dtype=float)
            # advance cursor by this track minus the NEXT join's overlap (seconds)
            if i < n - 1:
                xf = float(trans[i].get("xfade_s", 24))
                cur += max(len(warped[i]) - int(xf * SR), 1)

    for i in range(n):
        for o in tracks_spec[i].get("low_out", []):
            entry = int(trans[i - 1].get("b_entry_bar", 0)) if i > 0 else 0
            a, b = float(o["at_bar"]) - entry, float(o["at_bar"]) + float(o["bars"]) - entry
            if a < 0 or b > len(rel_grid[i]) - 1:
                print(f"  WARNING: low_out at bar {o['at_bar']} of {tracks_spec[i]['file'][:44]} "
                      f"lies outside the part that is used - skipped")
                continue
            at = lambda x: int(round(np.interp(x, np.arange(len(rel_grid[i])), rel_grid[i]) * SR))
            if not warped[i].flags.writeable:
                warped[i] = warped[i].copy()
            perform.take_low_out(warped[i], at(a), at(b), at(a + float(o.get("out_bars", 0))) - at(a),
                                 at(b) - at(b - float(o.get("in_bars", 0))), SR, float(o.get("hz", 150)))

    # The very first beatmatched track's own out_first (its warped buffer's
    # lead-in before its first downbeat) can exceed base_time, producing a
    # negative offset - harmless in a normal full mix (which usually
    # opens on a blend-mode track, so cur > 0 by the time the grid starts),
    # but real when a spec opens directly on a beatmatch track (e.g. a
    # standalone mini-assembly used for A/B testing a join in isolation).
    # Shift every offset so the earliest one lands at sample 0.
    min_offset = min(offset)
    if min_offset < 0:
        offset = [o - min_offset for o in offset]

    if args.dump_offsets:
        # abs_downbeats_s: where each track's downbeats really land in the output
        # (master grid for a beatmatched track, its own grid for a native one) -
        # what an overlay needs to beat-lock onto the mix without re-deriving the
        # per-run master timeline.
        real = [{"i": i, "file": tracks_spec[i]["file"], "abs_start_s": offset[i] / SR,
                 "abs_downbeats_s": [round(offset[i] / SR + float(t), 4) for t in rel_grid[i]]
                 if rel_grid[i] is not None else None}
                for i in range(n)]
        Path(args.dump_offsets).write_text(json.dumps(real, indent=2, ensure_ascii=False))
        print(f"  real offsets -> {args.dump_offsets}")

    def local_bpm(join_i: int) -> float:
        """Master BPM near join_i (uses the incoming track's start bar)."""
        nxt = join_i + 1
        if nxt in start_bar:
            curve = run_bpm_curve[run_of[nxt]]
            return float(curve[min(start_bar[nxt], len(curve) - 1)])
        return 128.0

    lengths = [len(w) for w in warped]
    total = max(offset[i] + lengths[i] for i in range(n))
    return Timeline(tracks_spec=tracks_spec, trans=trans, n=n, modes=modes, bpb=bpb,
                    bm_idx=bm_idx, warped=warped, offset=offset, lengths=lengths,
                    total=total, local_bpm=local_bpm, cache_hits=cache_hits)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True, help="Arc-spec JSON path")
    ap.add_argument("--output", required=True)
    ap.add_argument("--target-lufs-seg", type=float, default=-16.0)
    ap.add_argument("--lufs-clamp-db", type=float, default=12.0)
    ap.add_argument("--peak-ceiling", type=float, default=-1.0)
    ap.add_argument("--headroom-db", type=float, default=-2.5)
    ap.add_argument("--cache-dir", default=None,
                     help="Warp cache dir (default: <project>/renders/.warp_cache). "
                          "Skips the expensive rubberband stretch for any track whose "
                          "own local target bar-duration curve hasn't changed since the "
                          "last run, even if earlier transitions shifted its absolute "
                          "output time. Pass --no-cache to disable.")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--ignore-locks", action="store_true",
                     help="Render even if a join that was picked by ear has changed.")
    ap.add_argument("--dump-offsets", default=None,
                     help="Write each track's real absolute output start time (s) "
                          "to this JSON path, for verifying against playback.")
    args = ap.parse_args()
    gate.enter(heavy=True)

    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    # Joins picked by ear (join_bench.py) must not drift when a spec is rebuilt.
    if not args.ignore_locks and (bad := join_lock.broken(spec)):
        for k, x, d in bad:
            print(f"  join {k} is LOCKED to \"{x['choice']}\" ({x['why']}) but differs in: {', '.join(d)}")
        sys.exit("stopped: `dj-mix join-bench apply --spec ...` restores them, `free` releases one "
                 "(only when the listener asks), --ignore-locks renders anyway")
    proj = ROOT / "projects" / spec["project"]
    used = proj / spec.get("tracks_dir", "tracks/used")
    adir = proj / "analysis"
    cache_dir = None if args.no_cache else Path(args.cache_dir or (proj / "renders" / ".warp_cache"))
    tl = prepare_timeline(spec, args, used, adir, cache_dir)
    tracks_spec, trans, n, modes, bpb = tl.tracks_spec, tl.trans, tl.n, tl.modes, tl.bpb
    bm_idx, warped, offset = tl.bm_idx, tl.warped, tl.offset
    lengths, total, local_bpm, cache_hits = tl.lengths, tl.total, tl.local_bpm, tl.cache_hits
    out = np.zeros((total, 2), dtype=np.float32)

    print("Mixing timeline ...")
    for i in range(n):
        y = warped[i]
        L = lengths[i]
        if i > 0:                                   # incoming edge (B side of join i-1)
            ov = min(raw_overlap(modes[i - 1], offset[i - 1], lengths[i - 1],
                                 offset[i], trans[i - 1].get("xfade_s", 24)), L)
            apply_incoming_edge(y, trans[i - 1], ov,
                                bpb * 60.0 / local_bpm(i - 1), bpb, f"{i - 1}->{i}")
        if i < n - 1:                               # outgoing edge (A side of join i)
            ov = min(raw_overlap(modes[i], offset[i], L,
                                 offset[i + 1], trans[i].get("xfade_s", 24)), L)
            bpm = local_bpm(i)
            # warped[i+1] is still live here — it is only released after track i+1
            # is accumulated — so B's untouched audio is available as the trigger.
            apply_outgoing_edge(y, trans[i], ov, bpb * 60.0 / bpm, bpb, bpm,
                                f"{i}->{i + 1}", warped[i + 1])
        out[offset[i]:offset[i] + L] += y
        warped[i] = None
        gc.collect()

    out = (out * db_to_lin(args.headroom_db)).astype(np.float32)
    peak = float(np.abs(out).max())
    peak_db = 20.0 * np.log10(peak + 1e-12)

    outp = Path(args.output)
    outp.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(outp), out, SR, subtype="PCM_24")
    dur = total / SR
    print(f"\n✓ {outp}\n  Duration {dur:.1f}s ({dur/60:.1f} min)  peak {peak_db:+.2f} dBFS")
    n_bm = sum(1 for m in modes if m == "beatmatch")
    print(f"  beatmatched joins: {n_bm}/{len(modes)}   blend joins: {len(modes)-n_bm}")
    if cache_dir is not None:
        n_warp = sum(tracks_spec[i].get("warp") != "varispeed" for i in bm_idx)
        print(f"  warp cache: {cache_hits}/{n_warp} tracks reused unchanged "
              f"({cache_dir})")

    log = {
        "event": "output", "task_id": f"{spec.get('mix_name','mix')}_assembly_bm",
        "output_path": str(outp),
        "params": {
            "mix_name": spec.get("mix_name"), "n_tracks": n,
            "duration_s": round(dur, 3), "peak_dbfs": round(peak_db, 2),
            "per_segment_lufs": args.target_lufs_seg, "headroom_db": args.headroom_db,
            "beatmatch_joins": n_bm, "blend_joins": len(modes) - n_bm,
            "note": "beatmatch assembler; master-grid timemap warp; per-segment LUFS; no limiter",
        },
        "ts": datetime.datetime.now().astimezone().isoformat(),
    }
    log_choice(log)
    print("  logged → data/mix_choices.jsonl")


if __name__ == "__main__":
    main()
