#!/usr/bin/env python3
"""Generate several versions of ONE join, characterise each, and flag the broken ones.

    dj-mix candidates \
        --spec 'projects/<P>/recipes/configs/<mix>_arc_spec.json' --join 12

    # or drive the sweep yourself
    ... --join 12 \
        --candidate 'long:xfade_bars=32' \
        --candidate 'bloom:b_hpf_open=[400,20]' \
        --candidate 'duck:band_swap={"low":{"at_frac":0.35,"span_bars":4,"steps":3}}'

What this does, and what it deliberately does NOT do
----------------------------------------------------
It renders several versions of one join, says what each one IS, and flags the ones
that are measurably broken. It does not pick a winner.

That is a correction of how this tool first worked. It used to sum its metrics into
one score and rank by it — and every metric measures DEPARTURE from the two tracks
playing on their own, so the ranking was really "how invisible is this join". That
penalises every deliberate gesture by construction: a silence drop was ranked last
precisely because the next hit landed harder, which is the whole point of a silence
drop. Worse, the statistics were robust medians over a window tens of seconds long,
so a backspin and a 1.4 s gap both measured identical to doing nothing.

So the two jobs are now separate:

DEFECTS — thresholded, and a reason to reject a candidate, never to rank it:
  low_pileup    sub-150 Hz energy above what either track has alone. Two kicks
                stacking; the most common thing that actually ruins a join.
  peak_excess   transient peak above either track's own peak — headroom eaten by
                constructive summing.
  rms_hole      a level hole that SUSTAINS (1 s rolling median, so the tracks'
                own quiet bars cannot trigger it).
  rms_bias      the whole overlap sitting low or high against the reference.

LOW COEXISTENCE — how many seconds both tracks occupy the low band together. This
is the seam: two kicks at once is what makes a transition audible, and clearing it
is why band_swap exists. A plain crossfade holds both low ends for 15.3 s where a
3-bar band_swap low handoff holds them for 1.9 s. Reported always; a defect only
when both tracks are actually percussive, since two drones overlapping is fine.

ENERGY PAIRING — where each track's energy is HEADED across the join, and whether
the two directions complement. This is the judgement a DJ makes when setting cue
points, and it is about direction rather than level: a falling A handing to a
rising B is the classic handover, both falling drops the floor out, a rising B
under a plateau A gets buried. It is also the gap in check_entry_energy.py, which
asks whether B has ARRIVED and passed all 14 joins of a real mix while one of them
brought a track in 1.7 dB below its peak and then let it fall 7 dB across a 45 s
overlap. Level was never the question.

CHARACTER — what the candidate is, read off the knobs, so candidates can be
compared by intent: "A brakes to a halt", "everything cuts, then B lands", "3-band
handoff", "A ducks around B's kick". Each is also reported as a delta against the
as-is render, which is what confirms the change actually landed rather than being
swallowed somewhere in the chain.

Every band_swap number is derived from the pair being joined, never typed in:
low_hz from max(rep_hz)*1.75 (a real resonance fingerprint, ~18 s and cached per
track), high_hz from min(centroid)*0.55. If the fingerprint cannot be produced the
band_swap candidate is SKIPPED rather than given a plausible-looking default.

HARMONIC CLASH — the band_swap candidate's mid blend is shaped by a
MEASUREMENT of the two overlap regions, not by the whole-track key labels (which on
techno are barely above chance: key_confidence 0.054-0.086 vs 0.042 for a coin
flip). harmonic_clash.measure_join reads A's exit bars and B's entry bars exactly
as the spec overlaps them, and per bar in the 150 Hz-2.5 kHz band measures how
much sustained pitched material each side holds (HPSS harmonic share x sharp-
partial share x chroma stability, gated at -27 dB) and, where both are tonal, the
dissonance the pair ADDS (interval-class roughness of the two chroma profiles
minus each side's own). Each join is classed no_clash / compatible_tonal /
clashing, with the exact clash bars; derive_choreography then makes the mid blend
14 bars, long (16-32), or short and placed in the longest clash-free run, and in
every case keeps it off individual clash bars. Key distance is a +-2 bar tie-
breaker scaled by key_confidence. Crossovers (110-150 Hz / 2-3 kHz) and the
staggered low/high handoffs are unchanged. Thresholds and their calibration are
documented in harmonic_clash.py; run it alone with --all to see every join.

Neither of those can hear whether the two tracks belong together, whether a
measured clash is expressive or ugly, or whether a hole is a deliberate breakdown. Every
candidate's audio is written out because choosing is still a listening job.

JOIN DESIGN LIBRARY — reusable functions for a per-project builder (procedure in
the "JOIN DESIGN" block comment below):
  play_ranges(spec)                     entry/exit source bars of every track
  per_bar_levels(spec, i, key, mode)    per-bar band level vs the track median
  measure_sides(spec, k, a_exit, b0)    A's tail break, B's drums-only head, brightness
  choose_idea(sides, clash_cls)         one idea per pair + wanted overlap bars
  pick_bass_swap_bar(Al, Bl, X, frac)   bar of the one-bar bass swap
  continuity_risk(aR, bR, h)            hole-risk bars if the handover ends at h
  design_join(spec, k, room_a, room_b, feather=FEATHER_DEFAULT)
                                        -> (transition fields, notes, info)
  valley_join(spec, k, room_a)          deliberate valley
  FEATHER_DEFAULT = {"floor_db": -40, "exp": 1.0}
They never write files.

Known blind spot: the metrics are about LEVEL and ENERGY, so a purely TIMBRAL
change barely moves them — a_lpf_close produces different audio while measuring the
same. Two candidates measuring alike means "cannot tell these apart", not "these
are the same".
"""
from __future__ import annotations

import argparse
import copy
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import soundfile as sf

from dj_mix.mix import harmonic_clash as hclash
from dj_mix.mix.assemble_beatmatch import (
    ROOT,
    SR,
    band_handoff_gain,
    equal_power,
    prepare_timeline,
)
from dj_mix.mix.render_join import affects_placement, render_join

FRAME = int(0.4 * SR)      # 400 ms analysis window
HOP = int(0.1 * SR)
LOW_HZ = 150.0

# A join is REJECTED for one of these, not scored down for it. Each is a specific
# way a transition is broken, with a threshold past which it is a real problem
# rather than a matter of taste.
DEFECTS = {
    "low_pileup":   (3.0,  "two low ends stacking"),
    "peak_excess":  (4.0,  "headroom eaten by constructive summing"),
    "rms_hole":     (-9.0, "sustained level hole"),
    "rms_bias":     (3.0,  "whole overlap ducking or piling up"),
}

def frames(x: np.ndarray):
    """Mono 400ms frames, 100ms hop, plus each frame's start time."""
    m = x.mean(axis=1) if x.ndim > 1 else x
    n = 1 + max(0, (len(m) - FRAME) // HOP)
    idx = np.arange(n) * HOP
    return np.stack([m[i:i + FRAME] for i in idx]) if n else np.zeros((0, FRAME)), idx / SR


def db(x: float) -> float:
    return 20.0 * np.log10(x) if x > 1e-12 else -120.0


def landed(cand: np.ndarray, base: np.ndarray) -> str:
    """How much this candidate actually differs from the as-is join, and where.

    This replaced an attempt to detect gaps/hits by comparing the mix against a
    scalar reference level. That does not work: music is full of level variation,
    so every quiet bar registered as a "gap" and the description drowned in noise
    that had nothing to do with the candidate. Differencing against the baseline
    render asks the question that actually matters — did the change land, how big
    is it, and over what stretch — and it is how the fade-ordering bug was found
    (a tape stop measuring -36 dB instead of -6 dB was inaudible).
    """
    n = min(len(cand), len(base))
    if n == 0:
        return "not comparable"
    d = np.abs(cand[:n] - base[:n]).max(axis=1)
    nz = np.where(d > 0)[0]
    if not len(nz):
        return "IDENTICAL to as-is — this knob did nothing"
    span = (nz[-1] - nz[0]) / SR
    return (f"{db(float(d.max())):+.0f}dB over {span:.1f}s "
            f"from {nz[0] / SR:.0f}s")


def low_coexist_s(r: dict, overlap_s: float, bar_s: float) -> float:
    """Seconds where BOTH tracks substantially occupy the low band at once.

    This is the seam. Two kicks and two basslines sounding together is what makes
    a listener notice a transition, and clearing it is the entire reason band_swap
    exists — so the number to watch is how long the double-kick lasts, not how
    fast anything moves.

    Three rate-based formulations were tried first and all of them were wrong in
    the same way: they measured the smoothness of the control curves, and by that
    standard a plain equal-power crossfade scores best while actually being the
    muddiest thing available, because it leaves both low ends fully overlapped for
    the whole window. Mud is a property of what is simultaneously present, not of
    how quickly anything changes, so no rate can see it. The measured contrast:

        plain crossfade        15.3 s of both kicks
        band_swap, 3-bar low    1.9 s
        band_swap, 1-bar low    0.6 s

    and `steps` barely moves it (1.9 s at 3 steps, 2.9 s at 16), which is right —
    a staircase is a stylistic choice about how the handoff feels under the hand,
    not the thing that hides the seam. Span is what hides the seam.

    Computed from the gain curves, which are exact and free. Measuring it from the
    rendered audio does not work: inside the overlap a band carries
    |A|^2*(1-g)^2 + |B|^2*g^2, so when the two tracks hold similar energy there the
    total barely moves however the handover is choreographed.
    """
    n = 4000
    per_s = n / max(overlap_s, 1e-6)
    bw = r.get("band_swap")
    if bw:
        b = bw.get("low", {})
        span = max(1, int(float(b.get("span_bars", 2.0)) * bar_s * per_s))
        g = band_handoff_gain(n, float(b.get("at_frac", 0.5)), span,
                              rising=True, steps=b.get("steps"))
    elif r.get("b_fade") is False:
        return 0.0
    else:
        _, g = equal_power(n)                  # the plain crossfade
        g = g.astype(np.float64)
    return float(np.sum(np.minimum(g, 1.0 - g) > 0.25) / per_s)


def describe_coexist(v: float, both_percussive: bool) -> str:
    if not both_percussive:
        return f"low overlap {v:.1f}s"
    if v < 1.0:
        return f"clean kick handoff ({v:.1f}s)"
    if v < 3.0:
        return f"brief double-kick ({v:.1f}s)"
    if v < 8.0:
        return f"double-kick {v:.1f}s"
    return f"KICKS STACKED {v:.1f}s"


def measure(audio: np.ndarray, join_at_s: float, overlap_s: float) -> dict:
    """Compare the overlap window against the two tracks playing on their own."""
    fr, t = frames(audio)
    if not len(fr):
        return {}
    rms = np.sqrt((fr.astype(np.float64) ** 2).mean(axis=1))
    peak = np.abs(fr).max(axis=1)

    spec = np.abs(np.fft.rfft(fr * np.hanning(FRAME), axis=1)) ** 2
    freqs = np.fft.rfftfreq(FRAME, 1.0 / SR)
    low = spec[:, freqs < LOW_HZ].sum(axis=1)
    tot = spec.sum(axis=1) + 1e-20
    centroid = (spec * freqs).sum(axis=1) / tot

    pre = t < join_at_s                                  # A alone
    ovl = (t >= join_at_s) & (t < join_at_s + overlap_s)  # both
    post = t >= join_at_s + overlap_s                     # B alone
    if not (pre.any() and ovl.any() and post.any()):
        return {}

    # Reference = where the two tracks sit on their own, either side of the join.
    ref_rms = 0.5 * (rms[pre].mean() + rms[post].mean())
    ref_low = 0.5 * (low[pre].mean() + low[post].mean())
    ref_peak = max(peak[pre].max(), peak[post].max())

    dev = np.array([db(v) - db(ref_rms) for v in rms[ovl]])

    # Two different questions, deliberately measured separately. The single worst
    # frame is useless here: any 60-second overlap contains musical gaps, so
    # "quietest instant" scores the TRACKS, not the transition — every candidate
    # comes out the same. Instead:
    #   bias = where the overlap sits overall (median), i.e. is the handoff
    #          systematically ducking or piling up;
    #   hole = the worst departure that SUSTAINS for a second or more, found on a
    #          1 s rolling median so a single quiet bar cannot trigger it.
    rms_bias = float(np.median(dev))
    win = max(1, int(1.0 / (HOP / SR)))
    if len(dev) >= win:
        smooth = np.array([np.median(dev[i:i + win]) for i in range(len(dev) - win + 1)])
        rms_hole = float(smooth[np.argmax(np.abs(smooth))])
    else:
        rms_hole = rms_bias

    # Low-end pile-up gets the same treatment: sustained, not a single transient.
    low_dev = 10.0 * np.log10(low[ovl] / (ref_low + 1e-20))
    if len(low_dev) >= win:
        low_s = np.array([np.median(low_dev[i:i + win]) for i in range(len(low_dev) - win + 1)])
        low_pileup = float(low_s.max())
    else:
        low_pileup = float(low_dev.max())

    c = centroid[ovl]
    jerk = float(np.sqrt((np.diff(c, 2) ** 2).mean())) if len(c) > 2 else 0.0

    return {
        "rms_bias": rms_bias,
        "rms_hole": rms_hole,
        "low_pileup": low_pileup,
        "peak_excess": float(db(peak[ovl].max()) - db(ref_peak)),
        "centroid_jerk": jerk / 100.0,          # Hz -> a number of workable size
        "overlap_peak_dbfs": float(db(peak[ovl].max())),
    }


def defects(m: dict) -> list[str]:
    """Which specific things are wrong with this join. Empty list = nothing broken.

    Deliberately NOT a score. Every metric here measures departure from the two
    tracks playing alone, so summing them into one number ranks a join by how
    INVISIBLE it is — which penalises every deliberate gesture by construction. A
    silence drop was ranked last precisely because the next hit landed harder,
    which is the entire point of a silence drop. So: threshold each metric, report
    the ones that are genuinely broken, and leave the choice of intent to a human.
    """
    if not m:
        return ["could not measure"]
    out = []
    if m.get("entry_change_db", 0.0) < -4.0:
        out.append(f"B declines {abs(m['entry_change_db']):.1f}dB across its own entry "
                   f"window (the crossfade is fighting the track)")
    if "FLOOR DROPS OUT" in (m.get("reading") or ""):
        out.append("both tracks are falling through the join")
    if m.get("both_percussive") and m.get("low_coexist_s", 0.0) > 6.0:
        out.append(f"low_coexist {m['low_coexist_s']:.1f}s (both kicks sounding together)")
    for k, (limit, why) in DEFECTS.items():
        v = m.get(k, 0.0)
        bad = v < limit if limit < 0 else abs(v) > limit
        if bad:
            out.append(f"{k} {v:+.1f}dB ({why})")
    return out


def describe_turnover(v: float) -> str:
    """Plain words for the number, so it is read rather than skipped."""
    if v < 0.15:
        return f"seamless ({v:.2f}/s)"
    if v < 0.5:
        return f"gradual ({v:.2f}/s)"
    if v < 1.2:
        return f"audible turn ({v:.2f}/s)"
    return f"hard switch ({v:.2f}/s)"


def character(over: dict) -> str:
    """What this candidate IS, read off the knobs rather than guessed from audio,
    so candidates can be compared by intent."""
    mv = over.get("a_moves") or {}
    tags = []
    if "xfade_bars" in over or "xfade_s" in over:
        tags.append("longer blend")
    if over.get("band_swap"):
        tags.append("3-band handoff")
    elif "band_swap" in over:
        tags.append("band handoff removed")
    if "b_hpf_open" in over:
        tags.append("B blooms in from thin")
    if "a_lpf_close" in over:
        tags.append("A darkens as it leaves")
    if "a_echo" in over:
        tags.append("dub delay throw on A's exit")
    if "tape_stop" in mv:
        tags.append("A brakes to a halt")
    if "backspin" in mv:
        tags.append("A spun backwards")
    if "silence_drop" in mv:
        tags.append("everything cuts, then B lands")
    if "reverb_freeze" in mv:
        tags.append("A freezes into a pad")
    if "reverb_throw" in mv:
        tags.append("reverb throw on A")
    if "beat_repeat" in mv:
        tags.append("stutter roll")
    if "duck_by_b" in mv:
        tags.append("A ducks around B's kick")
    if over.get("a_fade") is False and not mv:
        tags.append("A does not fade")
    return ", ".join(tags) if tags else "plain equal-power crossfade"


def load_pair_analysis(spec: dict, k: int) -> tuple[dict, dict]:
    """The two tracks' analysis JSON, or empty dicts if either is missing."""
    proj = ROOT / "projects" / spec["project"]
    adir = proj / "analysis"
    out = []
    for i in (k, k + 1):
        f = Path(spec["tracks"][i]["file"]).stem + ".json"
        pth = adir / f
        out.append(json.loads(pth.read_text()) if pth.exists() else {})
    return out[0], out[1]


def track_rep_hz(track_path: Path, adir: Path) -> float | None:
    """The track's representative low frequency, cached per track.

    This is the input to low_hz and it cannot be faked. A naive "loudest peak
    below 130 Hz" proxy came out at 85.2 Hz on one real track against
    the 67.3 Hz the real fingerprint reports — 27% out, which lands low_hz at
    149 Hz instead of 118 Hz. CREPE tracks pitch; a spectral peak finds whichever
    partial happens to be loudest, and for a kick those are not the same thing.

    So it runs the real tool (~18 s for a pair, 417% CPU) and caches the result
    next to the analysis, making it a once-per-track cost rather than once-per-pair.
    """
    cache = adir / f"{track_path.stem}_resonance.json"
    if cache.exists():
        try:
            return float(json.loads(cache.read_text())["representative_hz"])
        except Exception:
            pass
    script = ROOT / "scripts" / "harmonic_resonance.py"
    if not script.exists():
        return None
    # The tool compares a pair; comparing the track with itself yields its own
    # fingerprint and costs the same single analysis.
    r = subprocess.run([sys.executable, str(script),
                        str(track_path), str(track_path)],
                       capture_output=True, text=True)
    if r.returncode != 0:
        return None
    try:
        fp = json.loads(r.stdout)["crepe_f0"]["track_a"]
    except Exception:
        return None
    cache.write_text(json.dumps(fp, indent=2, ensure_ascii=False) + "\n")
    return float(fp["representative_hz"])


PITCH = {"C":0,"C#":1,"Db":1,"D":2,"D#":3,"Eb":3,"E":4,"F":5,"F#":6,"Gb":6,
         "G":7,"G#":8,"Ab":8,"A":9,"A#":10,"Bb":10,"B":11}


def key_distance(a: str | None, b: str | None) -> float | None:
    """Distance around the circle of fifths, 0 (same) to 6 (tritone).

    Relative major/minor counts as adjacent, which is how they behave in a mix.
    Returns None when either key is unknown, so the caller can fall back rather
    than pretend it knows something.
    """
    if not a or not b:
        return None
    def parse(k):
        k = k.strip()
        minor = k.endswith("m")
        root = k[:-1] if minor else k
        return (PITCH.get(root), minor)
    (pa, ma), (pb, mb) = parse(a), parse(b)
    if pa is None or pb is None:
        return None
    if ma != mb:                      # compare via the relative major
        pa = (pa + 3) % 12 if ma else pa
        pb = (pb + 3) % 12 if mb else pb
    fifths = {(i * 7) % 12: i for i in range(12)}
    d = abs(fifths[pa] - fifths[pb])
    return float(min(d, 12 - d))


def solve_low_span(target_s: float, bar_s: float, overlap_s: float) -> float:
    """Bars of low-band handoff that leave `target_s` of double-kick.

    Invertible because low_coexist_s is monotonic and near-linear in the span —
    the ramp spends about a third of its length in the both-audible zone — so a
    short search lands exactly instead of guessing a bar count.
    """
    lo, hi = 0.25, 16.0
    for _ in range(24):
        mid = (lo + hi) / 2
        got = low_coexist_s({"band_swap": {"low": {"at_frac": 0.4,
                                                   "span_bars": mid}}},
                            overlap_s, bar_s)
        if got < target_s:
            lo = mid
        else:
            hi = mid
    return round((lo + hi) / 2, 2)


def _energy_curve(spec: dict, i: int):
    """(rms_db over time, hop_s, downbeat times) for track i, or None."""
    proj = ROOT / "projects" / spec["project"]
    j = proj / "analysis" / (Path(spec["tracks"][i]["file"]).stem + ".json")
    if not j.exists():
        return None
    d = json.loads(j.read_text())
    npz = d.get("energy_npz")
    if not npz:
        return None
    path = proj / npz if not Path(npz).is_absolute() else Path(npz)
    if not path.exists():
        return None
    z = np.load(path)
    return z["rms_db"], float(z["hop_s"]), (d.get("downbeats_s") or [])


def _slope_db_s(y, hop, t0, t1) -> float:
    a, b = int(t0 / hop), int(t1 / hop)
    seg = y[max(0, a):min(len(y), b)]
    if len(seg) < 20:
        return 0.0
    return float(np.polyfit(np.arange(len(seg)) * hop, seg, 1)[0])


def trajectory(spec: dict, k: int, r: dict) -> tuple[dict, str]:
    """Where each track's energy is HEADED across the join, and whether they pair.

    This is the judgement a DJ makes when setting cue points, and it is not about
    how much energy a track has — it is about direction, and about the two
    directions together. A falling A handing to a rising B is the classic
    handover; both falling drops the floor out; a rising B under a plateau A gets
    buried. Identical energy levels can mean any of those.

    It is also the gap in check_entry_energy.py, demonstrated on a real mix. That
    check asks whether B has ARRIVED (gap_db against its own peak) and all 14
    joins passed. Measuring direction instead: one join brings a track in 1.7 dB
    below its peak — comfortably "arrived" — and it then falls 7 dB across the
    45-second overlap, so the crossfade spends the whole join fighting the track's
    own decline. Level was never the question.
    """
    ca, cb = _energy_curve(spec, k), _energy_curve(spec, k + 1)
    if not ca or not cb:
        return {}, "no envelope data"
    ya, ha, dba = ca
    yb, hb, dbb = cb
    xb = int(r.get("xfade_bars", 16))
    trim = int(r.get("a_trim_bar", 0)) or (len(dba) - 1)
    ent = int(r.get("b_entry_bar", 0))
    if trim - xb < 0 or ent >= len(dbb) - 1 or trim >= len(dba):
        return {}, "window outside the track"

    sa = _slope_db_s(ya, ha, dba[trim - xb], dba[trim])
    b0, b1 = dbb[ent], dbb[min(ent + xb, len(dbb) - 1)]
    sb = _slope_db_s(yb, hb, b0, b1)
    i0, i1 = int(b0 / hb), int(min(b1 / hb, len(yb) - 1))
    b_change = float(yb[i1] - yb[i0]) if i1 > i0 else 0.0

    def d(s):
        return "falling" if s < -0.02 else ("rising" if s > 0.02 else "holding")
    fa, fb = d(sa), d(sb)
    reading = {
        ("falling", "rising"): "complementary — A gives way as B arrives",
        ("falling", "holding"): "breather — A leaves, B holds",
        ("falling", "falling"): "FLOOR DROPS OUT — both are on the way down",
        ("holding", "rising"): "B climbs under a full A and may be buried",
        ("holding", "holding"): "double plateau — needs the band handoff to work",
        ("holding", "falling"): "B sinks under a full A",
        ("rising", "rising"): "both building",
        ("rising", "holding"): "A is still building as it leaves",
        ("rising", "falling"): "crossed — A rising into B's decline",
    }.get((fa, fb), "?")
    return ({"exit_slope": sa, "entry_slope": sb, "entry_change_db": b_change,
             "pairing": f"A {fa} / B {fb}"}, reading)


PHRASE_BARS = 8      # 4/4 club music is built in 8s; 16 and 32 are multiples of it


def phrase_alignment(r: dict, phrase: int = PHRASE_BARS) -> tuple[dict, list[str]]:
    """Snap the join's bar numbers onto the phrase grid, and say what moved.

    An overlap that begins and ends on a phrase boundary lands where the music
    already breathes; one that ends seven bars into a phrase announces itself as
    something happening to the music rather than part of it. This is the strongest
    structural claim available about join placement, and it costs at most
    `phrase - 1` bars to honour.

    No detection is involved, and that is the point. An earlier attempt to derive
    this from `phrases.boundaries` was abandoned because that data is unusable —
    on real tracks its dominant spacing is one bar (adjacent detections) with
    occasional 100-250 bar jumps, and it is no better on synthetic material. But
    the question was never "where are the phrases": 4/4 club music is built in
    8-bar units from bar 0, so the grid is known a priori and the only thing to do
    is round onto it.

    a_trim_bar is the one that drifts, and for a good reason — it is measured from
    where the outgoing track's own decay begins, which is a physical position with
    no reason to fall on a musical boundary. On a real 15-track mix, 12 of 14
    joins ended off the grid for exactly that reason. Snapping DOWN keeps the
    guarantee that the trim still precedes the decay.
    """
    out, notes = {}, []
    for key, direction in (("a_trim_bar", "down"), ("b_entry_bar", "nearest"),
                           ("xfade_bars", "nearest")):
        v = r.get(key)
        if v is None:
            continue
        v = int(v)
        if v % phrase == 0:
            continue
        if direction == "down":
            snapped = (v // phrase) * phrase
        else:
            snapped = int(round(v / phrase)) * phrase
        if snapped < phrase:
            continue
        out[key] = snapped
        notes.append(f"{key} {v} -> {snapped} ({'lost' if snapped < v else 'gained'} "
                     f"{abs(v - snapped)} bars to land on the {phrase}-bar grid)")
    return out, notes


def usable_bars(spec: dict, i: int) -> int | None:
    """Bars of track i that the mix actually uses, after entry and trim."""
    proj = ROOT / "projects" / spec["project"]
    j = proj / "analysis" / (Path(spec["tracks"][i]["file"]).stem + ".json")
    if not j.exists():
        return None
    d = json.loads(j.read_text())
    bars = len(d.get("downbeats_s") or []) - 1
    if bars < 2:
        return None
    tr = spec["transitions"]
    entry = int(tr[i - 1].get("b_entry_bar", 0)) if i > 0 else 0
    trim = int(tr[i].get("a_trim_bar", 0)) if i < len(tr) else 0
    return max(1, (trim or bars) - entry)


def max_overlap_bars(spec: dict, k: int, min_solo: float = 0.30) -> int | None:
    """Longest overlap the two tracks can support and still each play alone.

    The one thing about overlap LENGTH that the material genuinely decides. Two
    things it turned out not to decide, checked against a real 15-track mix
    before writing this:

      * phrase structure — `phrases.boundaries` is not a usable phrase grid on
        real music any more than on synthetic. Dominant spacing came back at one
        bar (adjacent detections) with occasional 100-250 bar jumps. There is no
        8/16-bar grid to snap to.
      * anything else — with a flat 24 bars every track still played alone for
        61-88% of its length, so no constraint was binding and nothing was
        pushing the number around.

    Length is therefore mostly an INTENT decision, and the honest thing for the
    material to contribute is the ceiling rather than a fabricated answer. That
    ceiling does vary a lot per pair — 43 to 85 bars across that same mix — and
    it is set by whichever of the two tracks is shorter, since each track pays for
    the join on both of its sides.
    """
    a, b = usable_bars(spec, k), usable_bars(spec, k + 1)
    if a is None or b is None:
        return None
    n = len(spec["transitions"])
    share_a = 1 if k == 0 else 2          # first/last track only joins on one side
    share_b = 1 if k + 1 == n else 2
    return int(min(a * (1 - min_solo) / share_a, b * (1 - min_solo) / share_b))



# Crossover bounds for derive_band_swap.
# Unbounded formulas fail: low_hz = max(rep_hz)*1.75 takes CREPE's pitch,
# which on a melodic track is a lead line (rep 260 Hz -> low_hz 454), and
# high_hz = min(centroid)*0.55 put the mid/high split at 380-990 Hz. On a real mix one
# join had low_hz 454 > high_hz 453 (no mid band at all) and every "high" band
# held most of the music, so all three bands changed hands together and long
# overlaps sounded like short plain crossfades. The low band must hold only
# kick + sub (~120-150 Hz), the high band only hats/air (~2-3 kHz, as the
# assemble_beatmatch docstring intends), and the two must be >= 3 octaves apart.
LOW_HZ_RANGE = (110.0, 150.0)
HIGH_HZ_RANGE = (2000.0, 3000.0)
MIN_BAND_RATIO = 8.0   # 3 octaves


def key_weight(a: dict, b: dict) -> float:
    """0..1 trust in the two whole-track key estimates, from key_confidence.

    key_confidence is a softmax over the 24 Krumhansl-Schmuckler candidates, so
    1/24 = 0.042 is pure chance and ~0.243 is the ceiling (perfect correlation
    with one key, -1 with the rest). Rescaled to 0..1 and averaged over the pair.
    On real techno every track sits at 0.054-0.086, i.e. a
    weight of 0.06-0.22: the key barely moves anything, as intended.
    """
    lo, hi = 1 / 24, 0.243
    ws = []
    for t in (a, b):
        c = t.get("key_confidence")
        ws.append(0.0 if c is None else min(1.0, max(0.0, (float(c) - lo) / (hi - lo))))
    return sum(ws) / 2


def _place_mid(clash: dict, want: float, n: int, centre: float) -> tuple[float, float, str]:
    """(at_frac, span_bars, note) for a mid blend of `want` bars around `centre`
    that does not sit on any measured clash bar; moves it to the longest clean run
    (harmonic_clash.clean_window) only if the preferred window hits one."""
    bad = set(clash.get("clash_bars") or [])
    lo, hi = int(round(centre - want / 2)), int(round(centre + want / 2))
    if not bad or not any(lo <= j < hi for j in bad):
        return round(centre / n, 3), want, "clear of clash bars"
    c, span = hclash.clean_window(clash, int(want))
    return round(c / n, 3), span, (f"moved to the longest clean run, centre bar "
                                   f"{c:.1f}, to avoid clash bars {sorted(bad)}")


def derive_choreography(a: dict, b: dict, bar_s: float, overlap_s: float,
                        clash: dict | None = None) -> tuple[dict, list[str]]:
    """When each band changes hands - spread across the WHOLE overlap.

    Putting all three handoffs in the first ~10 bars of a 32-bar overlap (high
    0.1-0.25, low 0.34 over 4 bars, mid ~0.45 over 3-10 bars) leaves only B
    playing after that: a long overlap that behaves like a short crossfade. The
    base shape, which a per-join design then bends to the two tracks:

      high  - one long ramp centred mid-overlap spanning ~90% of it: B's air
              arrives first, A's leaves last.
      mid   - a blend whose LENGTH and PLACEMENT follow the MEASURED harmonic
              clash of the two overlap regions (harmonic_clash.measure_join),
              not the whole-track key labels:
                no_clash          14 bars around the middle (one side is drums/
                                  noise in the mid band; nothing to clash).
                compatible_tonal  long harmonic overlap: max(16, n/2) bars, up to
                                  32 and 0.6 n - both hold pitched material that
                                  agrees, so let it be heard together.
                clashing          only as long as the longest run of bars with
                                  no measured clash (>= 4, <= 12) and centred IN
                                  that run, so the bodies never sit together on a
                                  clash bar - instead of just being shortened in
                                  place.
              In every class the blend is moved off any individual clash bar it
              would cover. Key distance is only a tie-breaker: +-2 bars x
              key_weight() (0.06-0.22 on real techno), +2 for <= 1 fifth, -2 for
              >= 4. When the clash cannot be measured (no transitions in the spec,
              audio missing) the old key rule is used and the note says so:
              16 bars for <= 2 fifths, 10 for 3, 6 for >= 4, 14 if unknown.
      low   - a hard swap (1 bar, one step) ending on a phrase downbeat, so two
              kicks/basslines never sound together.
    """
    notes: list[str] = []
    n = max(8, int(round(overlap_s / bar_s)))
    kd = key_distance(a.get("key"), b.get("key"))
    kw = key_weight(a, b)
    tie = 0.0 if kd is None else kw * (2.0 if kd <= 1 else (-2.0 if kd >= 4 else 0.0))
    kd_txt = f"keys {int(kd)} fifths apart" if kd is not None else "keys unknown"
    if clash is None:
        mid_span = 14.0 if kd is None else (16.0 if kd <= 2 else (10.0 if kd <= 3 else 6.0))
        mid_span = min(mid_span, 0.6 * n)
        mid_at = 0.5
        notes.append(f"mid: {mid_span:.0f} bars around the middle ({kd_txt}; harmonic "
                     f"clash NOT measured, so the whole-track key rule was used)")
    else:
        cls = clash["cls"]
        if cls == "clashing":
            want = min(12.0, 0.6 * n)
            c, mid_span = hclash.clean_window(clash, int(want))
            mid_span = max(4.0, round(mid_span + tie))
            mid_at = round(c / n, 3)
            where = f"centred on bar {c:.1f} in the longest clash-free run"
        else:
            want = 14.0 if cls == "no_clash" else min(32.0, max(16.0, 0.5 * n))
            want = round(min(want + tie, 0.6 * n))
            mid_at, mid_span, where = _place_mid(clash, want, n, 0.5 * n)
        notes.append(f"mid: {mid_span:.0f} bars, {where} - measured {cls} "
                     f"(both tonal on {len(clash['both_tonal_bars'])}/{clash['n_bars']} bars, "
                     f"clash bars {clash['clash_bars']}); {kd_txt}, key weight {kw:.2f} "
                     f"-> tie-break {tie:+.1f} bars")
    # low: the 8-bar phrase downbeat nearest 55% of the overlap; the 1-bar ramp
    # ENDS on it (centre half a bar earlier).
    k = max(1, min(n // 8 - (1 if n >= 16 else 0), int(round(0.55 * n / 8))))
    low_at = round((k * 8 - 0.5) / n, 3)
    notes.insert(0, f"low: hard 1-bar swap ending on bar {k * 8} of {n}")
    notes.append(f"high: {0.9 * n:.0f}-bar ramp - B's air first, A's last")
    return {"low": {"at_frac": low_at, "span_bars": 1, "steps": 1},
            "mid": {"at_frac": mid_at, "span_bars": float(mid_span)},
            "high": {"at_frac": 0.5, "span_bars": round(0.9 * n, 1)}}, notes


def derive_band_swap(spec: dict, k: int, a: dict, b: dict, bar_s: float,
                      overlap_s: float) -> tuple[dict, list[str]]:
    """Every band_swap number derived from THIS pair.

    None of low_hz / high_hz / at_frac / span_bars may be
    typed in from a blanket default; they are formulas evaluated per pair:

        low_hz   = max(rep_hz_A, rep_hz_B) * 1.75, clamped to LOW_HZ_RANGE
        high_hz  = min(centroid_A, centroid_B) * 1.4,  clamped to HIGH_HZ_RANGE
                   (was *0.55 unbounded - see the LOW_HZ_RANGE comment)
        low.at_frac / span_bars   fast and early when either side is percussive,
                                  so only one kick is ever audible

    Example: rep 67.30 Hz -> rep 52.58 Hz returns low_hz 117.8.

    NOTE on high_hz: on bass-heavy material the exact split barely matters
    (measured: the 575-1045 Hz slice held 0.2-0.4% of the energy on one
    real pair).
    """
    notes: list[str] = []
    proj = ROOT / "projects" / spec["project"]
    used = proj / spec.get("tracks_dir", "tracks/used")
    adir = proj / "analysis"

    reps = []
    for i in (k, k + 1):
        rp = track_rep_hz(used / spec["tracks"][i]["file"], adir)
        if rp:
            reps.append(rp)
    if len(reps) == 2:
        raw_low = max(reps) * 1.75
        low_hz = round(min(max(raw_low, LOW_HZ_RANGE[0]), LOW_HZ_RANGE[1]), 1)
        notes.append(f"low_hz {low_hz} = max(rep_hz {reps[0]:.1f}, {reps[1]:.1f}) * 1.75 "
                     f"= {raw_low:.1f}, clamped to {LOW_HZ_RANGE}")
    else:
        low_hz = None
        notes.append("low_hz UNAVAILABLE — harmonic_resonance.py could not be run, so "
                     "band_swap is being skipped rather than given a made-up 150 Hz")

    ca, cb = a.get("spectral_centroid_mean"), b.get("spectral_centroid_mean")
    if ca and cb:
        raw_high = min(float(ca), float(cb)) * 1.4
        high_hz = round(min(max(raw_high, HIGH_HZ_RANGE[0]), HIGH_HZ_RANGE[1]), 1)
        notes.append(f"high_hz {high_hz} = min(centroid {float(ca):.0f}, {float(cb):.0f}) * 1.4, "
                     f"clamped to {HIGH_HZ_RANGE}")
    else:
        high_hz = None
        notes.append("high_hz UNAVAILABLE — no spectral_centroid_mean in the analysis")

    if low_hz is None or high_hz is None:
        return {}, notes
    # Never hand back a degenerate split. With low_hz >= high_hz (or only an
    # octave apart) the mid band is empty and the "3-band handoff" collapses into
    # a plain crossfade -- which has happened on a real mix.
    if high_hz < low_hz * MIN_BAND_RATIO:
        high_hz = round(low_hz * MIN_BAND_RATIO, 1)
        notes.append(f"high_hz raised to {high_hz} to keep >= 3 octaves above low_hz")

    # The mid blend follows the MEASURED harmonic clash of the two overlap regions
    # (harmonic_clash.py). Needs the spec's transitions to know the windows; a
    # partial spec (as some per-project design scripts pass) falls back to keys.
    clash = None
    if spec.get("transitions") and k < len(spec["transitions"]):
        clash = hclash.measure_join(spec, k, n_bars=max(8, int(round(overlap_s / bar_s))))
    chor, chor_notes = derive_choreography(a, b, bar_s, overlap_s, clash)
    notes.extend(chor_notes)
    return {"low_hz": low_hz, "high_hz": high_hz, **chor}, notes


# ===========================================================================
# JOIN DESIGN - the procedure behind the design functions below:
#
#   1. MEASURE BOTH SIDES from the cached analysis, per bar on the track's own
#      grid: low (<200 Hz, 0.5 s-window minimum, so a kick gap shows), mid and
#      full-band RMS, each relative to the track's median (per_bar_levels).
#      A's last 32 bars before its exit: deepest low dip and where (an A break);
#      B's first 16 bars after its entry: drums-only head (mid <= -4 dB, low
#      >= -3 dB); brightness ratio of the centroids (measure_sides).
#   2. CHOOSE ONE IDEA per pair (choose_idea) from those plus the MEASURED
#      harmonic clash class (harmonic_clash.measure_join - key distance is only a
#      +-2 bar tie-breaker inside derive_choreography):
#        A_break     A's low drops >= 8 dB >= 3 bars before its exit -> B's kick
#                    and bass arrive in A's break           (32 bars)
#        B_drums     B opens drums-only -> slide B's drums under A first, A's
#                    melody stays to the end                (40, no pretease)
#        tonal_long  compatible_tonal -> long overlap, melodies together (56)
#        clash       clashing -> mid only in the clash-free run, drums+highs
#                    bridge                                 (32)
#        base        no_clash -> highs creep in, mid slowly, bass swaps on a
#                    phrase head                            (40)
#      overlap = min(want, A's room, B's room) on 8-bar steps, >= 16;
#      pretease 16 bars when brightness differs > x1.6, else 8 (0 for B_drums).
#   3. CROSSOVERS + RAMPS (design_join): low_hz/high_hz and the clash-driven mid
#      placement from derive_band_swap(); bass = one-bar hard swap at the bar
#      where A's low still holds and B's low holds after (pick_bass_swap_bar,
#      target 0.55 of the overlap, 0.35 for B_drums), moved earlier into A's own
#      low break if one comes first; mid and high ramps FEATHERED with
#      FEATHER_DEFAULT (-40 dB, linear in dB - a -50 dB / exp 1.5 curve
#      makes late surges), mid span >= 16 bars; everything ends
#      before A's own silent outro; then the LEVEL-CONTINUITY FIT
#      (continuity_risk): the bar where the handover completes must not fall in
#      A's own quiet bars while B is loud, nor in B's quiet bars while A is
#      loud - the latest ramp end is moved to the lowest-risk bar.
#   4. VALLEYS at a few structural points (valley_join): B from its own quiet
#      intro (entry bar 0),
#      A's kick out first on a decoupled low band (A leaves at at_frac 0.3 over
#      16 bars, B's low rises from where its own bass appears to where its kick
#      stands, b_at_frac/b_span_bars), A's haze (mid/high) kept, A's highs closed
#      to 700 Hz, a 2-beat reverb throw where A's kick ends.
#
# These return plain transition dicts + human-readable notes
# and never write anything; a per-project builder decides the
# order, the entry/exit bars and any overrides from listening, then calls them.
# ===========================================================================
FEATHER_DEFAULT = {"floor_db": -40.0, "exp": 1.0}
IDEA_WANT_BARS = {"tonal_long": 56, "base": 40, "clash": 32, "A_break": 32, "B_drums": 40}
IDEA_HEAD = {
    "base": "B's highs creep in very quietly, its mids rise slowly from almost inaudible, and only the bass swaps cleanly on a phrase head.",
    "tonal_long": "The two mid bands do not clash (measured), so overlap for a long time and let the melodies be heard together.",
    "clash": "Some bars clash in the mid band (measured), so the mid overlap sits only in the clash-free stretch while drums and highs form a long bridge.",
    "A_break": "B's kick and bass arrive in the space left when A's break drops its bass.",
    "B_drums": "B's drums-only head slides in under A first, and A's melody stays to the end.",
    "valley": "Deliberate valley: A's kick leaves early, only its reverb and B's quiet intro remain, and B's own kick builds the energy back up.",
}


def per_bar_levels(spec: dict, i: int, key: str = "rms_db", mode: str = "mean") -> np.ndarray | None:
    """Per-bar level of track i on its own grid, dB relative to the track median.

    key: "rms_db" | "low_db" | "mid_db" | any band array in the analysis energy npz.
    mode "mean" = power mean per bar; "min05" = minimum of a 0.5 s power-smoothed
    curve inside each bar (a bar with a kick gap reads low). None if beatless."""
    from dj_mix.mix.assemble_beatmatch import regular_grid
    proj = ROOT / "projects" / spec["project"]
    a = json.loads((proj / "analysis" / (Path(spec["tracks"][i]["file"]).stem + ".json")).read_text())
    if not a.get("tempo_bpm"):
        return None
    e = np.load(proj / "analysis" / Path(a["energy_npz"]).name)
    hop = float(e["hop_s"])
    g = regular_grid(a)
    x = e[key]
    if mode == "min05":
        w = max(1, int(0.5 / hop))
        x = 10 * np.log10(np.convolve(10 ** (x / 10), np.ones(w) / w, "same") + 1e-12)
        v = np.array([x[int(g[b] / hop):max(int(g[b + 1] / hop), int(g[b] / hop) + 1)].min()
                      for b in range(len(g) - 1)])
    else:
        v = np.array([10 * np.log10(np.mean(10 ** (x[int(g[b] / hop):max(int(g[b + 1] / hop), int(g[b] / hop) + 1)] / 10)) + 1e-12)
                      for b in range(len(g) - 1)])
    return v - np.median(v)


def play_ranges(spec: dict) -> tuple[list[int], list[int]]:
    """(entry bar, exit bar) of every track IN SOURCE BARS, from the spec's
    b_entry_bar / a_trim_bar (a_trim_bar counts from the entry)."""
    from dj_mix.mix.assemble_beatmatch import regular_grid
    T, n = spec["transitions"], len(spec["tracks"])
    proj = ROOT / "projects" / spec["project"]
    entry, exit_ = [], []
    for i, t in enumerate(spec["tracks"]):
        e = int(T[i - 1].get("b_entry_bar", 0) or 0) if i else 0
        a = json.loads((proj / "analysis" / (Path(t["file"]).stem + ".json")).read_text())
        last = len(regular_grid(a)) - 1 if a.get("tempo_bpm") else 0
        x = e + int(T[i]["a_trim_bar"]) if i < n - 1 and T[i].get("a_trim_bar") else last
        entry.append(e)
        exit_.append(x)
    return entry, exit_


def measure_sides(spec: dict, k: int, a_exit: int, b_entry: int) -> dict:
    """Step 1: what A does before its exit and B after its entry (see block comment)."""
    a, b = load_pair_analysis(spec, k)
    LA, LB = per_bar_levels(spec, k, "low_db", "min05"), per_bar_levels(spec, k + 1, "low_db", "min05")
    MB = per_bar_levels(spec, k + 1, "mid_db", "mean")
    tail = LA[max(0, a_exit - 32):a_exit]
    hb, hl = MB[b_entry:b_entry + 16], LB[b_entry:b_entry + 16]
    br = float(b["spectral_centroid_mean"]) / float(a["spectral_centroid_mean"])
    return {"a_low_dip_db": float(tail.min()), "a_low_dip_bars_before_exit": int(len(tail) - np.argmin(tail)),
            "b_head_mid_db": float(np.median(hb)) if len(hb) else 0.0,
            "b_head_low_db": float(np.median(hl)) if len(hl) else 0.0,
            "b_drums_head": bool(len(hb) and np.median(hb) <= -4 and np.median(hl) >= -3),
            "bright_ratio": round(br, 3), "bright_jump": abs(np.log(br)) > np.log(1.6)}


def choose_idea(sides: dict, clash_cls: str | None) -> tuple[str, int]:
    """Step 2: one idea per pair -> (idea, wanted overlap bars)."""
    if sides["a_low_dip_db"] <= -8 and sides["a_low_dip_bars_before_exit"] >= 3:
        idea = "A_break"
    elif sides["b_drums_head"]:
        idea = "B_drums"
    else:
        idea = {"compatible_tonal": "tonal_long", "clashing": "clash"}.get(clash_cls or "", "base")
    return idea, IDEA_WANT_BARS[idea]


def pick_bass_swap_bar(Al: np.ndarray, Bl: np.ndarray, X: int, target_frac: float = 0.55) -> int:
    """Bar (multiple of 4) for the one-bar bass swap: maximise the worse of A's low
    before it and B's low after it, penalised by distance from target_frac*X."""
    if len(Bl) < X:
        Bl = np.pad(Bl, (0, X - len(Bl)), constant_values=-60)
    best = None
    for d in range(max(4, int(np.ceil(0.2 * X / 4)) * 4), int(0.9 * X) + 1, 4):
        sc = min(min(Al[:d].min(), Bl[d:X].min()), 0) - abs(d - target_frac * X) / X
        if best is None or sc > best[0]:
            best = (sc, d)
    return best[1] if best else X // 2


def continuity_risk(aR: np.ndarray, bR: np.ndarray, h: int) -> int:
    """Bars at risk of a hole if the handover completes at bar h: A quiet (< -6 dB)
    while B is still held back, or B quiet while A is already gone."""
    X = len(aR)
    return int(sum(1 for j in range(min(h, X)) if aR[j] < -6 and bR[j] > -3)
               + sum(1 for j in range(h, X) if bR[j] < -6 and aR[j] > -3))


def design_join(spec: dict, k: int, room_a: int, room_b: int,
                feather: dict | None = None) -> tuple[dict, list[str], dict]:
    """Steps 1-3 for join k (0-based). room_a / room_b = bars of A / B available
    for this overlap (A's play span minus the previous overlap and some solo; half
    of B's span). Returns (fields to merge into spec["transitions"][k], notes, info).
    Pretease fields use B's high crossover as the HPF and -30 dB, feathered."""
    feather = feather or FEATHER_DEFAULT
    entry, exit_ = play_ranges(spec)
    a_exit, b0 = exit_[k], entry[k + 1]
    a, b = load_pair_analysis(spec, k)
    sides = measure_sides(spec, k, a_exit, b0)
    work = copy.deepcopy(spec)
    tr = work["transitions"][k]
    Xmax = max(16, min(64, room_a - 8, room_b) // 8 * 8)
    tr["xfade_bars"] = Xmax
    cl = hclash.measure_join(work, k, n_bars=Xmax)
    cls = cl["cls"] if cl else None
    idea, want = choose_idea(sides, cls)
    pre = 0 if idea == "B_drums" else (16 if sides["bright_jump"] else 8)
    X = max(16, min(want, room_a - pre, room_b) // 8 * 8)
    if X + pre > room_a:
        pre = max(0, (room_a - X) // 8 * 8)
    tr["xfade_bars"] = X
    bar_s = 240 / ((float(a["tempo_bpm"]) + float(b["tempo_bpm"])) / 2)
    bs, bnotes = derive_band_swap(work, k, a, b, bar_s, X * bar_s)
    if not bs:
        return {}, bnotes + ["design aborted: band_swap could not be derived"], {"idea": idea, "cls": cls}
    LA, LBl = per_bar_levels(spec, k, "low_db", "min05"), per_bar_levels(spec, k + 1, "low_db", "min05")
    RA, RB = per_bar_levels(spec, k, "rms_db"), per_bar_levels(spec, k + 1, "rms_db")
    Al, Bl = LA[a_exit - X:a_exit], LBl[b0:b0 + X]
    d = pick_bass_swap_bar(Al, Bl, X, 0.35 if idea == "B_drums" else 0.55)
    notes = [IDEA_HEAD[idea]]
    Blp = np.pad(Bl, (0, max(0, X - len(Bl))), constant_values=-60)
    brk = next((j for j in range(int(0.15 * X), X) if Al[j] <= -8 and Blp[j:].min() > -7), None)
    if brk is not None and brk < d:
        d = max(4, brk // 2 * 2)
        notes.append(f"Bass swap aligned to overlap bar {brk}, where A's low drops out in the source ({Al[brk]:+.0f} dB).")
    Ar = RA[a_exit - X:a_exit]
    alive = X
    while alive > 4 and Ar[alive - 1] < -8:
        alive -= 1
    lim = alive / X
    mid_c, mid_s = bs["mid"]["at_frac"], max(float(bs["mid"]["span_bars"]), 16.0)
    if idea == "B_drums":
        mid_c = 0.7
    if idea == "A_break":
        mid_c = d / X
    mid_c = min(max(mid_c, mid_s / 2 / X), 1 - mid_s / 2 / X)
    if mid_c + mid_s / 2 / X > lim:
        mid_c = max(lim - mid_s / 2 / X, mid_s / 2 / X)
    hs, hc = (0.98 if sides["bright_jump"] else 0.9) * X, 0.5
    if hc + hs / 2 / X > lim:
        hs = min(hs, 2 * (lim - 0.02) * X)
        hc = min(hc, lim - hs / 2 / X)
    if (d - 0.5) / X > lim:
        d = int(lim * X) // 2 * 2
    aR = RA[a_exit - X:a_exit]
    bR = np.pad(RB[b0:b0 + X], (0, max(0, X - len(RB[b0:b0 + X]))))
    h0 = int(round(max(d, mid_c * X + mid_s / 2, hc * X + hs / 2)))
    r0 = continuity_risk(aR, bR, h0)
    if r0 > 0:
        h = min(range(max(4, int(0.25 * X)), int(lim * X) + 1, 2),
                key=lambda h: (continuity_risk(aR, bR, h), abs(h - h0)), default=h0)
        if continuity_risk(aR, bR, h) < r0:
            d = h
            mid_c = max((h - mid_s / 2) / X, mid_s / 2 / X)
            hs = min(hs, 2 * h)
            hc = max((h - hs / 2) / X, hs / 2 / X)
            notes.append(f"Handover completes at overlap bar {h}, chosen from measured level continuity (risky bars {r0}→{continuity_risk(aR, bR, h)}).")
    if pre:
        aP = RA[a_exit - X - pre:a_exit - X]
        if len(aP) and aP.min() < -6:
            notes.append(f"Pretease dropped: A has its own break ({aP.min():+.0f} dB) in the pretease zone.")
            pre = 0
    out = {"xfade_bars": X, "band_swap": {
        "low_hz": bs["low_hz"], "high_hz": bs["high_hz"],
        "low": {"at_frac": round((d - 0.5) / X, 3), "span_bars": 1, "steps": 1},
        "mid": {"at_frac": round(mid_c, 3), "span_bars": round(mid_s, 1), "feather": dict(feather)},
        "high": {"at_frac": round(hc, 3), "span_bars": round(hs, 1), "feather": dict(feather)}}}
    if pre:
        out.update(b_pretease_bars=pre, b_pretease_hpf_hz=int(bs["high_hz"]), b_pretease_gain_db=-30,
                   b_pretease_feather=dict(feather))
    if alive < X:
        notes.append(f"A is nearly silent for its last {X - alive} bars (its own outro), so every band's handover finishes before that.")
    notes.append(f"Measured: mid-band harmonic clash is {cls}. Overlap {X} bars" + (f" + {pre} pretease bars" if pre else "")
                 + f". Low: one-bar hard swap at bar {d}; mid: centre {mid_c:.2f}, {mid_s:.0f} bars; "
                   f"high: centre {hc:.2f}, {hs:.0f} bars (feather {feather['floor_db']:.0f} dB, exp {feather['exp']}).")
    return out, notes, {"idea": idea, "cls": cls, "sides": sides, "bass_bar": d, "band_notes": bnotes}


def valley_join(spec: dict, k: int, room_a: int, feather: dict | None = None) -> tuple[dict, list[str]]:
    """Step 4: a deliberate quiet valley at join k.

    Requires B to enter at its own bar 0 (set the previous transition's
    b_entry_bar to 0 first). Returns transition fields: decoupled low band, mid/
    high kept long, a_lpf_close to 700 Hz and a 2-beat reverb throw where A's
    kick ends. Measure it afterwards with `dj-mix verify --valleys`."""
    feather = feather or FEATHER_DEFAULT
    LBf = per_bar_levels(spec, k + 1, "low_db", "min05")
    kb = next((q for q in range(0, min(len(LBf) - 4, 96)) if LBf[q:q + 4].min() >= -4), 32)
    f0 = next((q for q in range(0, min(len(LBf), 96)) if LBf[q] >= -20), 0)
    X = int(min(56, max(32, int(np.ceil((kb + 14) / 8)) * 8), room_a))
    a_c, a_s = 0.3, 16
    a_end = a_c * X + a_s / 2
    b_s = float(min(max(12, kb - f0 + 8), X - 2))
    b_c = min(max((f0 + kb + 4) / 2 / X, b_s / 2 / X), 1 - b_s / 2 / X)
    a, b = load_pair_analysis(spec, k)
    bar_s = 240 / ((float(a["tempo_bpm"]) + float(b["tempo_bpm"])) / 2)
    work = copy.deepcopy(spec)
    work["transitions"][k]["xfade_bars"] = X
    bs, _ = derive_band_swap(work, k, a, b, bar_s, X * bar_s)
    out = {"xfade_bars": X, "valley": True, "band_swap": {
        "low_hz": bs.get("low_hz", 120.0), "high_hz": bs.get("high_hz", 2000.0),
        "low": {"at_frac": a_c, "span_bars": a_s, "feather": dict(feather),
                "b_at_frac": round(b_c, 3), "b_span_bars": b_s},
        "mid": {"at_frac": 0.65, "span_bars": round(0.5 * X, 1), "feather": dict(feather)},
        "high": {"at_frac": 0.5, "span_bars": round(0.95 * X, 1), "feather": dict(feather)}},
        "a_lpf_close": [20000, 700],
        "a_moves": {"reverb_throw": {"at_frac": round(a_end / X, 3), "beats": 2, "decay_s": 6, "wet_db": -8}}}
    notes = [IDEA_HEAD["valley"],
             f"B enters from its own quiet intro (entry bar 0, kick established at source bar {kb}). Only A's low band (kick) leaves, "
             f"linearly in dB over overlap bars {int(a_c * X - a_s / 2)}-{int(a_end)}; A's mids and highs (haze) stay. B's low rises on its own curve "
             f"(decoupled band) from bar {f0}, where its bass first appears, to bar {kb}, where its kick stands."]
    return out, notes


def default_sweep(spec: dict, k: int, r: dict, mode: str, a: dict, b: dict,
                   bar_s: float, overlap_s: float) -> tuple[list, list[str]]:
    """Candidates spanning several INTENTIONS, not one knob at several values.

    The first version of this swept crossfade length plus three fixed-value
    techniques, two of which could not work: a_lpf_close started at 20 kHz (a
    no-op in the audible band) and b_hpf_open at 400->20 Hz was so extreme it lost
    every time. Effectively "three lengths and three duds", which is why the
    candidates all felt like the same join. Now each entry is a different KIND of
    handoff, values are derived from the two tracks where the analysis allows it,
    and the dramatic exits are included — they need `a_fade: false` because they
    replace A's fade rather than sit under it (see EXIT_MOVES in the assembler).
    """
    notes: list[str] = []
    out: list = [("as-is", {})]

    # Only LONGER lengths. The standing rule is that joins do not get shorter
    # without a reason.
    if mode == "beatmatch":
        cur = int(r.get("xfade_bars", 16))
        cap = max_overlap_bars(spec, k)
        if cap and cap > cur * 1.2:
            notes.append(f"material allows up to {cap} bars here (currently {cur}); "
                         f"the cap is set by the shorter of the two tracks")
            for frac, tag in ((0.55, "mid"), (0.85, "near-cap")):
                v = int(cur + (cap - cur) * frac)
                if v > cur + 2:
                    out.append((f"long-{v}bar-{tag}", {"xfade_bars": v}))
        else:
            out.append((f"long-{int(cur * 1.5)}bar", {"xfade_bars": int(cur * 1.5)}))
    else:
        cur = float(r.get("xfade_s", 24))
        out.append((f"long-{int(cur * 1.5)}s", {"xfade_s": round(cur * 1.5, 1)}))

    snap, snap_notes = phrase_alignment(r)
    if snap:
        notes.extend(snap_notes)
        out.append(("phrase-aligned", snap))

    if not r.get("b_hpf_open") and not r.get("b_hpf"):
        # 200->30 Hz, not 400->20: enough to hollow B out on entry without gutting
        # it for the whole window.
        out.append(("bloom", {"b_hpf_open": [200, 30]}))
    if not r.get("a_lpf_close") and not r.get("a_lpf"):
        # From 8 kHz, not 20 kHz — a sweep that starts above the programme material
        # changes nothing audible.
        out.append(("a-rolloff", {"a_lpf_close": [8000, 300]}))
    if not r.get("band_swap"):
        bs, bs_notes = derive_band_swap(spec, k, a, b, bar_s, overlap_s)
        notes.extend(bs_notes)
        if bs:
            out.append(("bandswap", {"band_swap": bs}))
    if not r.get("a_echo"):
        out.append(("dub-tail", {"a_echo": {"beats": 3, "feedback": 0.45,
                                            "wet_db": -7, "high_cut": 5000,
                                            "low_cut": 180}}))
    # Choreography variants. Without these the sweep never varies the one thing
    # turnover_rate measures — every candidate changes a filter or a gesture while
    # the band handoff keeps whatever timing it already had, so the whole column
    # reads the same number and the metric looks broken. What actually decides
    # whether a join is noticeable is WHEN each band changes hands relative to the
    # others, so offer that as a choice.
    existing = r.get("band_swap")
    if existing:
        spread_bs = copy.deepcopy(existing)
        spread_bs["low"] = {**spread_bs.get("low", {}), "at_frac": 0.30,
                            "span_bars": max(6, float(spread_bs.get("low", {})
                                                      .get("span_bars", 4)) * 2)}
        spread_bs["low"].pop("steps", None)      # a snap is the abrupt part
        spread_bs["mid"] = {**spread_bs.get("mid", {}), "at_frac": 0.65,
                            "span_bars": max(8, float(spread_bs.get("mid", {})
                                                      .get("span_bars", 6)) * 1.6)}
        spread_bs["high"] = {**spread_bs.get("high", {}), "at_frac": 0.20}
        out.append(("spread-bands", {"band_swap": spread_bs}))

        if any(b.get("steps") for b in (existing.get(x) or {} for x in
                                        ("low", "mid", "high"))):
            smooth = copy.deepcopy(existing)
            for b in ("low", "mid", "high"):
                if b in smooth:
                    smooth[b] = {k: v for k, v in smooth[b].items() if k != "steps"}
            out.append(("no-snap", {"band_swap": smooth}))

    if not (r.get("a_moves") or {}):
        out.append(("brake", {"a_fade": False,
                              "a_moves": {"tape_stop": {"beats": 8, "curve": 2.5}}}))
        out.append(("gap", {"a_fade": False,
                            "a_moves": {"silence_drop": {"at_frac": 0.95, "beats": 2}}}))
        out.append(("frozen-pad", {"a_moves": {"reverb_freeze": {
            "at_frac": 0.65, "hold_s": 6, "wet_db": -5, "kill_dry": True}}}))
        out.append(("duck", {"a_moves": {"duck_by_b": {"depth_db": -7}}}))
    return out, notes


def parse_candidate(spec_str: str) -> tuple[str, dict]:
    if ":" not in spec_str:
        sys.exit(f"--candidate expects NAME:key=value[,key=value], got {spec_str!r}")
    name, body = spec_str.split(":", 1)
    over: dict = {}
    depth, cur = 0, ""
    for ch in body:                       # split on commas OUTSIDE {} and []
        if ch in "{[":
            depth += 1
        elif ch in "}]":
            depth -= 1
        if ch == "," and depth == 0:
            if cur.strip():
                over.update(_kv(cur))
            cur = ""
        else:
            cur += ch
    if cur.strip():
        over.update(_kv(cur))
    return name.strip(), over


def _kv(part: str) -> dict:
    if "=" not in part:
        sys.exit(f"expected key=value, got {part!r}")
    k, v = part.split("=", 1)
    try:
        return {k.strip(): json.loads(v.strip())}
    except json.JSONDecodeError:
        return {k.strip(): v.strip()}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", required=True)
    ap.add_argument("--join", type=int, required=True)
    ap.add_argument("--candidate", action="append", default=[], metavar="NAME:K=V,...",
                    help="explicit candidate; repeatable. Omit for a default sweep.")
    ap.add_argument("--out-dir", help="where to write candidate audio "
                                      "(default <project>/renders/candidates/joins)")
    ap.add_argument("--lead-s", type=float, default=20.0)
    ap.add_argument("--tail-s", type=float, default=20.0)
    ap.add_argument("--target-lufs-seg", type=float, default=-16.0)
    ap.add_argument("--lufs-clamp-db", type=float, default=12.0)
    ap.add_argument("--peak-ceiling", type=float, default=-1.0)
    ap.add_argument("--headroom-db", type=float, default=-2.5)
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--no-cache", action="store_true")
    args = ap.parse_args()
    from dj_mix import gate
    gate.enter(heavy=True)

    base_spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    proj = ROOT / "projects" / base_spec["project"]
    used = proj / base_spec.get("tracks_dir", "tracks/used")
    adir = proj / "analysis"
    cache_dir = None if args.no_cache else Path(
        args.cache_dir or (proj / "renders" / ".warp_cache"))
    out_dir = Path(args.out_dir) if args.out_dir else proj / "renders" / "candidates" / "joins"
    out_dir.mkdir(parents=True, exist_ok=True)

    k = args.join
    if not 0 <= k < len(base_spec["transitions"]):
        sys.exit(f"--join {k} out of range: use 0 to {len(base_spec['transitions'])-1} (0 is the first join)")

    prep = SimpleNamespace(target_lufs_seg=args.target_lufs_seg,
                           lufs_clamp_db=args.lufs_clamp_db,
                           peak_ceiling=args.peak_ceiling, dump_offsets=None)
    shared = None

    if args.candidate:
        cands, sweep_notes = [parse_candidate(c) for c in args.candidate], []
    else:
        # The choreography is derived per pair, and that needs the join's real bar
        # length and overlap — which only exist once the timeline is placed. So
        # prepare it once up front and reuse it for the candidates themselves.
        ana_a, ana_b = load_pair_analysis(base_spec, k)
        probe = prepare_timeline(base_spec, prep, used, adir, cache_dir)
        _, pinfo = render_join(probe, k, lead_s=1.0, tail_s=1.0)
        cands, sweep_notes = default_sweep(
            base_spec, k, base_spec["transitions"][k],
            base_spec["transitions"][k].get("mode", "blend"), ana_a, ana_b,
            probe.bpb * 60.0 / pinfo["bpm"], pinfo["overlap_s"])
        shared = probe

    # Candidates that only reshape audio inside a fixed window can share one
    # prepared timeline; only the ones that move the timeline pay for it again.
    ana_a, ana_b = load_pair_analysis(base_spec, k)
    both_perc = (float(ana_a.get("hpss_percussive_ratio_mean") or 0) > 0.4
                 and float(ana_b.get("hpss_percussive_ratio_mean") or 0) > 0.4)
    results = []
    print(f"\n{len(cands)} candidates for join {k}")
    for n in sweep_notes:
        print(f"  derived: {n}")
    print()
    for name, over in cands:
        spec = json.loads(json.dumps(base_spec))         # deep copy per candidate
        spec["transitions"][k].update(over)
        if affects_placement(over.keys()):
            tl = prepare_timeline(spec, prep, used, adir, cache_dir)
        else:
            if shared is None:
                shared = prepare_timeline(spec, prep, used, adir, cache_dir)
            tl = shared._replace(trans=spec["transitions"])

        audio, info = render_join(tl, k, headroom_db=args.headroom_db,
                                  lead_s=args.lead_s, tail_s=args.tail_s)
        m = measure(audio, info["join_at_s"], info["overlap_s"])
        if m:
            traj, reading = trajectory(spec, k, spec["transitions"][k])
            m.update(traj)
            m["reading"] = reading
            m["both_percussive"] = both_perc
            m["low_coexist_s"] = low_coexist_s(
                spec["transitions"][k], info["overlap_s"],
                tl.bpb * 60.0 / info["bpm"])
        path = out_dir / f"join{k:02d}_{name}.flac"
        sf.write(str(path), audio, SR, subtype="PCM_24")
        results.append({"name": name, "over": over, "info": info, "m": m,
                        "audio": audio, "defects": defects(m),
                        "character": character(over), "path": path})

    base_audio = next((r["audio"] for r in results if r["name"] == "as-is"), None)
    for r in results:
        r["landed"] = ("baseline" if r["name"] == "as-is"
                       else landed(r["audio"], base_audio) if base_audio is not None
                       else "no as-is to compare against")
        r.pop("audio")

    # Clean candidates first, then by how many things are wrong. Within a group the
    # original order is kept — there is deliberately no "best".
    results.sort(key=lambda x: len(x["defects"]))
    a, b = results[0]["info"]["a"], results[0]["info"]["b"]
    print(f"{a}\n  -> {b}\n")
    for r in results:
        flag = "ok  " if not r["defects"] else "  ! "
        turn = (describe_coexist(r["m"].get("low_coexist_s", 0.0), both_perc)
                if r["m"] else "-")
        print(f"  {flag}{r['name']:<14} {r['info']['overlap_s']:>5.1f}s  "
              f"{turn:<22} {r['character']}")
        print(f"       vs as-is: {r['landed']}")
        if r["m"].get("reading"):
            print(f"       energy:   {r['m']['reading']}")
        for d in r["defects"]:
            print(f"       - {d}")
    print(f"\n  audio -> {out_dir}")
    clean = [r for r in results if not r["defects"]]
    print(f"  {len(clean)}/{len(results)} candidates have no measurable defect.")
    print("  Nothing here ranks them musically — pick the CHARACTER you want for this")
    print("  point in the arc, then listen to that one. 'ok' only means not broken.")
    base = next((x for x in results if x["name"] == "as-is"), None)
    if base:
        shorter = [r for r in results
                   if r["info"]["overlap_s"] < base["info"]["overlap_s"] - 0.5]
        if shorter:
            print(f"\n  note: {len(shorter)} candidate(s) are SHORTER than the current "
                  f"{base['info']['overlap_s']:.1f}s overlap.")
            print("  The house rule is that joins do not get shorter without")
            print("  a reason, so treat those as needing one.")

    (out_dir / f"join{k:02d}_candidates.json").write_text(json.dumps(
        [{"name": r["name"], "overrides": r["over"], "character": r["character"],
          "defects": r["defects"], "landed": r["landed"], "metrics": r["m"],
          "overlap_s": r["info"]["overlap_s"],
          "file": r["path"].name} for r in results], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
