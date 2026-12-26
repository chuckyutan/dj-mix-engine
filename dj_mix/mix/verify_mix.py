#!/usr/bin/env python3
"""Post-render verification of a beatmatch/blend mix, measured from the audio.

Run after EVERY render (raw or master), before telling anyone it is done:

    dj-mix verify \
        --spec 'projects/<P>/recipes/configs/_arc_spec.json' \
        --mix  'projects/<P>/renders/candidates/active/<mix>_master.flac' \
        --offsets 'projects/<P>/renders/offsets_<ver>.json' \
        --json 'projects/<P>/recipes/scripts/verify_<ver>.json' [--md out.md]
    ... --joins 4,5,6           # only these joins (1-based: join k = track k -> k+1)
    ... --valleys 6,10,20,30    # intentional valleys (also read from the spec, below)
    ... --no-tempo              # skip the master tempo curve (the slow part)

HOW THE SINGLE-TRACK SOURCES ARE OBTAINED
-----------------------------------------
Attribution ("is this the join or the track itself?") needs each track ALONE, at
its exact place on the mix timeline. The spec is run through
assemble_beatmatch.prepare_timeline() with the audio replaced by length-only
placeholders, so the placement is the assembler's own (offsets, trims, master
grid, time maps) at no memory or rubberband cost. Each needed track is then
rebuilt mono by resampling its source piecewise-linearly along the SAME time map
rubberband was given (bar by bar), so every kick lands exactly where the render
put it; only the pitch differs, by the local stretch ratio (<= the tempo step,
~3%), which does not move band levels. Sources are unfaded and unnormalised;
every metric below is relative (to the track's own level, or a fitted gain), so
scale does not matter. If --offsets is given, the rebuilt offsets are compared
with it and the largest difference is reported (should be 0 ms). The mix is
cross-correlated with each source over the overlap (+-500 ms) and the lag is
applied and reported ("src_shift_ms") in case the file was trimmed or delayed.

PER JOIN (overlap = from B's first sample to A's last, pretease included)
-----------------------------------------------------------------------
  holes      1 s mix RMS < --hole-db (default -6 dB) vs the median of the
             +-30 s window. Each hole second is attributed: OWN when the louder
             source is itself >= 5 dB below its own reference level at that
             second (A: median of the 30 s before the overlap; B: median of the
             30 s after it) - i.e. the track's own break / quiet intro; else JOIN
             (our fades made it). Reported: seconds, worst dB, bar, per second
             [s, mix dB, OWN|JOIN, A rel dB, B rel dB, bar].
  handoff    per band (low <120 Hz / mid 200-1800 Hz / high >3 kHz), per bar, the
             mix band energy fitted as a non-negative mix of A and B (8 frames
             per bar, NNLS); B's share = gB*eB / (gA*eA + gB*eB). Reported per
             band: the bar where B passes 50% ("cross") and the 10->90% span in
             bars. A staggered handoff shows different cross bars per band.
  entry      per band (same bands), per bar, B's GAIN in the mix: band energy in
             16 frames per bar fitted as gA*E_A + gB*E_B (NNLS), gB in dB relative
             to B's plateau (median gB over the 16 bars after the overlap), 3-bar
             median smoothed (beat-matched A and B are correlated, so single
             bars jitter). Reported: bars after B's first sample until the
             smoothed gain reaches -30 / -20 / -10 / -3 dB of the plateau and
             stays there for 4 bars (NNLS zeros are clamped to -60 dB),
             and the per-bar curve. A feathered entry (-40 dB, linear in dB)
             reaches -20 dB about half-way through its ramp; -10 -> -3 within
             1-2 bars at the very end = the late surge. Where B already enters
             at full level (b_fade false, highs-only pretease at its own level)
             the bars are 0 - read it together with the handoff share.
  rise       per band (<150 / 150-2500 / >2500 Hz): 1 s band level, 3 s median
             smoothing, slope over 2 s; worst value inside the overlap in dB/s
             ("srise"), FLAGGED above --rise-flag (default 3 dB/s). Plus the
             worst 1 s step rise > 3 dB attributed like holes: OWN when a source
             itself rises by at least (mix rise - 1.5 dB) at that step (a kick
             returning after its own break), else JOIN (the fade curve).
  kick       beatmatched joins only: kick-band (<150 Hz) onset envelopes of A and
             B (hop 2.9 ms) cross-correlated in 8-bar windows (hop 4 bars) where
             both have kicks (normalised peak >= 0.2); signed lag within +-60 ms
             per window (with its start bar), median and worst |lag|. A few ms =
             the same beat; >= 20 ms is an audible flam (flagged). Because the
             sources are rebuilt by resampling rather than rubberband, lags can
             differ from a measurement on the real warped files by one hop
             (2.9 ms) and, rarely, one window more (on a real 38-join mix: 17 of 37
             joins identical, the rest within 2.9 ms except two windows).
  valley     joins marked intentional (--valleys, or "valley": true / a
             "valley": {...} object on the transition, which the assembler
             ignores) are measured separately against the median of the
             surrounding +-60 s: depth, seconds below -4 / -8 dB, steepest
             descent and recovery in dB/s (1 s steps), where the lowest second
             falls. Their holes are reported but not counted as problems.

MASTER TEMPO CURVE (unless --no-tempo)
--------------------------------------
Local BPM of the mix's OWN kicks per --tempo-win (default 30 s) window: kick-band
onset envelope folded at 0.01 BPM steps within +-3% of the spec's anchor BPM of
the track playing there; the sharpest fold wins; windows with contrast <= 3 are
unreliable and left out of the summary. Reported: range, largest step between
neighbouring windows, number of descents >= --reversal-bpm (default 0.3 BPM) and
of direction changes (back-and-forth) beyond that. Beatless stretches (blend
tracks) are skipped.

VALIDATION (a real 38-join, 2.5 h master): placement 0.00 ms from the assembler's
offsets; rise rates, JOIN holes, valley depths and the tempo curve (114.11 ->
140.03 BPM, largest step 0.55 BPM, no descents) identical to independent
per-project measurements. About 6 min for 2.5 h.

OUTPUT
------
A readable table per join on stdout (and --md PATH), the full numbers as JSON
(--json PATH). Exit status 0 always; read the FLAGS column.

DEVELOPMENT (unless --no-dev)
-----------------------------
Per track, from development.py (cached section maps; no audio read here): played
source range, looped bars (a_loop), the most-developed section (peak), and how
many bars of the peak play SOLO before the next track's overlap begins. "SHORT"
when that is under 16 bars (32 for slow builders) - the track is handed over
before it is at its best. See development.py for the measure and the rule.

OPTIONS
-------
  --spec, --mix (required); --offsets; --json; --md; --joins; --valleys;
  --no-tempo; --tempo-win S; --hole-db DB; --rise-flag DBPS; --reversal-bpm BPM; --no-dev
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import scipy.signal as ss
import soundfile as sf
from scipy.optimize import nnls

from dj_mix.mix import assemble_beatmatch as ab

SR = ab.SR
ROOT = ab.ROOT


# --------------------------------------------------------------------------
# placement without audio
# --------------------------------------------------------------------------
class Ghost:
    """Length-only stand-in for an audio buffer; remembers where in the source
    it starts so trims done by prepare_timeline can be replayed."""

    def __init__(self, n: int, start: int = 0, idx: int | None = None):
        self.n, self.start, self.idx = int(n), int(start), idx
        self.shape = (self.n, 2)

    def __len__(self):
        return self.n

    def __getitem__(self, sl):
        if isinstance(sl, tuple):
            sl = sl[0]
        if not isinstance(sl, slice):
            raise TypeError("Ghost only supports slicing")
        a, b, _ = sl.indices(self.n)
        return Ghost(max(0, b - a), self.start + a, self.idx)

    flags = SimpleNamespace(writeable=True)

    def copy(self):
        return self

    def astype(self, *_a, **_k):
        return self


def placement(spec: dict):
    """prepare_timeline() on placeholders -> (timeline, per-track source info)."""
    proj = ROOT / "projects" / spec["project"]
    used = proj / spec.get("tracks_dir", "tracks/used")
    order = {(used / t["file"]).resolve(): i for i, t in enumerate(spec["tracks"])}
    info: dict[int, dict] = {}
    calls: list = []

    def fake_load(path, *_a, **_k):
        i = order[Path(path).resolve()]
        si = sf.info(str(path))
        n = int(round(si.frames * SR / si.samplerate))
        info[i] = {"path": str(path), "sr": si.samplerate}
        return Ghost(n, 0, i), 0.0

    def fake_stretch(y, sr, time_map, **_k):
        calls.append((y.idx, y.start, list(time_map), getattr(y, "loop", None)))
        return Ghost(time_map[-1][1], 0, y.idx)

    real_loop = ab.mv.loop_tail

    def fake_loop(y, sr, *, loop_s, times, crossfade_ms=20.0, preroll=False):
        # a_loop: remember the trimmed segment and the loop so source() can rebuild
        # the looped buffer for real; the placement only needs the new length.
        n = int(loop_s * sr)
        if not isinstance(y, Ghost) or n < 2 or times < 1 or n > len(y):
            return y if isinstance(y, Ghost) else real_loop(y, sr, loop_s=loop_s, times=times, crossfade_ms=crossfade_ms, preroll=preroll)
        g = Ghost(len(y) + times * n, y.start, y.idx)
        g.loop = {"seg_n": len(y), "loop_s": loop_s, "times": times, "crossfade_ms": crossfade_ms, "preroll": preroll}
        info.setdefault(y.idx, {})["loop"] = g.loop
        return g

    def fake_varispeed(y, grid_s, master_s, sr):
        # same bar map as the rubberband warp; source() resamples through it, which IS varispeed
        w, first = ab.timewarp_to_grid(y, np.asarray(grid_s), np.asarray(master_s))
        return w, first, 0.0

    real_perform = ab.perform
    ab.perform = SimpleNamespace(varispeed_to_grid=fake_varispeed, take_low_out=lambda *_a, **_k: None,
                                 MAX_VARISPEED=1.0, ladder=real_perform.ladder)
    real_load, real_rb = ab.load_norm, ab.rb_io
    ab.load_norm = fake_load
    ab.rb_io = SimpleNamespace(timemap_stretch=fake_stretch)
    ab.mv.loop_tail = fake_loop
    try:
        args = SimpleNamespace(target_lufs_seg=-16.0, lufs_clamp_db=12.0, peak_ceiling=-1.0,
                               headroom_db=-2.5, dump_offsets=None)
        import contextlib
        import io
        with contextlib.redirect_stdout(io.StringIO()):
            tl = ab.prepare_timeline(spec, args, used, proj / "analysis", None)
    finally:
        ab.load_norm, ab.rb_io, ab.perform = real_load, real_rb, real_perform
        ab.mv.loop_tail = real_loop
    for i, w in enumerate(tl.warped):
        info[i]["start"] = w.start if isinstance(w, Ghost) else 0
        info[i]["map"] = None
    for idx, start, tm, lp in calls:
        info[idx]["start"], info[idx]["map"] = start, tm
        if lp: info[idx]["loop"] = lp
    for i, w in enumerate(tl.warped):
        if info[i]["map"] is None:
            info[i]["n"] = len(w)
    return tl, info


_SRC_CACHE: dict[int, np.ndarray] = {}


def source(i: int, info: dict, tl) -> np.ndarray:
    """Track i alone, mono, as placed on the timeline (unfaded)."""
    if i in _SRC_CACHE:
        return _SRC_CACHE[i]
    for k in list(_SRC_CACHE):
        if abs(k - i) > 1:
            del _SRC_CACHE[k]
    d = info[i]
    y, sr = sf.read(d["path"], dtype="float32", always_2d=True)
    y = y.mean(1)
    if sr != SR:
        import soxr
        y = soxr.resample(y, sr, SR)
    y = y[d["start"]:]
    if d.get("loop"):
        lp = d["loop"]
        from dj_mix.rendering import moves as _mv
        y = _mv.loop_tail(y[:lp["seg_n"], None], SR, loop_s=lp["loop_s"], times=lp["times"],
                          crossfade_ms=lp["crossfade_ms"], preroll=lp.get("preroll", False))[:, 0]
    tm = d["map"]
    if tm is None:
        out = y[:d.get("n", len(y))]
    else:
        out = np.zeros(tm[-1][1], dtype=np.float32)
        for (i0, o0), (i1, o1) in zip(tm[:-1], tm[1:]):
            if o1 <= o0 or i1 <= i0:
                continue
            xo = np.arange(o1 - o0, dtype=np.float64) * ((i1 - i0) / (o1 - o0)) + i0
            out[o0:o1] = np.interp(xo, np.arange(len(y)), y)
    _SRC_CACHE[i] = out
    return out


# --------------------------------------------------------------------------
# measurement helpers
# --------------------------------------------------------------------------
def sos(kind, f):
    return ss.butter(4, f, kind, fs=SR, output="sos")


B3 = {"low": sos("low", 150), "mid": sos("band", [150, 2500]), "high": sos("high", 2500)}
BH = {"low": sos("low", 120), "mid": sos("band", [200, 1800]), "high": sos("high", 3000)}


def lv(x: np.ndarray, w: float = 1.0) -> np.ndarray:
    n = int(SR * w)
    k = len(x) // n
    return 20 * np.log10(np.sqrt((x[:k * n].reshape(k, n) ** 2).mean(1)) + 1e-9)


class Mix:
    def __init__(self, path):
        self.f = sf.SoundFile(str(path))
        self.dur = self.f.frames / self.f.samplerate
        if self.f.samplerate != SR:
            sys.exit(f"mix must be {SR} Hz")

    def seg(self, t0: float, n: int) -> np.ndarray:
        pad = max(0, -int(round(t0 * SR)))
        self.f.seek(max(0, int(round(t0 * SR))))
        x = self.f.read(n - pad, dtype="float32", always_2d=True).mean(1)
        x = np.concatenate([np.zeros(pad, np.float32), x])
        return np.pad(x, (0, n - len(x)))


def placed(src: np.ndarray, off_s: float, t0: float, n: int) -> np.ndarray:
    s = int(round((t0 - off_s) * SR))
    out = np.zeros(n, np.float32)
    a, b = max(0, s), min(len(src), s + n)
    if b > a:
        out[a - s:b - s] = src[a:b]
    return out


def align(m, S, lo, hi):
    import librosa
    em = librosa.onset.onset_strength(y=m[lo:hi], sr=SR, hop_length=128)
    es = librosa.onset.onset_strength(y=S[lo:hi], sr=SR, hop_length=128)
    if es.std() < 1e-9:
        return S, 0.0
    em, es = em - em.mean(), es - es.mean()
    c = np.correlate(em, es, "full")
    mid, w = len(c) // 2, int(0.5 * SR / 128)
    lag = (int(np.argmax(c[mid - w:mid + w + 1])) - w) * 128
    return (np.roll(S, lag) if lag else S), lag / SR * 1000


def first_at(lst, thr, hold: int = 4):
    """First index from which the value stays >= thr for `hold` entries."""
    for q in range(len(lst)):
        w = [v for v in lst[q:q + hold] if v is not None]
        if len(w) == len(lst[q:q + hold]) and w and min(w) >= thr:
            return q
    return None


def measure_join(k, spec, tl, info, mix, args, valley: bool) -> dict:
    t = spec["transitions"][k]
    mode = tl.modes[k]
    ov = ab.raw_overlap(mode, tl.offset[k], tl.lengths[k], tl.offset[k + 1], t.get("xfade_s", 24))
    ov = min(ov, tl.lengths[k], tl.lengths[k + 1])
    s0 = tl.offset[k + 1] / SR
    L = ov / SR
    bm = mode == "beatmatch"
    bar = (tl.bpb * 60.0 / tl.local_bpm(k)) if bm else None
    t0 = s0 - 30
    n = int((L + 60) * SR)
    m = mix.seg(t0, n)
    A = placed(source(k, info, tl), tl.offset[k] / SR, t0, n)
    B = placed(source(k + 1, info, tl), tl.offset[k + 1] / SR, t0, n)
    o0, o1 = 30 * SR, 30 * SR + ov
    A, shA = align(m, A, o0, o1)
    B, shB = align(m, B, o0, o1)
    nL = int(L)
    r = {"join": k + 1, "pair": [spec["tracks"][k]["file"], spec["tracks"][k + 1]["file"]],
         "mode": mode, "start_s": round(s0, 2), "overlap_s": round(L, 1),
         "bpm": round(tl.local_bpm(k), 2) if bm else None, "valley": valley,
         "src_shift_ms": [round(shA, 1), round(shB, 1)]}

    # holes
    rm, la, lb = lv(m), lv(A), lv(B)
    med = float(np.median(rm))
    laref = float(np.median(la[:30]))
    lbref = float(np.median(lb[30 + nL:])) if len(lb) > 30 + nL else float(np.median(lb))
    holes = []
    for q in range(30, min(30 + nL, len(rm))):
        if rm[q] - med < args.hole_db:
            own = max(la[q] - laref, lb[q] - lbref) < -5
            holes.append([q - 30, round(float(rm[q] - med), 1), "OWN" if own else "JOIN",
                          round(float(la[q] - laref), 1), round(float(lb[q] - lbref), 1),
                          round((q - 30) / bar, 1) if bar else None])
    jh = [h for h in holes if h[2] == "JOIN"]
    r["holes"] = {"join_s": len(jh), "own_s": len(holes) - len(jh),
                  "join_worst_db": min((h[1] for h in jh), default=None), "detail": holes}

    # rise rates
    rise = {}
    for b, so in B3.items():
        Mb, Ab, Bb = (lv(ss.sosfilt(so, x)) for x in (m, A, B))
        sm = ss.medfilt(Mb, 3)
        sl = (sm[2:] - sm[:-2]) / 2
        srise = float(sl[28:30 + nL].max()) if len(sl) > 30 else 0.0
        wj = wo = 0.0
        for q in range(28, min(32 + nL, len(Mb) - 1)):
            d = Mb[q + 1] - Mb[q]
            if d <= 3:
                continue
            if max(Ab[q + 1] - Ab[q], Bb[q + 1] - Bb[q]) >= d - 1.5:
                wo = max(wo, d)
            else:
                wj = max(wj, d)
        rise[b] = {"srise_dBps": round(srise, 1), "flag": srise > args.rise_flag,
                   "step_join_db": round(float(wj), 1), "step_own_db": round(float(wo), 1)}
    r["rise"] = rise

    if bm:
        nb = int(round(ov / (bar * SR)))
        bn = int(bar * SR)
        # handoff (NNLS share per bar)
        Mo, Ao, Bo = m[o0:o1], A[o0:o1], B[o0:o1]
        hand = {}
        for name, so in BH.items():
            fa, fb, fm = (ss.sosfilt(so, x) ** 2 for x in (Ao, Bo, Mo))
            share = []
            for j in range(nb):
                idx = np.arange(j * bn, min((j + 1) * bn, len(fm)))
                if len(idx) < 16:
                    break
                fr = np.array_split(idx, 8)
                ea = np.array([fa[f].mean() for f in fr])
                eb = np.array([fb[f].mean() for f in fr])
                em = np.array([fm[f].mean() for f in fr])
                (ga, gb), _ = nnls(np.c_[ea, eb], em)
                ca, cb = ga * ea.sum(), gb * eb.sum()
                share.append(float(cb / (ca + cb + 1e-20)))
            sh = np.array(share)
            fst = lambda th: int(np.argmax(sh > th)) if np.any(sh > th) else len(sh)  # noqa: E731
            hand[name] = {"cross_bar": fst(0.5), "span_10_90_bars": max(0, fst(0.9) - fst(0.1)),
                          "share": [round(x, 2) for x in share]}
        r["handoff"] = hand
        # entry levels (lstsq gains per bar, rel. to B's plateau)
        tot = nb + 32
        te = s0 - 16 * bar
        ne = tot * bn
        Mm = mix.seg(te, ne)
        Aa = placed(source(k, info, tl), tl.offset[k] / SR, te, ne)
        Bb_ = placed(source(k + 1, info, tl), tl.offset[k + 1] / SR, te, ne)
        lagA, lagB = int(round(shA * SR / 1000)), int(round(shB * SR / 1000))
        Aa = np.roll(Aa, lagA) if lagA else Aa
        Bb_ = np.roll(Bb_, lagB) if lagB else Bb_
        entry = {}
        for name, so in BH.items():
            fm, fa, fb = (ss.sosfilt(so, x) ** 2 for x in (Mm, Aa, Bb_))
            gB = []
            for q in range(min(tot, len(fm) // bn)):
                fr = np.array_split(np.arange(q * bn, (q + 1) * bn), 16)
                ea = np.array([fa[f].mean() for f in fr])
                eb = np.array([fb[f].mean() for f in fr])
                em = np.array([fm[f].mean() for f in fr])
                if eb.sum() < 1e-12:
                    gB.append(np.nan)
                    continue
                (_ga, gb), _ = nnls(np.c_[ea, eb], em)
                gB.append(gb)
            gB = np.array(gB, dtype=float)
            post = gB[16 + nb:]
            plat = np.nanmedian(post) if np.any(np.isfinite(post)) else np.nan
            raw_db = np.array([np.nan if not np.isfinite(x) or not np.isfinite(plat) or plat <= 0 else
                               max(-60.0, 10 * np.log10(max(x, 1e-9) / plat)) for x in gB])
            sm = np.array([np.nanmedian(raw_db[max(0, q - 1):q + 2]) if np.any(np.isfinite(raw_db[max(0, q - 1):q + 2]))
                           else np.nan for q in range(len(raw_db))])
            cur = [None if not np.isfinite(x) else round(float(x), 1) for x in sm[16:16 + nb + 4]]
            entry[name] = {f"bars_to_{abs(th)}": first_at(cur, th) for th in (-30, -20, -10, -3)}
            entry[name]["B_db_per_bar"] = cur
        r["entry"] = entry
        # kick phase
        import librosa
        lo = B3["low"]
        ea = librosa.onset.onset_strength(y=ss.sosfilt(lo, A[o0:o1]), sr=SR, hop_length=128)
        eb = librosa.onset.onset_strength(y=ss.sosfilt(lo, B[o0:o1]), sr=SR, hop_length=128)
        w = int(8 * bar * SR / 128)
        mx = int(0.06 * SR / 128)
        wins = []
        for s_ in range(0, min(len(ea), len(eb)) - w, w // 2):
            a_ = ea[s_:s_ + w] - ea[s_:s_ + w].mean()
            b_ = eb[s_:s_ + w] - eb[s_:s_ + w].mean()
            if a_.std() < 1e-6 or b_.std() < 1e-6:
                continue
            c = np.correlate(a_, b_, "full")
            mid = len(c) // 2
            sg = c[mid - mx:mid + mx + 1]
            if sg.max() / (np.sqrt((a_ ** 2).sum() * (b_ ** 2).sum()) + 1e-9) < 0.2:
                continue
            wins.append([round(s_ * 128 / SR / bar, 1), round((int(np.argmax(sg)) - mx) * 128 / SR * 1000, 1)])
        lags = [abs(x[1]) for x in wins]
        r["kick"] = {"windows": len(wins), "median_ms": round(float(np.median(lags)), 1) if lags else None,
                     "worst_ms": round(float(max(lags)), 1) if lags else None, "per_window": wins}

    if valley:
        tv0 = s0 - 60
        x = mix.seg(tv0, int((L + 120) * SR))
        rr = lv(x)
        sur = float(np.median(np.r_[rr[:50], rr[-50:]]))
        o = rr[50:70 + nL] - sur
        lo_i = int(np.argmin(o))
        d = np.diff(o)
        r["valley_m"] = {"depth_db": round(float(o[lo_i]), 1), "below4_s": int((o < -4).sum()),
                         "below8_s": int((o < -8).sum()),
                         "max_descent_dBps": round(float(-d[:lo_i].min()), 1) if lo_i > 0 else 0.0,
                         "max_recovery_dBps": round(float(d[lo_i:].max()), 1) if lo_i < len(d) else 0.0,
                         "lowest_at_s_from_join": lo_i - 10}
    flags = []
    if r["holes"]["join_s"] and not valley:
        flags.append(f"hole {r['holes']['join_s']}s ({r['holes']['join_worst_db']} dB)")
    for b, v in rise.items():
        if v["flag"]:
            flags.append(f"rise {b} {v['srise_dBps']}")
    if r.get("kick", {}).get("worst_ms") and r["kick"]["worst_ms"] >= 20:
        flags.append(f"kick {r['kick']['worst_ms']} ms")
    r["flags"] = flags
    return r


def tempo_curve(spec, tl, mix, win: float) -> list[dict]:
    import librosa
    anc = {a["track"]: float(a["bpm"]) for a in spec.get("beatmatch", {}).get("tempo_anchors", [])}
    out, t = [], 0.0
    lo = B3["low"]
    while t + win < mix.dur:
        mid = t + win / 2
        i = max(q for q in range(tl.n) if tl.offset[q] / SR <= mid)
        ks = sorted(anc)
        ref = anc.get(i + 1)
        if ref is None and ks:
            ref = anc[min(ks, key=lambda a: abs(a - (i + 1)))]
        if ref is None or not (tl.modes[min(i, tl.n - 2)] == "beatmatch" or (i and tl.modes[i - 1] == "beatmatch")):
            t += win
            continue
        x = mix.seg(t, int(win * SR))
        env = librosa.onset.onset_strength(y=ss.sosfilt(lo, x), sr=SR, hop_length=256)
        env = np.maximum(env - np.median(env), 0)
        tt = np.arange(len(env)) * 256 / SR
        best = None
        for b in np.arange(ref * 0.97, ref * 1.03, 0.01):
            p = 60 / b
            h, _ = np.histogram((tt % p) / p, bins=64, range=(0, 1), weights=env)
            c = h.max() / (np.median(h) + 1e-9)
            if best is None or c > best[0]:
                best = (c, b)
        out.append({"t": round(mid), "bpm": round(float(best[1]), 2), "contrast": round(float(best[0]), 1),
                    "track": i + 1})
        t += win
    return out


def tempo_summary(curve, rev: float) -> dict:
    rel = [x for x in curve if x["contrast"] > 3]
    if not rel:
        return {"windows": len(curve), "reliable": 0}
    bp = np.array([x["bpm"] for x in rel])
    d = np.diff(bp)
    big = d[np.abs(d) >= rev]
    turns = int(np.sum(np.diff(np.sign(big)) != 0)) if len(big) > 1 else 0
    return {"windows": len(curve), "reliable": len(rel), "min": float(bp.min()), "max": float(bp.max()),
            "max_step_bpm": round(float(np.abs(d).max()), 2) if len(d) else 0.0,
            "descents": int(np.sum(d <= -rev)), "direction_changes": turns}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--spec", required=True, type=Path)
    ap.add_argument("--mix", required=True, type=Path)
    ap.add_argument("--offsets", type=Path)
    ap.add_argument("--json", type=Path)
    ap.add_argument("--md", type=Path)
    ap.add_argument("--joins")
    ap.add_argument("--valleys", default="")
    ap.add_argument("--no-tempo", action="store_true")
    ap.add_argument("--tempo-win", type=float, default=30.0)
    ap.add_argument("--hole-db", type=float, default=-6.0)
    ap.add_argument("--rise-flag", type=float, default=3.0)
    ap.add_argument("--reversal-bpm", type=float, default=0.3)
    ap.add_argument("--no-dev", action="store_true", help="skip the per-track development report")
    args = ap.parse_args()
    from dj_mix import gate
    gate.enter(heavy=True)

    spec = json.loads(args.spec.read_text())
    tl, info = placement(spec)
    mix = Mix(args.mix)
    res: dict = {"spec": str(args.spec), "mix": str(args.mix)}
    if args.offsets:
        off = json.loads(args.offsets.read_text())
        dmax = max(abs(o["abs_start_s"] - tl.offset[o["i"]] / SR) for o in off)
        res["offsets_max_diff_ms"] = round(dmax * 1000, 2)
        print(f"rebuilt placement vs {args.offsets.name}: max offset difference {dmax * 1000:.2f} ms")
    valleys = {int(v) for v in args.valleys.split(",") if v.strip()}
    valleys |= {k + 1 for k, t in enumerate(spec["transitions"]) if t.get("valley")}
    joins = [int(j) for j in args.joins.split(",")] if args.joins else list(range(1, tl.n))
    res["joins"] = []
    for j in joins:
        r = measure_join(j - 1, spec, tl, info, mix, args, j in valleys)
        res["joins"].append(r)
        print(f"  join {j:2d} measured  {'; '.join(r['flags']) or 'ok'}", flush=True)
    if not args.no_tempo:
        res["tempo"] = tempo_curve(spec, tl, mix, args.tempo_win)
        res["tempo_summary"] = tempo_summary(res["tempo"], args.reversal_bpm)

    lines = ["| # | pair | mode | overlap | holes JOIN/OWN (worst) | cross bar L/M/H | 10-90 L/M/H | "
             "B -20/-3 dB bar L/M/H | srise L/M/H dB/s | kick med/worst ms | flags |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    nm = lambda f: f.rsplit(".flac", 1)[0].split(". ", 1)[-1].split(" - ")[0]  # noqa: E731
    for r in res["joins"]:
        h = r["holes"]
        hd = r.get("handoff")
        en = r.get("entry")
        kk = r.get("kick") or {}
        cell = lambda f: "/".join(str(f(b)) for b in ("low", "mid", "high"))  # noqa: E731
        lines.append(
            f"| {r['join']} | {nm(r['pair'][0])}→{nm(r['pair'][1])} | {r['mode']}{' (valley)' if r['valley'] else ''} | "
            f"{r['overlap_s']}s | {h['join_s']}/{h['own_s']} ({h['join_worst_db']}) | "
            f"{cell(lambda b: hd[b]['cross_bar']) if hd else '—'} | {cell(lambda b: hd[b]['span_10_90_bars']) if hd else '—'} | "
            f"{cell(lambda b: str(en[b]['bars_to_20']) + ',' + str(en[b]['bars_to_3'])) if en else '—'} | "
            f"{cell(lambda b: r['rise'][b]['srise_dBps'])} | "
            f"{kk.get('median_ms', '—')}/{kk.get('worst_ms', '—')} | {'; '.join(r['flags'])} |")
    vrows = [r for r in res["joins"] if r.get("valley_m")]
    if vrows:
        lines += ["", "| valley join | depth dB | <-4 dB s | <-8 dB s | descent dB/s | recovery dB/s |",
                  "|---|---|---|---|---|---|"]
        for r in vrows:
            v = r["valley_m"]
            lines.append(f"| {r['join']} | {v['depth_db']} | {v['below4_s']} | {v['below8_s']} | "
                         f"{v['max_descent_dBps']} | {v['max_recovery_dBps']} |")
    if "tempo_summary" in res:
        s = res["tempo_summary"]
        lines += ["", f"master tempo: {s.get('reliable')}/{s['windows']} reliable windows, "
                  f"{s.get('min')} → {s.get('max')} BPM, largest step {s.get('max_step_bpm')} BPM, "
                  f"descents ≥{args.reversal_bpm} BPM: {s.get('descents')}, direction changes: {s.get('direction_changes')}"]
    if not args.no_dev:
        # per-track development (development.py): played range, most-developed
        # section, how many bars of it play SOLO before the next overlap, loops.
        from dj_mix.mix import development as dv
        res["development"] = dv.report(spec)
        lines += ["", "| # | track | played (src bars) | loop bars | peak | peak solo bars | ok |", "|---|---|---|---|---|---|---|"]
        for d in res["development"]:
            if d.get("beatless"):
                lines.append(f"| {d['track']} | {nm(d['file'])} | beatless | — | — | — | — |"); continue
            lines.append(f"| {d['track']} | {nm(d['file'])} | {d['entry']}-{d['exit']} / {d['bars']} | {d['loop_bars']} | "
                         f"{d['peak'][0]}-{d['peak'][1]} | {d['peak_solo_bars']} | {'ok' if d['ok'] else 'SHORT'} |")
    table = "\n".join(lines)
    print("\n" + table)
    if args.md:
        args.md.write_text(table + "\n")
    if args.json:
        args.json.write_text(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
