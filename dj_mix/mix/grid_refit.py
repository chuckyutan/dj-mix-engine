#!/usr/bin/env python3
"""Refit every track's beat grid from its own kick waveform (STANDARD analysis step).

Run this after `dj-mix analyze` and BEFORE designing any beatmatch join:

    dj-mix grid-refit \
        --project "<Project>"                       # fit + write every tracks/used/*.flac
    ... --project "<Project>" --dry-run --json /tmp/fit.json   # report only, write nothing
    ... --project "<Project>" --files "04. Foo - Bar.flac" --dry-run
    ... --project "<Project>" --restore             # put the *_orig values back

WHY
---
assemble_beatmatch.regular_grid() builds a track's grid from the MEDIAN interval
of the analysis `downbeats_s` and the phase of the first one. Those downbeats are
quantised detections, and on one real 38-track mix the grid they give was wrong on
most tracks even though almost every track is a constant, integer BPM: tempo off by
up to 0.4% (127.604 vs 128.000 -> a full beat of slide in ~2 min) and phase off by
up to 217 ms. Two "beatmatched" kicks then flam or drift through an overlap -
which listeners hear as the mix's tempo wobbling. The fix is to measure the grid
from the kicks themselves.

THE FIT
-------
Low-passed (<150 Hz, 4th-order Butterworth) onset envelope at hop 128 / 22.05 kHz
(5.8 ms), median-subtracted. For every BPM within +-1.5% of the seed tempo
(essentia's tempo_bpm, or tempo_bpm_orig when the file was already refit) in
0.002 BPM steps, fold the envelope by the beat period over the WHOLE track
(96-bin weighted phase histogram, 3-bin circular smoothing) and keep the period
whose fold is sharpest (contrast = peak / median). Refined at 0.0005 BPM steps
within +-0.004. Beat phase = fold peak. The downbeat is the one of the four beat
phases nearest the original downbeat phase (median of the first 32 detected
downbeats mod bar), so bar numbers in existing specs keep their meaning.

STABILITY REPORT (whole track, written under "grid_fit" and printed)
-------------------------------------------------------------------
  bpm_fit / bpm_essentia / bpm_oldgrid   fitted, seed, and what regular_grid() used
  fold_contrast        sharpness of the whole-track fold. Clear 4/4 kicks: 6-45.
  kick_phase_vs_oldgrid_ms   where the kicks sit relative to the old grid's beat
  local_phase_err_ms   per 32-bar window (half-overlapping): phase of that
                       window's own fold relative to the global grid; None where
                       the window has no clear kick (window contrast < 2.0)
  local_err_max_ms     worst |local error| over windows with kicks
  kickless_windows / windows
  offbeat_windows      windows whose local phase sits >= 1/8 beat off the grid.
                       On real mixes this was always a kick-less stretch where the
                       bass takes the off-beat, not a tempo change - but listen.
  drift_ms             slope of a line through the local errors x track length:
                       how far the kicks slide end-to-end against a constant grid.
                       A real tempo ramp / live drift shows here (|drift| > 20 ms).
  wobble_ms            median |residual| after removing that line (> 15 ms = the
                       tempo moves around, not just one way)
  half_double          fold contrast at half and double the fitted tempo relative
                       to the fitted one, and the weaker/stronger beat ratio of the
                       2-beat fold. Flagged (as a thing to check by ear, never acted
                       on automatically) when alt_beat_ratio < 0.25 AND half > 1.2
                       (every other beat much weaker - the felt tempo may be half),
                       or double > 1.3 (half-beat periodicity sharper - double?).
                       Calibration, 38 real 4/4 tracks: alt 0.11-1.0,
                       half 0.65-1.8, double 0.57-1.22, all correctly fitted at
                       the integer BPM - so milder values are normal techno
                       (off-beat bass, accented kicks) and are not flagged.
  flags                human-readable warnings (drift, wobble, half/double,
                       kickless share, off-beat windows)
  no_grid              True when the track has no usable beat grid: fold_contrast
                       < --min-contrast (default 4.0), OR more than half of the
                       windows are kick-less, OR the windows with kicks disagree
                       with each other by more than 1/8 beat in more than half of
                       them. A typical beatless-ish track: contrast 1.6-2.8,
                       7 of 8 windows kick-less, phase jumping window to window.
                       Such a track must be joined with "mode": "blend" or dropped;
                       a no_grid track is NOT rewritten (its analysis is left as is).

WHAT IS WRITTEN (unless --dry-run)
----------------------------------
In projects/<P>/analysis/<stem>.json: downbeats_s, beats_s and tempo_bpm are
replaced with the fitted grid; the originals are kept ONCE as downbeats_s_orig,
beats_s_orig, tempo_bpm_orig (never overwritten by a re-run, so the tool is
idempotent and `--restore` always gets back the detector's values); the report
goes under "grid_fit" (local_phase_err_ms included). The assembler code is
unchanged: it simply reads the corrected downbeats, which is why the default render
path stays bit-identical for projects that were never refit. assemble_beatmatch
prints a warning for every warped track whose analysis has no "grid_fit" or is
flagged no_grid.

Beatless tracks (no tempo_bpm) are reported as {"beatless": true} and skipped.

OPTIONS
-------
  --project NAME     projects/NAME (tracks from --tracks-dir, analysis from analysis/)
  --tracks-dir DIR   relative to the project (default tracks/used)
  --files F [F ...]  only these filenames (default: every *.flac in the tracks dir)
  --dry-run          measure and print, do not touch analysis JSON
  --restore          copy *_orig back over the fitted values, drop grid_fit, exit
  --json PATH        also write the full per-track report here
  --min-contrast X   whole-track fold contrast below which a track is no_grid (4.0)
  --span PCT         search +-PCT % around the seed tempo (default 1.5)
  --workers N        parallel tracks (default 2; CPU rule: <= 2 heavy jobs, nice 10)
"""
from __future__ import annotations

import argparse
import json
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from dj_mix.paths import ROOT

SR = 22050
HOP = 128
WIN_BARS = 32


def _fold(env: np.ndarray, t: np.ndarray, period: float, mask=slice(None), bins: int = 96):
    ph = (t[mask] % period) / period
    h, _ = np.histogram(ph, bins=bins, range=(0, 1), weights=env[mask])
    return np.convolve(np.r_[h[-2:], h, h[:2]], np.ones(3) / 3, "valid")[1:-1]


def _contrast(h: np.ndarray) -> float:
    return float(h.max() / (np.median(h) + 1e-9))


def kick_envelope(path: Path) -> tuple[np.ndarray, np.ndarray]:
    import librosa
    import scipy.signal as ss
    y, _ = librosa.load(str(path), sr=SR, mono=True)
    lo = ss.sosfilt(ss.butter(4, 150, "low", fs=SR, output="sos"), y)
    env = librosa.onset.onset_strength(y=lo, sr=SR, hop_length=HOP)
    env = np.maximum(env - np.median(env), 0)
    return env, np.arange(len(env)) * HOP / SR


def fit_track(path: Path, a: dict, span_pct: float = 1.5, min_contrast: float = 4.0) -> dict:
    """Measure the grid of one track. Pure: returns the report + new grid arrays."""
    bpm0 = a.get("tempo_bpm_orig", a.get("tempo_bpm"))
    if not bpm0:
        return {"beatless": True}
    env, t = kick_envelope(path)
    best = None
    for b in np.arange(bpm0 * (1 - span_pct / 100), bpm0 * (1 + span_pct / 100), 0.002):
        h = _fold(env, t, 60 / b)
        c = _contrast(h)
        if best is None or c > best[0]:
            best = (c, b, h)
    c, bpm, h = best
    for b in np.arange(bpm - 0.004, bpm + 0.004, 0.0005):
        hh = _fold(env, t, 60 / b)
        cc = _contrast(hh)
        if cc > c:
            c, bpm, h = cc, b, hh
    beat = 60 / bpm
    phase = (np.argmax(h) + 0.5) / len(h) * beat
    bar = 4 * beat
    db0 = np.asarray(a.get("downbeats_s_orig", a["downbeats_s"]))
    orig_ph = float(np.median(db0[: min(len(db0), 32)] % bar)) if len(db0) else 0.0
    cands = [(phase + q * beat) % bar for q in range(4)]
    dphase = min(cands, key=lambda x: min(abs(x - orig_ph), bar - abs(x - orig_ph)))
    dur = float(a["duration_s"])
    downs = np.arange(dphase, dur, bar)
    beats = np.arange(phase % beat, dur, beat)

    # local 32-bar windows
    loc, centres, W = [], [], WIN_BARS * bar
    for s0 in np.arange(0, dur - W, W / 2):
        m = (t >= s0) & (t < s0 + W)
        hh = _fold(env, t, beat, m)
        if _contrast(hh) < 2.0:
            loc.append(None)
            continue
        pk = (np.argmax(hh) + 0.5) / len(hh) * beat
        loc.append(round(float(((pk - phase + beat / 2) % beat) - beat / 2) * 1000, 1))
        centres.append(s0 + W / 2)
    errs = np.array([x for x in loc if x is not None], dtype=float)
    eighth = beat / 8 * 1000
    offbeat = int(np.sum(np.abs(errs) >= eighth)) if len(errs) else 0
    drift = wobble = None
    on = errs[np.abs(errs) < eighth] if len(errs) else errs
    cn = np.array(centres)[np.abs(errs) < eighth] if len(errs) else np.array([])
    if len(on) >= 3:
        p = np.polyfit(cn, on, 1)
        drift = round(float(p[0] * dur), 1)
        wobble = round(float(np.median(np.abs(on - np.polyval(p, cn)))), 1)

    # half / double ambiguity
    c_half = _contrast(_fold(env, t, 2 * beat))
    c_double = _contrast(_fold(env, t, beat / 2))
    h2 = _fold(env, t, 2 * beat, bins=192)
    pk1 = int(np.argmax(h2))
    pk2 = (pk1 + 96) % 192
    win = lambda i: h2[[(i + d) % 192 for d in range(-3, 4)]].max()  # noqa: E731
    alt = float(min(win(pk1), win(pk2)) / (max(win(pk1), win(pk2)) + 1e-9))
    hd = {"half": round(c_half / c, 2), "double": round(c_double / c, 2), "alt_beat_ratio": round(alt, 2)}

    orig_bar = float(np.median(np.diff(db0))) if len(db0) > 1 else None
    og = (orig_bar and float(db0[0]) % (orig_bar / 4)) or 0
    n_win = len(loc)
    kickless = sum(1 for x in loc if x is None)
    no_grid = bool(c < min_contrast or (n_win and kickless > n_win / 2)
                   or (len(errs) and offbeat > len(errs) / 2))
    flags = []
    if no_grid:
        flags.append("NO GRID - blend only or drop")
    if drift is not None and abs(drift) > 20:
        flags.append(f"drift {drift:+.0f} ms end-to-end")
    if wobble is not None and wobble > 15:
        flags.append(f"wobble {wobble:.0f} ms")
    if alt < 0.25 and hd["half"] > 1.2:
        flags.append(f"every other beat much weaker (alt {alt:.2f}, half-tempo fold x{hd['half']}) "
                     "- check by ear whether the felt tempo is half")
    if hd["double"] > 1.3:
        flags.append(f"half-beat fold x{hd['double']} sharper - check for double tempo")
    if n_win and kickless:
        flags.append(f"kick-less windows {kickless}/{n_win}")
    if offbeat:
        flags.append(f"{offbeat} window(s) with kick-band phase >= 1/8 beat off "
                     "(usually bass on the off-beat in a kick-less stretch)")
    return {
        "bpm_fit": round(float(bpm), 3), "bpm_essentia": round(float(bpm0), 3),
        "bpm_oldgrid": round(240 / orig_bar, 3) if orig_bar else None,
        "fold_contrast": round(float(c), 1),
        "kick_phase_vs_oldgrid_ms": round((((phase - og) + beat / 2) % beat - beat / 2) * 1000, 1),
        "local_phase_err_ms": loc,
        "local_err_max_ms": round(float(np.abs(errs).max()), 1) if len(errs) else None,
        "kickless_windows": kickless, "windows": n_win, "offbeat_windows": offbeat,
        "drift_ms": drift, "wobble_ms": wobble, "half_double": hd,
        "no_grid": no_grid, "flags": flags,
        "_grid": {"downbeats_s": [round(float(x), 5) for x in downs],
                  "beats_s": [round(float(x), 5) for x in beats], "tempo_bpm": float(bpm)},
    }


def _job(job):
    path, jp, span, minc = job
    a = json.loads(Path(jp).read_text())
    return Path(path).name, fit_track(Path(path), a, span, minc)


def write_fit(jp: Path, r: dict) -> None:
    a = json.loads(jp.read_text())
    for k in ("downbeats_s", "beats_s", "tempo_bpm"):
        a.setdefault(k + "_orig", a[k])
    a.update(r["_grid"])
    a["grid_fit"] = {k: v for k, v in r.items() if k != "_grid"}
    jp.write_text(json.dumps(a, ensure_ascii=False))


def restore(jp: Path) -> bool:
    a = json.loads(jp.read_text())
    if "tempo_bpm_orig" not in a:
        return False
    for k in ("downbeats_s", "beats_s", "tempo_bpm"):
        a[k] = a.pop(k + "_orig")
    a.pop("grid_fit", None)
    jp.write_text(json.dumps(a, ensure_ascii=False))
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--project", required=True)
    ap.add_argument("--tracks-dir", default="tracks/used")
    ap.add_argument("--files", nargs="+")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--restore", action="store_true")
    ap.add_argument("--json", type=Path)
    ap.add_argument("--min-contrast", type=float, default=4.0)
    ap.add_argument("--span", type=float, default=1.5)
    ap.add_argument("--workers", type=int, default=2)
    args = ap.parse_args()
    from dj_mix import gate
    gate.enter()

    P = ROOT / "projects" / args.project
    tdir, adir = P / args.tracks_dir, P / "analysis"
    files = args.files or sorted(f.name for f in tdir.glob("*.flac"))
    if args.restore:
        for f in files:
            print(f[:48], "restored" if restore(adir / (Path(f).stem + ".json")) else "no *_orig - untouched")
        return
    jobs = [(str(tdir / f), str(adir / (Path(f).stem + ".json")), args.span, args.min_contrast) for f in files]
    with Pool(max(1, args.workers)) as po:
        results = po.map(_job, jobs)
    out = {}
    for (f, r), job in zip(results, jobs):
        if r.get("beatless"):
            print(f"{f[:44]:44}  beatless (no tempo) - blend only")
        else:
            print(f"{f[:44]:44}  fit {r['bpm_fit']:8.3f}  oldgrid {r['bpm_oldgrid']}  ess {r['bpm_essentia']}  "
                  f"contrast {r['fold_contrast']:5.1f}  kick-vs-old {r['kick_phase_vs_oldgrid_ms']:+6.1f} ms  "
                  f"local max {r['local_err_max_ms']}  drift {r['drift_ms']}  "
                  + ("; ".join(r["flags"]) if r["flags"] else "ok"))
            if not args.dry_run and not r["no_grid"]:
                write_fit(Path(job[1]), r)
        out[f] = {k: v for k, v in r.items() if k != "_grid"}
    if args.json:
        args.json.write_text(json.dumps(out, ensure_ascii=False, indent=1))
    if args.dry_run:
        print("(dry run - analysis JSON untouched)")


if __name__ == "__main__":
    main()
