#!/usr/bin/env python3
"""Measured harmonic clash for ONE join: do the two overlapping regions really hold
sustained pitched material, and if so, does it clash - bar by bar.

    dj-mix clash \
        --spec 'projects/<P>/recipes/configs/_arc_spec.json' --join 12
    ... --all                 # every join, one line each
    ... --all --json out.json # per-bar numbers for every join

Why this replaces key distance
------------------------------
The analysis `key` is a Krumhansl-Schmuckler fit to the WHOLE track's mean chroma.
On techno it is a rough hint at best: across two real mixes every one
of the 55 tracks has key_confidence 0.054-0.086, where 1/24 = 0.042 is a coin flip
over the 24 keys - i.e. barely above chance. And even a correct whole-track key says
nothing about the 24-64 bars that actually overlap: an A that is all pads in its
body may leave on a bare kick loop, and a B in "F#m" may enter on 32 bars of drums.
What decides whether a mid-band overlap is ugly is whether the two overlap REGIONS,
as they will sound together, carry sustained pitched energy that beats against each
other. So that is what is measured, from the waveform, per bar.

Which audio
-----------
For join k (A = track k, B = track k+1) the windows are exactly the spec's overlap:
  A: source bars [exit-N, exit), exit = A's own b_entry_bar + a_trim_bar (the
     assembler trims a_trim_bar relative to the already entry-trimmed grid), or the
     end of A when there is no trim;
  B: source bars [b_entry_bar, b_entry_bar + N);
  N = xfade_bars (or the spec's beatmatch.xfade_bars default).
Overlap bar j of A lines up with overlap bar j of B in the render, because the
assembler warps both onto one master grid. The measurement reads the SOURCE bars
on each track's own regular_grid instead of the warped buffers: rubberband's
timemap_stretch preserves pitch and the two tempos differ by < 2.5% inside every
join of both mixes, so a bar's pitch content is the same either way and nothing
has to be warped (or depend on rubberband's non-deterministic output). b_pretease
bars are not measured: the pretease is high-passed at >= 2 kHz, above the band.
Blend joins (mode "blend", xfade_s) use the last/first xfade_s seconds split into
pseudo-bars of B's bar length.

What is measured, per bar, in the mid band 150 Hz - 2.5 kHz
------------------------------------------------------------
The bass (< 150 Hz) is excluded: band_swap hands it over in one bar, so two bass
lines never sound together long enough to clash. Above 2.5 kHz is hats and air.
STFT 4096 / hop 512 at 22.05 kHz (5.4 Hz bins, 23 ms frames), then HPSS
(librosa median filtering, harmonic kernel 31 frames = 0.7 s, so only material
that holds still for most of a beat survives as "harmonic").

  harm_frac   harmonic power / (harmonic + percussive) power in the band.
  peak_frac   share of the band's harmonic power that sits in sharp spectral peaks
              of the bar-averaged harmonic spectrum (local max over +-2 bins and
              >= 10 dB above the bar's median). A pad or bassline is partials; a
              noise wash or reverb tail that HPSS calls "harmonic" is not.
  stability   energy-weighted mean cosine similarity between each frame's chroma
              and the bar's mean chroma: the same notes held through the bar.
  tonal_db    level of those peak partials relative to the bar's FULL-BAND power.
              A pitched line 30 dB under the kick is not what anyone hears.
  tonal       = harm_frac * peak_frac * stability, gated to 0 when tonal_db is
              below TONAL_DB_FLOOR. 0 = drums/noise, ~0.3+ = held chords/pads.
              TONAL_MIN 0.18, TONAL_DB_FLOOR -27 dB (calibration below).

When BOTH sides of a bar are tonal (>= TONAL_MIN):

  clash       added interval dissonance of the two chroma profiles:
                  D(p,q) = sum_ij p_i q_j R[interval class(i-j)]
                  clash  = D(pA,pB) - (D(pA,pA) + D(pB,pB)) / 2
              R is an interval-class roughness table (unison/octave 0, m2/M7 1.0,
              M2/m7 0.55, m3/M6 0.15, M3/m6 0.10, P4/P5 0.05, tritone 0.45),
              the usual consonance ranking. Subtracting each side's own
              self-dissonance means a track's own minor-7th chord does not count
              against the join - only the dissonance the PAIR adds. Chroma is
              built at A440 (tuning 0) for both sides, so a real detune between the
              tracks shows up as clash rather than being tuned away. 0 = the two
              hold the same pitch classes; a bar CLASHES at >= CLASH_BAR 0.20.
  roughness   Sethares/Plomp-Levelt sensory roughness between A's and B's top-24
              partials (bar-averaged harmonic spectrum), normalised by the
              product of their amplitudes, minus the mean of each side's own
              internal roughness. Reported alongside clash as the psychoacoustic
              cross-check; it does not drive the class (chroma clash tracks
              harmony across octaves, roughness only within a critical band).

Classification (thresholds calibrated on all 46 beatmatch + 1 blend joins of
two real techno mixes - the reasoning for every
number is in the comments on the constants)
  no_clash          fewer than BOTH_TONAL_MIN_BARS bars where both sides are
                    tonal: one or both sides are drums/noise there, the mid
                    overlap can be any length.
  compatible_tonal  both tonal, and clash bars <= CLASH_FRAC_MAX of the both-tonal
                    bars: a candidate for a LONG harmonic mid overlap.
  clashing          both tonal and clash bars > CLASH_FRAC_MAX: the mid overlap
                    must avoid `clash_bars` (critic_candidates places it in the
                    longest clean run instead of merely shortening it).

`clash_bars` (overlap-bar indices, 0-based) is reported for every class, because a
compatible join can still have a few bad bars the mid blend should not sit on.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from dj_mix.mix.assemble_beatmatch import ROOT, regular_grid

AN_SR = 22050
N_FFT = 4096
HOP = 512
BAND = (150.0, 2500.0)

# ---- thresholds (calibrated on real data) ------------------------------------
# Calibration set: every join of two real techno mixes (46 beatmatch
# + 1 blend) = 94 overlap sides, 3608 measured bars. Numbers below
# are from that run (`dj-mix clash --all` on both specs).
#
# TONAL_DB_FLOOR: the audibility/reliability gate. Self-consistency check: chroma
# of bar j vs bar j+4 of the SAME track (same loop -> should not "clash") has a
# median of 0.002-0.009 for every tonal_db bin from -27 dB up, but 0.12 at
# -30..-27 dB and 0.57 below -30 dB. Below -27 dB the measured pitch content is
# not stable even against itself, i.e. it is not something the ear tracks either.
TONAL_DB_FLOOR = -27.0
# TONAL_MIN: no clean trough exists in the per-bar tonal distribution (34% of bars
# are ~0 = drums only, the rest spread 0.05-0.6, median of all bars 0.13), so the
# threshold is definitional: 0.18 ~= harm_frac 0.5 x peak_frac 0.4 x stability
# 0.9, "at least half the mid band is held, 40% of it in sharp partials, and the
# same notes through the bar". Sensitivity: 0.15 flips 5 of 47 joins (all
# no_clash -> compatible/clashing on 2-4 bars), 0.22 flips 4 the other way;
# the joins near the edge are listed as borderline in the comparison report.
TONAL_MIN = 0.18
# A join needs at least this many bars where both sides are tonal before harmony is
# a question at all; the shortest mid blend any design uses is 4 bars.
BOTH_TONAL_MIN_BARS = 4
# CLASH_BAR (per bar): three reference distributions on the calibration set
#   same track, 4 bars apart (must be compatible):  p50 0.005  p90 0.08  p95 0.14
#   two random tonal bars from DIFFERENT tracks:     p25 0.07   p50 0.15  p75 0.25
#   the actual both-tonal join bars (150 bars):      p25 0.16   p50 0.27  p75 0.37
# and in interval terms a single held note against another scores R[ic]: fifths/
# fourths 0.05, thirds 0.10-0.15, tritone 0.45, seconds 0.55-1.0. 0.20 is above the
# whole same-track null up to p95 and above what two unrelated tonal tracks give
# on median, and sits between "thirds" and "tritone/seconds". Robust: 0.16-0.25
# changes the class of one join each way.
CLASH_BAR = 0.20
# A join is 'clashing' when more than this share of its both-tonal bars clash; up
# to that, the few clash bars are simply avoided by the mid blend's placement.
# On the calibration set the clashing joins are 80-100% clash bars except one
# (11/31 = 35%, borderline - its long clean run 21-38 is where the mid goes).
CLASH_FRAC_MAX = 0.35

R_IC = np.array([0.0, 1.0, 0.55, 0.15, 0.10, 0.05, 0.45])  # interval class 0..6
R = np.array([[R_IC[min((i - j) % 12, (j - i) % 12)] for j in range(12)]
              for i in range(12)])


# ---------------------------------------------------------------- windows ----
def _analysis(spec: dict, i: int) -> dict:
    proj = ROOT / "projects" / spec["project"]
    return json.loads((proj / "analysis" / (Path(spec["tracks"][i]["file"]).stem
                                           + ".json")).read_text())


def join_windows(spec: dict, k: int, n_bars: int | None = None):
    """[(t0, t1) per overlap bar] for A and B in SOURCE seconds, plus mode."""
    tr = spec["transitions"]
    r = tr[k]
    mode = r.get("mode", "blend")
    aa, ab = _analysis(spec, k), _analysis(spec, k + 1)
    ga, gb = regular_grid(aa), regular_grid(ab)
    if mode == "beatmatch":
        n = int(n_bars or r.get("xfade_bars")
                or spec.get("beatmatch", {}).get("xfade_bars", 16))
        a_entry = int(tr[k - 1].get("b_entry_bar", 0)) if k > 0 else 0
        trim = int(r.get("a_trim_bar", 0) or 0)
        exit_ = a_entry + trim if trim else len(ga) - 1
        exit_ = min(exit_, len(ga) - 1)
        b0 = int(r.get("b_entry_bar", 0) or 0)
        n = min(n, exit_, len(gb) - 1 - b0)
        wa = [(ga[exit_ - n + j], ga[exit_ - n + j + 1]) for j in range(n)]
        wb = [(gb[b0 + j], gb[b0 + j + 1]) for j in range(n)]
    else:
        xf = float(r.get("xfade_s", 24))
        bar = float(np.median(np.diff(gb)))
        n = max(1, int(xf // bar))
        da = float(aa["duration_s"])
        wa = [(da - xf + j * bar, da - xf + (j + 1) * bar) for j in range(n)]
        wb = [(j * bar, (j + 1) * bar) for j in range(n)]
    return wa, wb, mode


def _load(path: Path, t0: float, t1: float) -> np.ndarray:
    import librosa
    info = sf.info(str(path))
    s0, s1 = int(max(0, t0) * info.samplerate), int(t1 * info.samplerate)
    y, sr = sf.read(str(path), start=s0, stop=min(s1, info.frames),
                    dtype="float32", always_2d=True)
    y = y.mean(axis=1)
    return librosa.resample(y, orig_sr=sr, target_sr=AN_SR, res_type="soxr_hq")


# ---------------------------------------------------------------- features ---
def _freqs():
    return np.fft.rfftfreq(N_FFT, 1.0 / AN_SR)


def _pc_of_bins(f):
    with np.errstate(divide="ignore"):
        midi = 69 + 12 * np.log2(np.maximum(f, 1e-6) / 440.0)
    return np.mod(np.round(midi), 12).astype(int)


def _peaks(spec_db: np.ndarray, band: np.ndarray) -> np.ndarray:
    """Boolean mask of sharp partial peaks inside `band`."""
    x = spec_db
    pk = np.ones_like(x, dtype=bool)
    for d in (1, 2):
        pk &= x >= np.roll(x, d)
        pk &= x >= np.roll(x, -d)
    pk &= band
    pk &= x >= np.median(x[band]) + 10.0
    return pk


def side_bars(path: Path, wins: list) -> list[dict]:
    """Per-bar tonal features + chroma + partials for one side of a join."""
    import librosa
    t0, t1 = wins[0][0], wins[-1][1]
    y = _load(path, t0, t1)
    S = np.abs(librosa.stft(y, n_fft=N_FFT, hop_length=HOP))
    H, P = librosa.decompose.hpss(S, kernel_size=(31, 31), margin=1.0)
    f = _freqs()
    band = (f >= BAND[0]) & (f <= BAND[1])
    pc = _pc_of_bins(f)
    onehot = np.zeros((12, len(f)))
    onehot[pc[band], np.where(band)[0]] = 1.0
    H2, P2, S2 = H ** 2, P ** 2, S ** 2
    ft = np.arange(S.shape[1]) * HOP / AN_SR + t0 + (N_FFT / 2) / AN_SR
    out = []
    for (b0, b1) in wins:
        m = (ft >= b0) & (ft < b1)
        if m.sum() < 4:
            out.append(None)
            continue
        hb, pb = H2[band][:, m].sum(), P2[band][:, m].sum()
        tot = S2[:, m].sum() + 1e-20
        harm_frac = float(hb / (hb + pb + 1e-20))
        mean_h = H2[:, m].mean(axis=1)
        hdb = 10 * np.log10(mean_h + 1e-20)
        pk = _peaks(hdb, band)
        peak_pow = mean_h[pk].sum()
        peak_frac = float(peak_pow / (mean_h[band].sum() + 1e-20))
        tonal_db = float(10 * np.log10(peak_pow * m.sum() / tot + 1e-20))
        # chroma per frame, from peak bins only
        hp = H2[:, m] * pk[:, None]
        cf = onehot @ hp                                  # 12 x frames
        e = cf.sum(axis=0)
        p = cf.sum(axis=1)
        p = p / (p.sum() + 1e-20)
        cn = cf / (np.linalg.norm(cf, axis=0, keepdims=True) + 1e-20)
        pn = p / (np.linalg.norm(p) + 1e-20)
        stability = float(np.sum((pn @ cn) * e) / (e.sum() + 1e-20))
        tonal = harm_frac * peak_frac * stability      # gated later, in tonal_of()
        idx = np.where(pk)[0]
        top = idx[np.argsort(mean_h[idx])[::-1][:24]]
        out.append(dict(harm_frac=round(harm_frac, 3), peak_frac=round(peak_frac, 3),
                        stability=round(stability, 3), tonal_db=round(tonal_db, 1),
                        tonal=round(float(tonal), 3), chroma=p,
                        partials=(f[top], np.sqrt(mean_h[top]))))
    return out


def tonal_of(x: dict | None) -> float:
    """A bar's tonal score with the audibility gate applied."""
    if x is None or x["tonal_db"] < TONAL_DB_FLOOR:
        return 0.0
    return x["tonal"]


def chroma_clash(pa: np.ndarray, pb: np.ndarray) -> float:
    d = lambda p, q: float(p @ R @ q)
    return d(pa, pb) - 0.5 * (d(pa, pa) + d(pb, pb))


def _rough(fa, aa, fb, ab) -> float:
    """Sethares (1993) roughness between two partial sets, amplitude-normalised."""
    if len(fa) == 0 or len(fb) == 0:
        return 0.0
    F1, F2 = np.meshgrid(fa, fb, indexing="ij")
    A1, A2 = np.meshgrid(aa, ab, indexing="ij")
    s = 0.24 / (0.021 * np.minimum(F1, F2) + 19.0)
    df = np.abs(F1 - F2)
    r = A1 * A2 * (np.exp(-3.5 * s * df) - np.exp(-5.75 * s * df))
    return float(r.sum() / (aa.sum() * ab.sum() + 1e-20))


def roughness(pa, pb) -> float:
    (fa, aa), (fb, ab) = pa, pb
    return _rough(fa, aa, fb, ab) - 0.5 * (_rough(fa, aa, fa, aa) + _rough(fb, ab, fb, ab))


# ---------------------------------------------------------------- join -------
def measure_join(spec: dict, k: int, n_bars: int | None = None) -> dict | None:
    """Measured harmonic picture of join k, or None if it cannot be measured."""
    try:
        wa, wb, mode = join_windows(spec, k, n_bars)
    except Exception:
        return None
    proj = ROOT / "projects" / spec["project"]
    used = proj / spec.get("tracks_dir", "tracks/used")
    A = side_bars(used / spec["tracks"][k]["file"], wa)
    B = side_bars(used / spec["tracks"][k + 1]["file"], wb)
    return combine(A, B, mode)


def combine(A: list, B: list, mode: str = "beatmatch") -> dict:
    """Pair two sides' per-bar features into the join's per-bar picture + class."""
    bars = []
    for j, (x, y) in enumerate(zip(A, B)):
        if x is None or y is None:
            bars.append(dict(bar=j, tonal_a=0.0, tonal_b=0.0, both=False))
            continue
        ta, tb = tonal_of(x), tonal_of(y)
        both = ta >= TONAL_MIN and tb >= TONAL_MIN
        row = dict(bar=j, tonal_a=round(ta, 3), tonal_b=round(tb, 3),
                   tonal_db_a=x["tonal_db"], tonal_db_b=y["tonal_db"], both=both,
                   clash_raw=round(chroma_clash(x["chroma"], y["chroma"]), 4),
                   rough_raw=round(roughness(x["partials"], y["partials"]), 4))
        if both:
            row["clash"] = row["clash_raw"]
            row["roughness"] = row["rough_raw"]
        bars.append(row)
    return classify(bars, mode)


def classify(bars: list[dict], mode: str = "beatmatch") -> dict:
    n = len(bars)
    both = [b["bar"] for b in bars if b.get("both")]
    clash_bars = [b["bar"] for b in bars if b.get("both") and b["clash"] >= CLASH_BAR]
    if len(both) < BOTH_TONAL_MIN_BARS:
        cls = "no_clash"
    elif len(clash_bars) > CLASH_FRAC_MAX * len(both):
        cls = "clashing"
    else:
        cls = "compatible_tonal"
    ta = float(np.mean([b["tonal_a"] for b in bars])) if bars else 0.0
    tb = float(np.mean([b["tonal_b"] for b in bars])) if bars else 0.0
    cl = [b["clash"] for b in bars if b.get("both")]
    return dict(mode=mode, n_bars=n, cls=cls,
                tonal_a=round(ta, 3), tonal_b=round(tb, 3),
                tonal_frac_a=round(np.mean([b["tonal_a"] >= TONAL_MIN for b in bars]), 2),
                tonal_frac_b=round(np.mean([b["tonal_b"] >= TONAL_MIN for b in bars]), 2),
                both_tonal_bars=both, clash_bars=clash_bars,
                clash_median=round(float(np.median(cl)), 4) if cl else None,
                bars=bars)


def clean_window(res: dict, want: int, min_span: int = 4) -> tuple[float, float]:
    """(centre_bar, span_bars) for a mid blend that avoids res['clash_bars'].

    Longest run of non-clash bars; the blend is centred in it and as long as it
    (capped at `want`). If no clean run reaches `min_span`, the min_span-bar window
    with the lowest summed clash is used instead.
    """
    n = res["n_bars"]
    bad = np.zeros(n, dtype=bool)
    bad[res["clash_bars"]] = True
    best, run, start = (0, 0), 0, 0
    for j in range(n + 1):
        if j < n and not bad[j]:
            if run == 0:
                start = j
            run += 1
        else:
            if run > best[1]:
                best = (start, run)
            run = 0
    s, L = best
    if L >= min_span:
        span = min(L, want)
        return s + L / 2.0, float(span)
    cl = np.array([b.get("clash", 0.0) or 0.0 for b in res["bars"]])
    sums = np.convolve(cl, np.ones(min_span), "valid")
    j = int(np.argmin(sums)) if len(sums) else 0
    return j + min_span / 2.0, float(min_span)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--spec", required=True)
    ap.add_argument("--join", type=int)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--json")
    a = ap.parse_args()
    from dj_mix import gate
    gate.enter()
    spec = json.loads(Path(a.spec).read_text())
    ks = range(len(spec["transitions"])) if a.all else [a.join]
    allres = {}
    for k in ks:
        r = measure_join(spec, k)
        if r is None:
            print(f"join {k}: could not measure")
            continue
        allres[k] = r
        print(f"join {k:2d} {r['mode']:9s} {r['n_bars']:2d} bars  "
              f"tonal A {r['tonal_a']:.2f}({r['tonal_frac_a']:.0%}) "
              f"B {r['tonal_b']:.2f}({r['tonal_frac_b']:.0%})  "
              f"both {len(r['both_tonal_bars']):2d}  clash {len(r['clash_bars']):2d}  "
              f"med {r['clash_median']}  -> {r['cls']}", flush=True)
    if a.json:
        Path(a.json).write_text(json.dumps(allres, indent=1, default=float))


if __name__ == "__main__":
    main()
