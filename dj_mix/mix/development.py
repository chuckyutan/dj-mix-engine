#!/usr/bin/env python3
"""Track DEVELOPMENT map: where a track gets "good" (most developed), per bar.

    dj-mix development \
        --project "<Project>"                 # every tracks/used/*.flac, cached
    ... --project "<Project>" --files "03. Foo - Bar.flac" --force
    ... --spec 'projects/<P>/recipes/configs/_arc_spec.json'   # + report vs play ranges

WHY
---
Listeners heard tracks being handed over before they "got good": a track that
builds layer by layer was faded out while it was still building. A mean-level
window is a weak proxy for that (a track can be loud and still thin). What makes
a section feel developed is how MANY things are playing, whether drums and a
sustained tonal layer are both there, and whether new sounds are still arriving.
So that is measured, per bar on the track's own (kick-refit) grid.

PER-BAR FEATURES (22.05 kHz mono, STFT 2048 / hop 512, HPSS on the magnitude)
-----------------------------------------------------------------------------
  layers      number of ACTIVE elements, 0..8: six log bands (40-150, 150-400,
              400-1000, 1000-2500, 2500-6000, 6000-11000 Hz), each active when
              its bar level is within 6 dB of that band's 90th percentile over
              the track; plus "harmonic present" (HPSS harmonic 150-2500 Hz within
              6 dB of its p90) and "percussive present" (HPSS percussive full band
              within 6 dB of its p90).
  drums       percussive onsets per bar (onset detection on the HPSS percussive
              part), divided by the track's p90.
  onsets      all onsets per bar / p90 (rhythmic density of everything).
  novelty     cosine distance between this 4-bar block's mean mel spectrum and
              the previous block's - new sounds arriving / section changes.
  score       0..1 = 0.5 * layers/8 + 0.2 * drums + 0.15 * onsets + 0.15 * harmonic
              presence (0/1 per bar), each clipped to 0..1, smoothed with an 8-bar
              centred mean. "Most developed" = highest score.

SECTION MAP
-----------
  peak (most developed) = among the runs of bars whose smoothed score is
              >= 0.92 * its maximum (runs < 8 bars ignored), the LATEST run whose
              mean score is within 0.02 of the best run's (a track that builds
              reaches the same level again after a breakdown, and the later one is
              the developed one), snapped to the 8-bar phrase grid;
              `peak_start` / `peak_end`. `fullest16` = start of the
              best 16-bar window (mean score), for reference.
  intro       bars from 0 while score < 0.5 * max. `beatless_intro_bars` = bars
              from 0 with no percussive layer at all.
  build       from the end of the intro to peak_start.
  outro       the trailing bars where the score stays < 0.6 * max to the end.
  slow_build  True when peak_start - intro_end >= 96 bars (needs a longer solo).

PLAY-RANGE RULE (applied by the design scripts; reported by verify_mix.py)
-------------------------------------------------------------------------------
  The peak plays SOLO for >= 16 bars (>= 32 for slow builders) before the next
  track's overlap starts; the overlap starts after the peak unless the outro is
  the better handover. Entry keeps the intro that builds what the main section
  pays off, except a long beatless prelude (>= 32 bars without drums) that would
  stall the arc - decided per track. When the peak comes too late / the track
  ends too soon after it, an 8/16-bar phrase-aligned PEAK LOOP (`a_loop`) makes
  room for the overlap; `loop_seam()` checks the seam (level step per band and
  sample-jump click ratio) on the source before it is used.

CLIMAX + LOOP CHOICE - `climax()`, `choose_loop()`
--------------------------------------------------
Taking the "peak" as the loudest 16-bar mean, and shortening loops to 8 bars to
cut a seam step measured on total RMS, is not enough. On one real track that
cut inside a decaying phrase (mid +8.9 -> +5.9 dB), so every seam
jumped back up (+3 dB) every ~16 s, and the real climax a bar later (high band
+15 dB) never played. Rule now:
  climax      per BAND (low <150, mid 150-2500, high >2500 Hz), per bar, dB rel.
              the band's median; intensity = mean of the three band levels +
              8 dB * development score, 4-bar smoothed. climax bar = argmax;
              climax_end = end of the contiguous run around it within 2 dB of
              that max, rounded UP to the 8-bar phrase. Nothing may be cut or
              looped before climax_end (a_trim_bar >= loop end >= climax_end).
  candidates  phrase-aligned (8-bar) regions [L0, L1) with L0 >= climax_end,
              length 16/24/32 bars, inside the track. If none fits after the
              climax, the steadiest late section (L0 >= 60% of the track) is
              searched instead (`climax_phrase`): a region from the second half
              of the track that ENDS at/after climax_end, i.e. the climax phrase
              itself is held after it has played through once.
  gates       seam: per band, level of the 2 beats before L1 (end of each pass)
              vs the 2 beats before L0 (the loop start's own lead-in, which the
              1-beat pre-roll crossfade fades into) - beat resolution (STFT hop
              23 ms), within `max_seam_db` (1.2, i.e. "~1 dB"). After the crossfade the audio
              IS the loop start's own continuation, so this is the only step.
              (A decaying loop fails here: its lead-in is louder than its end.)
              Trajectory: least-squares per-bar slope x length per band within
              `max_drift_db` (2.0) - no strong rise /
              decay inside the loop. repeats (times) 1..3, the fewest that let
              the next overlap start at/after climax_end.
  preference  highest end<->start similarity: cosine of mean chroma + log-mel of
              the bar before L1 vs the bar before L0, and bar L1 vs bar L0
              (mean), minus 0.05 per dB of worst seam step.
  none passes -> no loop: the track plays to its own end (outro) and the
              overlap is shortened so it starts at/after climax_end (min 16
              bars). The caller reports it.
  Seam crossfade: 1 beat, overlapped (a_loop.crossfade_beats, moves.loop_tail
  preroll=True). `master_seams()` re-measures every seam per band in the render.

Cached per track as analysis/<stem>_development.json (keyed by the grid's bpm and
phase, so a grid refit invalidates it).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from dj_mix.paths import ROOT

BANDS = [(40, 150), (150, 400), (400, 1000), (1000, 2500), (2500, 6000), (6000, 11000)]
SR = 22050
NFFT, HOP = 2048, 512


def _grid(a: dict) -> np.ndarray:
    from dj_mix.mix.assemble_beatmatch import regular_grid
    return regular_grid(a)


def measure(path: Path, a: dict) -> dict:
    import librosa
    g = _grid(a)
    y, _ = librosa.load(str(path), sr=SR, mono=True)
    S = np.abs(librosa.stft(y, n_fft=NFFT, hop_length=HOP))
    H, Pm = librosa.decompose.hpss(S, kernel_size=31)
    f = librosa.fft_frequencies(sr=SR, n_fft=NFFT)
    t = librosa.frames_to_time(np.arange(S.shape[1]), sr=SR, hop_length=HOP)
    nb = len(g) - 1
    fr = [(np.searchsorted(t, g[b]), max(np.searchsorted(t, g[b + 1]), np.searchsorted(t, g[b]) + 1)) for b in range(nb)]

    def band_db(M, lo, hi):
        m = (f >= lo) & (f < hi)
        e = (M[m] ** 2).sum(0)
        return np.array([10 * np.log10(e[s:e_].mean() + 1e-12) for s, e_ in fr])
    act = []
    for lo, hi in BANDS:
        v = band_db(S, lo, hi); act.append(v >= np.percentile(v, 90) - 6)
    hv = band_db(H, 150, 2500); harm = hv >= np.percentile(hv, 90) - 6
    pv = band_db(Pm, 20, 11000); perc = pv >= np.percentile(pv, 90) - 6
    layers = np.sum(act, 0) + harm + perc
    yp = librosa.istft(Pm * np.exp(1j * np.angle(librosa.stft(y, n_fft=NFFT, hop_length=HOP))), hop_length=HOP, length=len(y))
    on_p = librosa.onset.onset_detect(y=yp, sr=SR, hop_length=HOP, units="time")
    on_a = librosa.onset.onset_detect(y=y, sr=SR, hop_length=HOP, units="time")
    cnt = lambda on: np.array([((on >= g[b]) & (on < g[b + 1])).sum() for b in range(nb)], float)
    dr, oa = cnt(on_p), cnt(on_a)
    dr = np.clip(dr / (np.percentile(dr, 90) + 1e-9), 0, 1); oa = np.clip(oa / (np.percentile(oa, 90) + 1e-9), 0, 1)
    mel = librosa.feature.melspectrogram(S=S ** 2, sr=SR, n_mels=48)
    mb = np.array([np.log1p(mel[:, s:e_].mean(1)) for s, e_ in fr])
    nov = np.zeros(nb)
    for b in range(4, nb):
        x, z = mb[b - 4:b].mean(0), mb[max(0, b - 8):b - 4].mean(0) if b >= 8 else mb[0:1].mean(0)
        nov[b] = 1 - float(np.dot(x, z) / (np.linalg.norm(x) * np.linalg.norm(z) + 1e-9))
    raw = 0.5 * layers / 8 + 0.2 * dr + 0.15 * oa + 0.15 * harm
    sm = np.convolve(np.pad(raw, (4, 3), mode="edge"), np.ones(8) / 8, "valid")
    mx = float(sm.max())
    good = sm >= 0.92 * mx
    runs, s0 = [], None
    for b, v in enumerate(list(good) + [False]):
        if v and s0 is None: s0 = b
        if not v and s0 is not None: runs.append((s0, b)); s0 = None
    runs = [r for r in runs if r[1] - r[0] >= 8] or [max(runs, key=lambda r: r[1] - r[0])] if runs else [(int(np.argmax(sm)), int(np.argmax(sm)) + 8)]
    # Tracks that "get better as they develop" often reach the same score twice;
    # the LATER run is the developed one (the early one is usually the first full
    # groove before the breakdown). Pick the latest run whose mean score is within
    # 0.02 of the best run's mean.
    means = [float(sm[a_:b_].mean()) for a_, b_ in runs]
    best = max(means)
    ps, pe = [r for r, m_ in zip(runs, means) if m_ >= best - 0.02][-1]
    ps8, pe8 = ps // 8 * 8, max(ps // 8 * 8 + 8, (pe + 4) // 8 * 8)
    w16 = np.convolve(sm, np.ones(16) / 16, "valid")
    intro = next((b for b in range(nb) if sm[b] >= 0.5 * mx), 0)
    beatless = next((b for b in range(nb) if perc[b] and dr[b] > 0.2), 0)
    outro = nb
    while outro > 0 and sm[outro - 1] < 0.6 * mx: outro -= 1
    return {"bpm": round(240 / float(np.median(np.diff(g))), 3), "phase": round(float(g[0]), 4), "bars": int(nb),
            "peak_start": int(ps8), "peak_end": int(min(pe8, nb)), "peak_raw": [int(ps), int(pe)],
            "fullest16": int(np.argmax(w16)) if len(w16) else 0, "intro_end": int(intro),
            "beatless_intro_bars": int(beatless), "outro_start": int(outro),
            "slow_build": bool(ps8 - intro >= 96), "score_max": round(mx, 3),
            "score": [round(float(v), 3) for v in sm], "layers": [int(v) for v in layers],
            "novelty": [round(float(v), 3) for v in nov]}


def load(project: str, file: str, force: bool = False) -> dict | None:
    proj = ROOT / "projects" / project
    stem = Path(file).stem
    a = json.loads((proj / "analysis" / (stem + ".json")).read_text())
    if not a.get("tempo_bpm"):
        return None
    cp = proj / "analysis" / (stem + "_development.json")
    g = _grid(a)
    key = [round(240 / float(np.median(np.diff(g))), 3), round(float(g[0]), 4)]
    if cp.exists() and not force:
        d = json.loads(cp.read_text())
        if [d.get("bpm"), d.get("phase")] == key:
            return d
    d = measure(proj / "tracks" / "used" / file, a)
    cp.write_text(json.dumps(d, ensure_ascii=False))
    return d


def loop_seam(path: Path, a: dict, entry_bar: int, trim_bar_rel: int, loop_bars: int, times: int,
              crossfade_ms: float = 20.0) -> dict:
    """Build A's looped tail exactly as the assembler does (dj_mix.rendering.moves.loop_tail
    on the entry..trim segment) and measure every seam: per-band level step (100 ms RMS
    after vs before, <150 / 150-2500 / >2500 Hz, dB) and click ratio (max |sample jump|
    within +-2 ms of the seam / the segment's p99.9 jump). The step is compared with
    the NATURAL step the music makes entering the same bar in the original
    (`excess_db`): every bar line steps up on the kick, only the excess is the seam."""
    import scipy.signal as ss
    import soundfile as sf

    from dj_mix.rendering import moves as mv
    g = _grid(a)
    y, sr = sf.read(str(path), always_2d=True)
    s0, s1 = int(g[entry_bar] * sr), int(g[entry_bar + trim_bar_rel] * sr)
    seg = y[s0:s1].astype(np.float32)
    bar_len = float(np.median(np.diff(g)))
    out = mv.loop_tail(seg, sr, loop_s=loop_bars * bar_len, times=times, crossfade_ms=crossfade_ms)
    m = out.mean(1); orig = y.mean(1).astype(np.float32)
    jumps = np.abs(np.diff(m)); ref = float(np.percentile(jumps, 99.9)) + 1e-9
    w = int(0.1 * sr)

    def steps(x, p):
        r = []
        for lo, hi in ((None, 150), (150, 2500), (2500, None)):
            if lo is None: so = ss.butter(4, hi, "low", fs=sr, output="sos")
            elif hi is None: so = ss.butter(4, lo, "high", fs=sr, output="sos")
            else: so = ss.butter(4, [lo, hi], "band", fs=sr, output="sos")
            z = ss.sosfilt(so, x[max(0, p - 4 * w):p + 4 * w]); c = min(4 * w, p)
            b_, a_ = z[c - w:c], z[c:c + w]
            r.append(20 * np.log10((np.sqrt(np.mean(a_ ** 2)) + 1e-9) / (np.sqrt(np.mean(b_ ** 2)) + 1e-9)))
        return r
    # Reference: the SAME bar boundary as the music itself crosses it. A seam jumps
    # from the end of bar trim-1 into bar trim-loop_bars; in the original the music
    # enters bar trim-loop_bars from bar trim-loop_bars-1. Every bar line has a
    # level step (the kick on the one), so only the EXCESS over that is the seam.
    p_nat = int(g[entry_bar + trim_bar_rel - loop_bars] * sr)
    nat = steps(orig, p_nat)
    res = []
    for k in range(times):
        p = len(seg) + int(round(k * loop_bars * bar_len * sr))
        st = steps(m, p)
        j = int(0.002 * sr)
        res.append({"seam": k + 1, "step_db_low_mid_high": [round(v, 1) for v in st],
                    "natural_step_db": [round(v, 1) for v in nat],
                    "excess_db": [round(a_ - b_, 1) for a_, b_ in zip(st, nat)],
                    "click_ratio": round(float(jumps[p - j:p + j].max() / ref), 2)})
    return {"seams": res, "worst_step_db": max(abs(x) for s in res for x in s["step_db_low_mid_high"]),
            "worst_excess_db": max(abs(x) for s in res for x in s["excess_db"]),
            "worst_click_ratio": max(s["click_ratio"] for s in res)}


def _band_frames(path: Path):
    import librosa
    y, _ = librosa.load(str(path), sr=SR, mono=True)
    S = np.abs(librosa.stft(y, n_fft=NFFT, hop_length=HOP)) ** 2
    f = librosa.fft_frequencies(sr=SR, n_fft=NFFT)
    bands = np.stack([S[(f >= lo) & (f < hi)].sum(0) for lo, hi in ((20, 150), (150, 2500), (2500, 11025))])
    chroma = librosa.feature.chroma_stft(S=S, sr=SR)
    mel = np.log1p(librosa.feature.melspectrogram(S=S, sr=SR, n_mels=48))
    t = librosa.frames_to_time(np.arange(S.shape[1]), sr=SR, hop_length=HOP)
    return bands, chroma, mel, t


def _lvl(P, t, a, b):
    i, j = np.searchsorted(t, a), max(np.searchsorted(t, b), np.searchsorted(t, a) + 1)
    return 10 * np.log10(P[:, i:j].mean(1) + 1e-12)


def climax(project: str, file: str, _bf=None) -> dict:
    """Per-band climax (see CLIMAX + LOOP CHOICE in the module doc)."""
    proj = ROOT / "projects" / project
    a = json.loads((proj / "analysis" / (Path(file).stem + ".json")).read_text())
    g = _grid(a); nb = len(g) - 1
    bands, chroma, mel, t = _bf or _band_frames(proj / "tracks" / "used" / file)
    L = np.array([_lvl(bands, t, g[b], g[b + 1]) for b in range(nb)])   # nb x 3
    L = L - np.median(L, 0)
    d = load(project, file)
    sc = np.array(d["score"][:nb]) if d else np.zeros(nb)
    inten = L.mean(1) + 8 * sc
    sm = np.convolve(np.pad(inten, (2, 1), mode="edge"), np.ones(4) / 4, "valid")
    c = int(np.argmax(sm)); e = c
    while e + 1 < nb and sm[e + 1] >= sm[c] - 2: e += 1
    end = min(nb, (e + 1 + 7) // 8 * 8)
    return {"bars": nb, "climax_bar": c, "climax_end": end, "band_db_at_climax": [round(float(v), 1) for v in L[c]],
            "levels": L, "grid": g, "frames": (bands, chroma, mel, t)}


def choose_loop(project: str, file: str, overlap_bars: int, max_seam_db: float = 1.2,
                max_drift_db: float = 2.0, lengths=(16, 24, 32), max_times: int = 3) -> dict:
    """Pick the a_loop region for a track (module doc CLIMAX + LOOP CHOICE).
    Returns {climax..., loop: {L0, L1, bars, times, seam_db, drift_db, sim} | None,
    candidates_tested, rejected_reasons}."""
    cx = climax(project, file)
    g, L, nb = cx["grid"], cx["levels"], cx["bars"]
    bands, chroma, mel, t = cx["frames"]
    beat = float(np.median(np.diff(g))) / 4
    feat = np.vstack([chroma / (chroma.max(0, keepdims=True) + 1e-9), mel / (mel.max() + 1e-9)])

    def fv(b):
        i, j = np.searchsorted(t, g[b]), np.searchsorted(t, g[b + 1])
        return feat[:, i:max(j, i + 1)].mean(1)

    def cos(x, z): return float(np.dot(x, z) / (np.linalg.norm(x) * np.linalg.norm(z) + 1e-9))

    def test(L0, L1):
        tl = lambda s0, s1: _lvl(bands, t, s0, s1)
        st = [tl(g[L1] - 2 * beat, g[L1]) - tl(g[L0] - 2 * beat, g[L0])]
        seam = float(np.max(np.abs(st)))
        x = np.arange(L1 - L0)
        dr3 = [float(np.polyfit(x, L[L0:L1, k], 1)[0] * (L1 - L0)) for k in range(3)]
        drift = max(abs(v) for v in dr3)
        sim = (cos(fv(L1 - 1), fv(L0 - 1)) + (cos(fv(L1), fv(L0)) if L1 < nb else cos(fv(L1 - 1), fv(L0)))) / 2
        return seam, drift, sim, [[round(float(v), 1) for v in s] for s in st] + [[round(v, 1) for v in dr3]]

    res = {k: cx[k] for k in ("bars", "climax_bar", "climax_end", "band_db_at_climax")}
    rej, best = [], None
    allc = []
    for phase, lo in (("after_climax", cx["climax_end"]), ("climax_phrase", max(8, int(0.5 * nb) // 8 * 8))):
        for L0 in range((lo + 7) // 8 * 8, nb, 8):
            for n in lengths:
                L1 = L0 + n
                if L1 > nb or L1 < cx["climax_end"]: continue
                seam, drift, sim, st = test(L0, L1)
                need = max(0, overlap_bars - (L1 - cx["climax_end"]))
                times = max(1, -(-need // n))
                why = []
                if seam > max_seam_db: why.append(f"seam {seam:.1f}dB")
                if drift > max_drift_db: why.append(f"drift {drift:.1f}dB")
                if times > max_times: why.append(f"needs {times}x")
                allc.append((max(seam / max_seam_db, drift / max_drift_db), L0, L1, round(seam, 1), round(drift, 1), round(sim, 3), st))
                if why: rej.append(f"{L0}-{L1}: " + ", ".join(why)); continue
                score = sim - 0.05 * seam
                if best is None or score > best["score"]:
                    best = {"L0": L0, "L1": L1, "bars": n, "times": int(times), "seam_db": round(seam, 2),
                            "seam_steps_db": st[0], "drift_per_band_db": st[1], "drift_db": round(drift, 2), "sim": round(sim, 3),
                            "score": score, "phase": phase}
        if best: break
    res.update(loop=best, candidates_tested=len(rej) + (1 if best else 0), rejected=rej[-12:],
               nearest=sorted(allc)[:3])
    return res


def master_seams(mix: Path, seams_s: list[float], beat_s: float) -> list[list[float]]:
    """Per-band (low/mid/high) level step at each loop seam in a rendered mix:
    2 beats after vs 2 beats before the seam MINUS the same measure one loop-free
    bar earlier is not available in a mix, so this reports the raw step (dB);
    compare with the loop's natural bar-line step from choose_loop."""
    import scipy.signal as ss
    import soundfile as sf
    info = sf.info(str(mix)); out = []
    for p in seams_s:
        a = int((p - 2 * beat_s) * info.samplerate); n = int(4 * beat_s * info.samplerate)
        y, sr = sf.read(str(mix), start=max(0, a), frames=n, always_2d=True); y = y.mean(1)
        r = []
        for lo, hi in ((None, 150), (150, 2500), (2500, None)):
            so = ss.butter(4, hi, "low", fs=sr, output="sos") if lo is None else ss.butter(4, lo, "high", fs=sr, output="sos") if hi is None else ss.butter(4, [lo, hi], "band", fs=sr, output="sos")
            z = ss.sosfilt(so, y); h = len(z) // 2
            r.append(round(float(10 * np.log10((np.mean(z[h:] ** 2) + 1e-12) / (np.mean(z[:h] ** 2) + 1e-12))), 2))
        out.append(r)
    return out


def report(spec: dict) -> list[dict]:
    """Per track: played range, peak section, solo bars of the peak before the next
    overlap starts, looped bars (from a_loop). Used by verify_mix.py."""
    from dj_mix.mix.critic_candidates import play_ranges
    entry, exit_ = play_ranges(spec)
    T = spec["transitions"]; out = []
    for i, t in enumerate(spec["tracks"]):
        d = load(spec["project"], t["file"])
        if d is None:
            out.append({"track": i + 1, "file": t["file"], "beatless": True}); continue
        lp = T[i].get("a_loop") if i < len(T) else None
        loop_bars = int(round(float(lp.get("bars", 4)) * int(lp.get("times", 1)))) if lp else 0
        X = int(T[i].get("xfade_bars", 0) or 0) + int(T[i].get("b_pretease_bars", 0) or 0) if i < len(T) else 0
        # overlap starts X bars before the (looped) end: source bar = exit + loop - X
        ov_start = exit_[i] + loop_bars - X if i < len(T) else exit_[i]
        prev_X = 0
        if i > 0:
            prev_X = int(T[i - 1].get("xfade_bars", 0) or 0)
        solo_from = max(d["peak_start"], entry[i] + prev_X)
        solo = max(0, min(ov_start, d["peak_end"] + loop_bars if loop_bars else d["peak_end"]) - solo_from)
        out.append({"track": i + 1, "file": t["file"], "entry": entry[i], "exit": exit_[i], "bars": d["bars"],
                    "loop_bars": loop_bars, "peak": [d["peak_start"], d["peak_end"]], "fullest16": d["fullest16"],
                    "overlap_start_src": ov_start, "peak_solo_bars": int(solo),
                    "played_share_of_peak": round(max(0, min(exit_[i], d["peak_end"]) - max(entry[i], d["peak_start"]))
                                                  / max(1, d["peak_end"] - d["peak_start"]), 2),
                    "ok": bool(solo >= (32 if d["slow_build"] else 16) or i == len(spec["tracks"]) - 1)})
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--project"); ap.add_argument("--spec"); ap.add_argument("--files", nargs="*")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    if args.spec:
        spec = json.loads(Path(args.spec).read_text())
        for r in report(spec): print(r)
        return
    proj = ROOT / "projects" / args.project
    files = args.files or sorted(p.name for p in (proj / "tracks" / "used").glob("*.flac"))
    for f in files:
        d = load(args.project, f, args.force)
        if d is None: print(f[:40], "beatless"); continue
        print(f"{f[:40]:40s} bars {d['bars']:3d} intro<{d['intro_end']:3d} beatless {d['beatless_intro_bars']:3d} "
              f"peak {d['peak_start']}-{d['peak_end']} fullest16 {d['fullest16']} outro>{d['outro_start']} slow {d['slow_build']}")


if __name__ == "__main__":
    main()
