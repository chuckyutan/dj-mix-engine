#!/usr/bin/env python3
"""Measure the TEXTURE of candidate tracks: wet/dry, bright/dark, soft/sharp, sustain.

Tag similarity says what a record is ABOUT; this says what it SOUNDS like in the
dimensions that decide whether it sits in a given mix (a mix's world may be, say,
wet, dark and soft).

    dj-mix screen-texture \
        out.json a.flac b.flac ...             # tempo/key (essentia) + texture
    ... --no-tempo-key out.json *.flac         # texture only (no essentia, faster)
    ... --profile 'projects/<P>/recipes/configs/_arc_spec.json' out.json cand.flac ...
                                               # also score each file against the mix

METRICS (mono 22.05 kHz, the excerpt --offset 60 s / --duration 180 s, STFT 2048/512)
-----------------------------------------------------------------------------
  cen     spectral centroid mean, Hz (brightness). A very dark techno track: ~585 on this excerpt.
  hi      energy share above 4 kHz, dB (10 log10 of the share; -20 = 1%). Air/hiss.
  sharp   onset-strength p95 / median - attack sharpness. Soft, smeared attacks
          ~2-3; dry stabs and hard kicks higher.
  wet     HPSS harmonic share of the energy (0-1): sustained, reverberant, tonal
          material vs percussive. Wet/dub techno ~0.7+, dry percussive < 0.5.
  decay   median level drop, dB, 150 ms after each detected onset (RMS frames).
          Small drop = long tails / reverb wash (sustain); large = dry, gated.
  bpm, key  essentia RhythmExtractor2013 (multifeature) / KeyExtractor on the whole
          file, unless --no-tempo-key. Hints only - the beat grid comes from
          grid_refit.py and harmony from harmonic_clash.py.
  dur     file length, minutes.

MIX PROFILE AND FIT (--profile SPEC, also used by similarity_clusters --texture)
-----------------------------------------------------------------------------
profile(spec) measures every track of the mix (from the project's tracks dir) and
keeps per-metric mean and spread over FIT_KEYS (log2 centroid, hi, sharp, wet,
decay). fit(features, profile) = exp(-d^2 / 2), d = RMS over those metrics of
(value - mix mean) / max(mix std, floor); floors stop a very uniform mix from
rejecting everything (FLOORS). 1.0 = at the mix's centre, ~0.6 = one spread away
on average, < 0.2 = clearly a different texture.

Results are cached in data/texture_cache.json, keyed by absolute path + size +
mtime (or by library track_key when called from similarity_clusters), so a
re-run costs nothing.

OPTIONS
-------
  out.json files...   write a list of per-file dicts (path, name + metrics [+ fit])
  --no-tempo-key      skip essentia
  --profile SPEC      score each file against the mix of this arc-spec
  --offset S / --duration S   excerpt analysed (default 60 / 180)
  --workers N         parallel files (default 2)
  --no-cache          ignore and do not update data/texture_cache.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from dj_mix.paths import ROOT

CACHE = ROOT / "data" / "texture_cache.json"
FIT_KEYS = ("lcen", "hi", "sharp", "wet", "decay")
FLOORS = {"lcen": 0.25, "hi": 2.0, "sharp": 0.4, "wet": 0.05, "decay": 1.0}


def texture(path: str, offset: float = 60.0, duration: float = 180.0, tempo_key: bool = False) -> dict:
    import librosa
    info_dur = librosa.get_duration(path=path)
    off = offset if info_dur > offset + 30 else 0.0
    y, sr = librosa.load(path, sr=22050, mono=True, offset=off, duration=duration)
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=512))
    fr = librosa.fft_frequencies(sr=sr, n_fft=2048)
    on = librosa.onset.onset_strength(S=librosa.amplitude_to_db(S), sr=sr)
    H, P = librosa.decompose.hpss(S)
    rms = librosa.feature.rms(S=S, frame_length=2048, hop_length=512)[0]
    rdb = 20 * np.log10(rms + 1e-9)
    onsets = librosa.onset.onset_detect(onset_envelope=on, sr=sr, hop_length=512)
    lag = int(round(0.15 * sr / 512))
    drops = [rdb[o] - rdb[o + lag] for o in onsets if o + lag < len(rdb) and rdb[o] > rdb.max() - 40]
    cen = float(np.mean(librosa.feature.spectral_centroid(S=S, sr=sr)))
    r = dict(path=str(path), name=os.path.basename(path), dur=round(info_dur / 60, 1),
             cen=int(cen), lcen=round(math.log2(max(cen, 1.0)), 3),
             hi=round(float(10 * np.log10((S[fr > 4000] ** 2).sum() / ((S ** 2).sum() + 1e-12) + 1e-12)), 1),
             sharp=round(float(np.percentile(on, 95) / (np.median(on) + 1e-9)), 2),
             wet=round(float((H ** 2).sum() / ((H ** 2).sum() + (P ** 2).sum() + 1e-12)), 3),
             decay=round(float(np.median(drops)), 1) if drops else None)
    if tempo_key:
        import essentia.standard as es
        a = es.MonoLoader(filename=str(path), sampleRate=44100)()
        bpm, *_ = es.RhythmExtractor2013(method="multifeature")(a)
        k, sc, _ = es.KeyExtractor()(a)
        r.update(bpm=round(float(bpm), 1), key=k + ("m" if sc == "minor" else ""))
    return r


def _key(path: str) -> str:
    st = os.stat(path)
    return f"{os.path.abspath(path)}|{st.st_size}|{int(st.st_mtime)}"


def load_cache() -> dict:
    try:
        return json.loads(CACHE.read_text())
    except (OSError, ValueError):
        return {}


def save_cache(c: dict) -> None:
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    CACHE.write_text(json.dumps(c, ensure_ascii=False))


def _job(a):
    return texture(*a)


def measure_many(paths: list[str], offset=60.0, duration=180.0, tempo_key=False, workers=2,
                 use_cache=True, keys: list[str] | None = None) -> list[dict]:
    """Texture of every path, through the cache (keys default to path|size|mtime)."""
    cache = load_cache() if use_cache else {}
    keys = keys or [_key(p) for p in paths]
    todo = [(p, k) for p, k in zip(paths, keys)
            if not (k in cache and (not tempo_key or "bpm" in cache[k]))]
    if todo:
        with Pool(max(1, workers)) as po:
            got = po.map(_job, [(p, offset, duration, tempo_key) for p, _ in todo])
        for (_p, k), r in zip(todo, got):
            cache[k] = r
        if use_cache:
            save_cache(cache)
    return [cache[k] for k in keys]


def profile(spec_path: Path, workers: int = 2) -> dict:
    spec = json.loads(Path(spec_path).read_text())
    tdir = ROOT / "projects" / spec["project"] / spec.get("tracks_dir", "tracks/used")
    feats = measure_many([str(tdir / t["file"]) for t in spec["tracks"]], workers=workers)
    prof = {}
    for k in FIT_KEYS:
        v = np.array([f[k] for f in feats if f.get(k) is not None], dtype=float)
        prof[k] = {"mean": float(v.mean()), "std": float(v.std())}
    prof["_n"] = len(feats)
    return prof


def fit(f: dict, prof: dict) -> float:
    z = [((f[k] - prof[k]["mean"]) / max(prof[k]["std"], FLOORS[k])) ** 2
         for k in FIT_KEYS if f.get(k) is not None]
    return round(math.exp(-(sum(z) / len(z)) / 2), 3) if z else 0.0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out", type=Path)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--no-tempo-key", action="store_true")
    ap.add_argument("--profile", type=Path)
    ap.add_argument("--offset", type=float, default=60.0)
    ap.add_argument("--duration", type=float, default=180.0)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--no-cache", action="store_true")
    args = ap.parse_args()
    from dj_mix import gate
    gate.enter()
    r = measure_many(args.files, args.offset, args.duration, not args.no_tempo_key, args.workers,
                     not args.no_cache)
    prof = profile(args.profile, args.workers) if args.profile else None
    for x in r:
        if prof:
            x["fit"] = fit(x, prof)
        print(f"{x.get('bpm', '-'):>6} {x['dur']:4.1f} {x.get('key', '-'):4} cen{x['cen']:5d} hi{x['hi']:6.1f} "
              f"sharp{x['sharp']:5.2f} wet{x['wet']:.2f} decay{x['decay']}"
              + (f" fit{x['fit']:.2f}" if prof else "") + f"  {x['name']}")
    if prof:
        print("mix profile:", {k: (round(v["mean"], 2), round(v["std"], 2)) for k, v in prof.items() if k != "_n"})
    args.out.write_text(json.dumps(r, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    sys.exit(main())
