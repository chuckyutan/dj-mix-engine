#!/usr/bin/env python3
"""Generate the synthetic audio the regression fixtures render.

    python scripts/regression/make_fixture_audio.py

Why this exists
---------------
The fixtures used to render real project tracks. That coupled
the test suite's lifetime to a mix's lifetime, and
when the finished projects were cleaned up (as they should be: nobody keeps
gigabytes of a shipped mix around forever) all the fixtures stopped working at
once. A regression suite may only depend on things it owns.

So it owns these. They are generated from fixed seeds, which means the repository
stores a few kilobytes of generator instead of hundreds of megabytes of audio, and
any machine can recreate byte-identical inputs on demand. `projects/_regression/`
is gitignored for both `tracks/` and `analysis/`, so nothing large is ever
committed.

The tracks are deliberately plain — a kick, some hats, a pad. They are not trying
to be music. A regression check asks "did the output change", not "is this any
good", and for that the only thing that matters is that the input is fixed and
that it drives the code down the paths worth protecting: a reliable 4/4 grid for
the rubberband warp, beatless material for the blend path, and enough variation in
brightness and low-end weight that the band_swap derivation has different numbers
to work from on each pair.

What real material would catch that this does not: anything that depends on the
particular spectral mess of actual records. That is a genuine loss, and it is
bought back by the suite still existing in six months.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 44100
ROOT = Path(__file__).resolve().parents[2]
PROJECT = ROOT / "projects" / "_regression"
TRACKS = PROJECT / "tracks" / "used"
ANALYSIS = PROJECT / "analysis"


def _kick(n: int, f_start: float, f_end: float, decay: float) -> np.ndarray:
    t = np.arange(n) / SR
    f = f_end + (f_start - f_end) * np.exp(-t * 12.0)
    return np.sin(2 * np.pi * np.cumsum(f) / SR) * np.exp(-t * decay)


def _pad(n: int, roots: list[float], seed: int) -> np.ndarray:
    r = np.random.default_rng(seed)
    t = np.arange(n) / SR
    out = np.zeros(n)
    for i, f in enumerate(roots):
        # slow independent drift per partial so the pad is not a static tone
        lfo = 1.0 + 0.004 * np.sin(2 * np.pi * (0.03 + 0.017 * i) * t + r.random() * 6.28)
        out += np.sin(2 * np.pi * f * t * lfo) / (i + 1.5)
    return out


def four_four(*, bpm: float, bars: int, seed: int, kick_hz: float = 55.0,
              hat_gain: float = 0.25, pad_roots: list[float] | None = None,
              kick_gain: float = 0.9) -> np.ndarray:
    """A plain 4/4 loop: kick on every beat, hats offbeat, a pad underneath."""
    r = np.random.default_rng(seed)
    spb = 60.0 / bpm
    n = int(bars * 4 * spb * SR)
    out = np.zeros(n)

    k = _kick(int(0.32 * SR), kick_hz * 3.0, kick_hz, 16.0)
    for beat in range(bars * 4):
        i = int(beat * spb * SR)
        seg = out[i:i + len(k)]
        seg += k[:len(seg)] * kick_gain

    hats = r.standard_normal(n) * 0.02
    env = np.zeros(n)
    for eighth in range(bars * 8):
        i = int(eighth * spb * SR / 2)
        if eighth % 2:                                  # offbeat only
            env[i:i + int(0.05 * SR)] = np.exp(-np.arange(int(0.05 * SR)) / (SR * 0.012))
    out += hats * env * (hat_gain / 0.02)

    if pad_roots:
        out += 0.18 * _pad(n, pad_roots, seed + 100)
    out /= max(np.abs(out).max(), 1e-9) * 1.25
    return np.repeat(out[:, None], 2, axis=1).astype(np.float32)


def beatless(*, seconds: float, seed: int, roots: list[float],
             air: float = 0.05) -> np.ndarray:
    """Drone/pad with no periodic transient — exercises the blend path."""
    r = np.random.default_rng(seed)
    n = int(seconds * SR)
    out = _pad(n, roots, seed)
    noise = r.standard_normal(n)
    k = np.hanning(2048) / np.hanning(2048).sum()
    out += air * np.convolve(noise, k, mode="same")      # soft filtered air
    fade = int(2.0 * SR)
    out[:fade] *= np.linspace(0, 1, fade)
    out[-fade:] *= np.linspace(1, 0, fade)
    out /= max(np.abs(out).max(), 1e-9) * 1.25
    return np.repeat(out[:, None], 2, axis=1).astype(np.float32)


# Each entry is chosen for the code path it drives, not for how it sounds.
SPECS: dict[str, dict] = {
    # 4/4, dark and bass-heavy — the reference kick track for beatmatch joins
    "bm_126_dark":   dict(kind="4x4", bpm=126.0, bars=24, seed=1,
                          kick_hz=48.0, hat_gain=0.12, pad_roots=[110.0, 165.0]),
    # 4/4, brighter and higher-pitched kick — gives band_swap a different
    # centroid and a different rep_hz from the pair above
    "bm_130_bright": dict(kind="4x4", bpm=130.0, bars=24, seed=2,
                          kick_hz=72.0, hat_gain=0.45, pad_roots=[220.0, 330.0, 440.0]),
    # half-time, to cover a run whose master tempo curve moves a long way
    "bm_83_half":    dict(kind="4x4", bpm=83.0, bars=16, seed=3,
                          kick_hz=55.0, hat_gain=0.2, pad_roots=[98.0, 147.0]),
    # sparse, weak kick — the "one side's kick is clearly weak" case
    "bm_128_sparse": dict(kind="4x4", bpm=128.0, bars=20, seed=4,
                          kick_hz=60.0, hat_gain=0.08, kick_gain=0.35,
                          pad_roots=[130.0, 195.0]),
    "drone_low":     dict(kind="beatless", seconds=70.0, seed=5,
                          roots=[65.0, 98.0, 131.0]),
    "drone_high":    dict(kind="beatless", seconds=70.0, seed=6,
                          roots=[196.0, 294.0, 392.0], air=0.09),
}


def generate(force: bool = False) -> list[Path]:
    TRACKS.mkdir(parents=True, exist_ok=True)
    ANALYSIS.mkdir(parents=True, exist_ok=True)
    made = []
    for name, cfg in SPECS.items():
        path = TRACKS / f"{name}.flac"
        if path.exists() and not force:
            print(f"  {name:<16} exists")
            made.append(path)
            continue
        cfg = dict(cfg)
        kind = cfg.pop("kind")
        audio = four_four(**cfg) if kind == "4x4" else beatless(**cfg)
        sf.write(str(path), audio, SR, subtype="PCM_24")
        print(f"  {name:<16} {len(audio) / SR:5.1f}s  {path.stat().st_size / 1e6:4.1f} MB")
        made.append(path)
    return made


def analyse(paths: list[Path], force: bool = False) -> bool:
    """Run the real analyzer. Needs essentia — the same requirement as any track."""
    ok = True
    for p in paths:
        out = ANALYSIS / f"{p.stem}.json"
        if out.exists() and not force:
            print(f"  {p.stem:<16} analysis cached")
            continue
        r = subprocess.run(
            [sys.executable, "-m", "dj_mix", "analyze", "--project", "_regression", "--track", str(p)],
            cwd=ROOT, capture_output=True, text=True)
        if r.returncode != 0 or not out.exists():
            print(f"  {p.stem:<16} ANALYSIS FAILED")
            sys.stderr.write(r.stdout[-1500:] + r.stderr[-1500:])
            ok = False
            continue
        d = json.loads(out.read_text())
        bpm = f"{d['tempo_bpm']:.1f}" if d.get("tempo_bpm") else "beatless"
        print(f"  {p.stem:<16} bpm {bpm:<9} downbeats {len(d.get('downbeats_s') or []):>3}")
    return ok


def write_project_json() -> None:
    PROJECT.mkdir(parents=True, exist_ok=True)
    (PROJECT / "project.json").write_text(json.dumps({
        "name": "_regression",
        "status": "fixture",
        "paths": {"used_tracks": "tracks/used", "analysis": "analysis"},
        "note": ("Not a mix. Synthetic audio for the regression fixtures, produced by "
                 "scripts/regression/make_fixture_audio.py from fixed seeds. Safe to "
                 "delete at any time — re-run that script to recreate it byte for byte. "
                 "Never put real music here and never treat it as a project."),
    }, indent=2, ensure_ascii=False) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="regenerate even if present")
    ap.add_argument("--skip-analysis", action="store_true",
                    help="generate audio only (the fixtures cannot render without analysis)")
    args = ap.parse_args()

    write_project_json()
    print("generating fixture audio ...")
    paths = generate(args.force)
    if args.skip_analysis:
        return 0
    print("\nanalysing (essentia; a minute or two the first time) ...")
    if not analyse(paths, args.force):
        print("\nsome analyses failed — the fixtures will not render")
        return 1
    print(f"\nready: {PROJECT.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
