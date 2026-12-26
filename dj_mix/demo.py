"""`dj-mix demo`: synthesise three short techno tracks and mix them, start to finish.

Nothing is downloaded and no recorded music is involved: the tracks are generated
from fixed seeds. The demo then runs the same steps a real mix goes through
(analyze, refit beat grids, render, master) and leaves two results to compare:

  demo_beatmatch.flac   joins on a shared beat grid, like a DJ set
  demo_liveset.flac     one long piece rebuilt from parts of all three tracks

The project it writes, ``projects/demo``, is a worked example: read its
``recipes/configs/*.json`` next to the docs, change a value, render again.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt

from .paths import ROOT

SR = 44100
BARS = 72
PROJECT = ROOT / "projects" / "demo"
MARKER = "synthetic demo"

# name: bpm, seed, chord roots (Hz) per 4 bars, 16th-note bass pattern, brightness
TRACKS = {
    "first_light": dict(bpm=122.0, seed=11, roots=(55.0, 55.0, 65.41, 49.0),
                        bass="..x...x...x..xx.", bright=0.35),
    "glass_hall": dict(bpm=124.0, seed=12, roots=(55.0, 43.65, 49.0, 55.0),
                       bass="..x..x.x..x..x..", bright=0.6),
    "night_ferry": dict(bpm=126.0, seed=13, roots=(55.0, 55.0, 43.65, 49.0),
                        bass=".xx..xx..xx..xx.", bright=0.5),
}


def _place(out: np.ndarray, hit: np.ndarray, at_s: float, gain: float = 1.0) -> None:
    i = int(round(at_s * SR))
    n = min(len(hit), len(out) - i)
    if n > 0:
        out[i:i + n] += hit[:n] * gain


def _filter(y: np.ndarray, kind: str, hz: float) -> np.ndarray:
    return sosfilt(butter(2, hz, kind, fs=SR, output="sos"), y, axis=0)


def synthesise(bpm: float, seed: int, roots, bass: str, bright: float) -> np.ndarray:
    """One 72-bar track: 8 bars of drums, groove, an 8-bar breakdown, groove, drums out."""
    rng = np.random.default_rng(seed)
    beat = 60 / bpm
    bar = 4 * beat
    n = int(round(BARS * bar * SR))
    drums, low, chords = (np.zeros((n, 2)) for _ in range(3))
    t = np.arange(int(.35 * SR)) / SR
    kick = np.sin(2 * np.pi * np.cumsum(48 + 110 * np.exp(-t * 32)) / SR) * np.exp(-t * 11)
    noise = _filter(rng.standard_normal(int(.25 * SR)), "highpass", 7000)
    k = np.arange(len(noise)) / SR
    closed, opened = noise * np.exp(-k * 90), noise * np.exp(-k * 16)
    clap = _filter(rng.standard_normal(len(noise)), "bandpass", [900, 3500]) * np.exp(-k * 28)

    def stereo(x, pan=0.0):
        return np.stack([x * (1 - max(0, pan)), x * (1 + min(0, pan))], 1)

    for b in range(BARS):
        start, root = b * bar, roots[b // 4 % len(roots)]
        breakdown, groove = 40 <= b < 48, 8 <= b < 64
        for q in range(4):
            if not breakdown and not (b % 8 == 7 and q == 3):        # drop one kick before each phrase
                _place(drums, stereo(kick), start + q * beat, .85)
            _place(drums, stereo(opened, .15), start + (q + .5) * beat, .16 if groove else .08)
            if q % 2 and groove:
                _place(drums, stereo(clap, -.1), start + q * beat, .20)
        for s in range(16):
            at = start + s * beat / 4
            if not breakdown:
                _place(drums, stereo(closed, .3 if s % 2 else -.3), at, .05 + .05 * bright * rng.random())
            if bass[s] == "x" and groove and not breakdown:
                x = np.arange(int(beat * .24 * SR)) / SR
                env = np.minimum(1, x * 300) * np.exp(-x * 9) * np.minimum(1, (x[-1] - x) * 300)
                tone = np.sin(2 * np.pi * root * x) + .35 * np.sin(4 * np.pi * root * x)
                _place(low, stereo(tone * env), at, .42)
        if groove and b % 4 == 0:                                    # a minor-seventh pad, 4 bars long
            x = np.arange(int(4 * bar * SR)) / SR
            shape = np.minimum(1, x / .8) * np.minimum(1, (x[-1] - x) / .4 + .02)
            for j, ratio in enumerate((4, 4 * 1.1892, 4 * 1.4983, 4 * 1.7818)):
                wob = 1 + .0015 * np.sin(2 * np.pi * (.11 + .05 * j) * x + j)
                tone = sum(np.sin(2 * np.pi * root * ratio * h * wob * x) * bright ** h / h for h in (1, 2, 3))
                _place(chords, stereo(tone * shape, (-.4, .4, -.2, .2)[j]), start, .055)
        if groove and b % 2 == 1:                                    # an off-beat stab with an echo
            x = np.arange(int(.3 * SR)) / SR
            stab = sum(np.sin(2 * np.pi * root * r * x) for r in (8, 8 * 1.1892, 8 * 1.4983)) * np.exp(-x * 14)
            for e in range(5):
                _place(chords, stereo(stab, .5 if e % 2 else -.5), start + (1.75 + .75 * e) * beat,
                       .06 * .6 ** e)
    # The chords breathe around the kick, as a sidechain would do.
    phase = np.arange(n) / SR % beat / beat
    y = drums + low + chords * (.45 + .55 * np.minimum(1, phase * 2.2))[:, None]
    return (y / np.abs(y).max() * .8).astype(np.float32)


def arc_spec() -> dict:
    join = {
        "mode": "beatmatch", "xfade_bars": 16, "a_trim_bar": 64, "b_entry_bar": 0,
        "band_swap": {
            "low_hz": 150, "high_hz": 2500,
            "low": {"at_frac": .5, "span_bars": 2},
            "mid": {"at_frac": .55, "span_bars": 12},
            "high": {"at_frac": .35, "span_bars": 12},
        },
    }
    return {
        "project": "demo", "mix_name": "demo_beatmatch", "version": "v01", "id_prefix": "demo",
        "tracks_dir": "tracks/used",
        "arc_note": "Three tracks, tempo rising 122 to 126. Each join trades the bass halfway through.",
        "tracks": [{"file": f"{k}.flac", "slug": k} for k in TRACKS],
        "transitions": [
            {**join, "note": "B's drum intro runs under A's last groove; the bass changes hands at bar 8."},
            {**join, "a_echo": {"beats": .75, "feedback": .45, "wet_db": -9, "low_cut": 250},
             "note": "Same shape, with an echo on A's way out."},
        ],
        "beatmatch": {"beats_per_bar": 4, "xfade_bars": 16,
                      "tempo_anchors": [{"track": 1, "bpm": 122}, {"track": 3, "bpm": 126}]},
    }


def liveset_spec() -> dict:
    """Bar positions are mix bars. `segments` = [[source bar, mix bar, length], ...]."""
    a, b, c = TRACKS
    return {
        "version": "v01", "tempo": [[0, 122], [32, 122], [96, 126]], "total_bars": 128, "target_lufs": -15,
        "tracks": {k: {"file": f"tracks/used/{k}.flac", "head_beats": 0} for k in TRACKS},
        "low": [
            {"src": a, "segments": [[8, 0, 32], [16, 32, 24]]},
            {"src": b, "segments": [[8, 32, 32], [16, 64, 24]]},
            {"src": c, "segments": [[8, 64, 32], [8, 96, 32]]},
        ],
        "swaps": [{"at": 32, "span": 24, "each": 8}, {"at": 64, "span": 24, "each": 8}],
        "low_out": [{"at": 56, "len": 8}, {"at": 104, "len": 8}],
        "layers": [
            {"name": "a_top", "src": a, "part": "high", "bar": 8, "at": 0, "len": 32,
             "env": [[0, -20], [8, 0], [32, 0]]},
            {"name": "a_top_2", "src": a, "part": "high", "bar": 16, "at": 32, "len": 24,
             "env": [[0, 0], [8, 0], [24, -30]]},
            {"name": "b_top", "src": b, "part": "high", "bar": 8, "at": 24, "len": 32,
             "env": [[0, -34], [20, 0], [32, 0]]},
            {"name": "b_break", "src": b, "part": "high", "bar": 40, "at": 56, "len": 8, "intent": "salient"},
            {"name": "b_top_2", "src": b, "part": "high", "bar": 48, "at": 64, "len": 16,
             "env": [[0, 0], [4, 0], [16, -30]]},
            {"name": "c_top", "src": c, "part": "high", "bar": 8, "at": 64, "len": 32,
             "env": [[0, -30], [16, 0], [32, 0]]},
            {"name": "c_top_2", "src": c, "part": "high", "bar": 8, "at": 96, "len": 32},
            {"name": "a_returns", "src": a, "part": "high", "bar": 40, "at": 104, "len": 8, "gain": -4,
             "verb": {"decay": 3, "wet": -10}, "intent": "salient"},
        ],
        "fade_out": [[112, 0], [122, -12], [127, -45]],
    }


def run(*command: str) -> None:
    print(f"\n$ dj-mix {' '.join(command)}", flush=True)
    if subprocess.run([sys.executable, "-m", "dj_mix", *command], cwd=ROOT).returncode:
        raise SystemExit("the demo stopped here; `dj-mix doctor` shows what is missing")


def main() -> int:
    ap = argparse.ArgumentParser(prog="dj-mix demo", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--style", choices=("both", "beatmatch", "liveset"), default="both")
    ap.add_argument("--force", action="store_true", help="delete projects/demo and start over")
    a = ap.parse_args()

    for tool in ("ffmpeg", "rubberband"):
        if shutil.which(tool) is None:
            raise SystemExit(f"{tool} is not installed: see Requirements in the README")
    info = PROJECT / "project.json"
    if PROJECT.exists() and (not info.exists() or MARKER not in info.read_text(encoding="utf-8")):
        raise SystemExit(f"{PROJECT} exists and was not made by this command; move it away first")
    if a.force and PROJECT.exists():
        shutil.rmtree(PROJECT)
    t0 = time.time()
    tracks, configs, out = PROJECT / "tracks/used", PROJECT / "recipes/configs", PROJECT / "renders/final"
    for d in (tracks, configs, out, PROJECT / "analysis"):
        d.mkdir(parents=True, exist_ok=True)
    info.write_text(json.dumps({"name": "demo", "status": "active", "note": MARKER}, indent=2) + "\n")
    for name, cfg in TRACKS.items():
        if not (tracks / f"{name}.flac").exists():
            print(f"synthesising {name} ({cfg['bpm']:g} BPM)", flush=True)
            sf.write(tracks / f"{name}.flac", synthesise(**cfg), SR, subtype="PCM_24")
    for name, spec in (("_arc_spec", arc_spec()), ("liveset", liveset_spec())):
        if not (configs / f"{name}.json").exists():                 # keep the reader's edits
            (configs / f"{name}.json").write_text(json.dumps(spec, indent=1) + "\n")

    run("analyze", "--project", "demo", "--missing")
    run("grid-refit", "--project", "demo")
    done = []
    if a.style != "liveset":
        raw, final = out / "demo_beatmatch_raw.flac", out / "demo_beatmatch.flac"
        run("beatmatch", "--spec", str(configs / "_arc_spec.json"), "--output", str(raw),
            "--dump-offsets", str(PROJECT / "renders/offsets_v01.json"))
        run("master", "--input", str(raw), "--output", str(final), "--target-lufs", "-15")
        raw.unlink()
        done.append(final)
    if a.style != "beatmatch":
        run("liveset", "render", "--spec", str(configs / "liveset.json"), "--out", str(out / "demo_liveset.flac"))
        done.append(out / "demo_liveset.flac")
    print(f"\n✓ done in {time.time() - t0:.0f} s. Listen to:")
    for p in done:
        print(f"  {p}  ({sf.info(p).duration:.0f} s)")
    print(f"The specs behind them: {configs}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
