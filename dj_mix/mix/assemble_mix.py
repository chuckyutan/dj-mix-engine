#!/usr/bin/env python3
"""Single-pass full-mix assembler: source tracks + recipes → one continuous FLAC.

Canonical source+recipe model (AGENTS.md): every track is loaded directly from
its source file; timing comes from the curve_transition recipes referenced by the
project manifest. The one deliberate deviation from `dj-mix assemble` is
per-segment LUFS normalisation — a pure scalar gain per track so tracks of
different mastering sit at a comparable level. `dj-mix assemble`'s energy-arc
rider reads bar RMS from the analysis JSON, which the current analyzer does not
write there, so the rider no-ops and a flat-gain assembly drifts in loudness.
Scalar-per-track LUFS is an
allowed operation (audio*scalar) and fixes that. No limiter / compressor anywhere.

Run from the repo root with the project venv:

    dj-mix ambient \
        --project '<Project>' \
        --output 'projects/<Project>/renders/candidates/active/mix_v01_raw.flac'

Then master with the project CLI (sanctioned loudness/peak stage):

    dj-mix master --input <raw> --output <master> \
        --target-lufs -16 --peak-ceiling -1.0      # -16 for sleep; -14 default streaming
"""
from __future__ import annotations

import argparse
import datetime
import gc
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

from dj_mix.paths import ROOT, log_choice
from dj_mix.rendering.dsp import (
    db_to_lin,
    piecewise_cutoff,
    time_varying_filter,
)
from dj_mix.rendering.gain import normalize_gain_db

SR = 44100


def equal_power(n: int):
    t = np.linspace(0.0, np.pi / 2, n, dtype=np.float32)
    return np.cos(t) ** 2, np.sin(t) ** 2


def feather(n: int, floor_db: float):
    """B rises linearly in dB from floor_db to 0; A is its power complement."""
    fin = (10.0 ** (np.linspace(floor_db, 0.0, n) / 20.0)).astype(np.float32)
    fin[0] = 0.0
    fout = np.sqrt(np.clip(1.0 - fin ** 2, 0.0, 1.0)).astype(np.float32)
    return fout, fin


def fade_pair(r: dict, n: int):
    if r.get("b_feather_floor_db") is not None:
        return feather(n, float(r["b_feather_floor_db"]))
    return equal_power(n)


def load_norm(path: Path, target_lufs: float, clamp_db: float, peak_ceiling: float):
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True, help="Project folder under projects/")
    ap.add_argument("--manifest", help="Manifest path (default: projects/<project>/manifest.json)")
    ap.add_argument("--output", required=True)
    ap.add_argument("--target-lufs-seg", type=float, default=-16.0,
                    help="Per-segment LUFS target (scalar gain) before headroom")
    ap.add_argument("--lufs-clamp-db", type=float, default=12.0)
    ap.add_argument("--peak-ceiling", type=float, default=-1.0,
                    help="Per-segment dBFS ceiling — never boost a track above this")
    ap.add_argument("--headroom-db", type=float, default=-2.5)
    ap.add_argument("--gain-offset", action="append", default=[],
                    metavar="SUBSTR=DB",
                    help="Post-normalisation scalar gain offset applied to any "
                         "track whose filename contains SUBSTR (e.g. "
                         "'Some Title=-3'). Repeatable. Pure gain, no EQ.")
    args = ap.parse_args()
    from dj_mix import gate
    gate.enter(heavy=True)

    offsets = []
    for spec in args.gain_offset:
        sub, _, db = spec.rpartition("=")
        offsets.append((sub, float(db)))

    proj = ROOT / "projects" / args.project
    manifest_path = Path(args.manifest) if args.manifest else proj / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    recipes = [json.loads((proj / t["recipe"]).read_text(encoding="utf-8"))
               for t in manifest["transitions"]]

    paths = [Path(r["tracks"]["a"]["path"]) for r in recipes]
    paths.append(Path(recipes[-1]["tracks"]["b"]["path"]))
    n = len(paths)

    print("Loading + normalising tracks ...")
    tracks = []
    for p in paths:
        y, g = load_norm(p, args.target_lufs_seg, args.lufs_clamp_db, args.peak_ceiling)
        off_db = sum(db for sub, db in offsets if sub and sub in p.name)
        if off_db:
            y = (y * db_to_lin(off_db)).astype(np.float32)
        tag = f"  off {off_db:+.1f} dB" if off_db else ""
        print(f"  {p.name[:48]:48s}  {len(y)/SR:6.1f}s  norm {g:+5.1f} dB{tag}")
        # skip a recipe-declared head (silent intro); timing is relative to it
        start = (recipes[len(tracks)]["recipe"].get("a_start_src_s", 0.0)
                 if len(tracks) < n - 1
                 else recipes[-1]["recipe"].get("b_start_src_s", 0.0))
        if start:
            y = y[int(float(start) * SR):]
        tracks.append(y)

    cursors, cur = [], 0
    for i in range(n):
        cursors.append(cur)
        if i < n - 1:
            a_trans = float(recipes[i]["recipe"]["a_transition_start_s"])
            cur += min(int(a_trans * SR), len(tracks[i]))
    total = max(cursors[i] + len(tracks[i]) for i in range(n))
    out = np.zeros((total, 2), dtype=np.float32)

    print("Mixing timeline ...")
    for i in range(n):
        y = tracks[i].copy()
        if i > 0:  # incoming fade (B side of recipe i-1)
            r = recipes[i - 1]["recipe"]
            xin = min(int(float(r["xfade_s"]) * SR), len(y))
            if xin > 0:
                seg = y[:xin]
                if r.get("b_hpf_curve_hz"):
                    seg = time_varying_filter(seg, SR, "highpass",
                                              piecewise_cutoff(r["b_hpf_curve_hz"]))
                _, fin = fade_pair(r, xin)
                y[:xin] = (seg * fin[:, None]).astype(np.float32)
        if i < n - 1:  # outgoing fade (A side of recipe i)
            r = recipes[i]["recipe"]
            xstart = min(int(float(r["a_transition_start_s"]) * SR), len(y) - 1)
            xout = min(int(float(r["xfade_s"]) * SR), len(y) - xstart)
            if xout > 0:
                seg = y[xstart:xstart + xout]
                if r.get("a_lpf_curve_hz"):
                    seg = time_varying_filter(seg, SR, "lowpass",
                                              piecewise_cutoff(r["a_lpf_curve_hz"]))
                fout, _ = fade_pair(r, xout)
                y[xstart:xstart + xout] = (seg * fout[:, None]).astype(np.float32)
                y = y[:xstart + xout]   # drop tail (also trims long-drone tails)
        off = cursors[i]
        out[off:off + len(y)] += y
        del y, tracks[i]
        tracks.insert(i, None)
        gc.collect()

    out = (out * db_to_lin(args.headroom_db)).astype(np.float32)
    peak = float(np.abs(out).max())
    peak_db = 20.0 * np.log10(peak + 1e-12)

    outp = Path(args.output)
    outp.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(outp), out, SR, subtype="PCM_24")
    dur = total / SR
    print(f"\n✓ {outp}\n  Duration {dur:.1f}s ({dur/60:.1f} min)  peak {peak_db:+.2f} dBFS")
    del out
    gc.collect()

    log = {
        "event": "output", "task_id": f"{manifest.get('mix_name','mix')}_assembly",
        "output_path": str(outp),
        "params": {
            "mix_name": manifest.get("mix_name"), "n_tracks": n,
            "duration_s": round(dur, 3), "peak_dbfs": round(peak_db, 2),
            "per_segment_lufs": args.target_lufs_seg, "headroom_db": args.headroom_db,
            "note": "source+recipe single pass; per-segment LUFS scalar norm; no limiter",
        },
        "ts": datetime.datetime.now().astimezone().isoformat(),
    }
    log_choice(log)
    print("  logged → data/mix_choices.jsonl")


if __name__ == "__main__":
    main()
