#!/usr/bin/env python3
"""Audit every beatmatch join's incoming-track entry point for real energy.

Catches a specific, easy-to-miss bug class: a join can be beat-aligned and
have a perfectly sensible xfade_bars/band_swap config, and still hand off to
a stretch of B's own audio that is quietly building (B's own intro/build
section) rather than already carrying its full kick/energy - so the mix
reads as a slow, accidental fade-in regardless of how the crossfade curve
itself is shaped. Section labels alone ("intro" vs "drop") are NOT a
reliable signal on their own - some tracks' intros are already loud/kicking
from bar 0 (fine), others are genuinely quiet builds (a real problem) even
though both get labeled "intro". This script measures actual loudness at
the chosen entry point against the track's own typical "drop" level, so the
check is grounded in the real audio, not the section label.

Run this on every beatmatch join BEFORE finalizing b_entry_bar/xfade_bars/
band_swap timing - not just when a dip is heard after rendering. A join
that passes this check can still be tuned for taste; one that fails it will
almost certainly produce an audible energy hole no matter how the fade
curve is shaped, because there is nothing there yet to bring up.

Usage:
    dj-mix entry-energy --spec <arc_spec.json> [--gap-db 6.0]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from dj_mix.paths import ROOT


def entry_energy_gap(proj_dir: Path, b_file: str, b_entry_bar: int) -> dict:
    ana = json.loads((proj_dir / "analysis" / (Path(b_file).stem + ".json")).read_text())
    downbeats = ana["downbeats_s"]
    entry_local_s = downbeats[b_entry_bar] if b_entry_bar < len(downbeats) else downbeats[-1]
    sec = next((s for s in ana["sections"] if s["start_s"] <= entry_local_s < s["end_s"]), None)

    npz = np.load(proj_dir / ana["loudness_lufs_npz"])
    arr = npz[list(npz.keys())[0]]
    hop_s = ana.get("duration_s", 1) / len(arr)

    def seg_mean_db(s0: float, s1: float) -> float:
        i0, i1 = int(s0 / hop_s), max(int(s1 / hop_s), int(s0 / hop_s) + 1)
        seg = arr[i0:i1]
        return float(np.mean(seg)) if len(seg) else float("nan")

    entry_db = seg_mean_db(entry_local_s, entry_local_s + 15)
    drops = [s for s in ana["sections"] if s["kind"] == "drop"]
    ref_db = float(np.mean([seg_mean_db(s["start_s"], s["end_s"]) for s in drops])) if drops else float("nan")
    return {
        "entry_local_s": entry_local_s,
        "entry_section": sec["kind"] if sec else "?",
        "entry_db": entry_db,
        "drop_ref_db": ref_db,
        "gap_db": ref_db - entry_db,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--gap-db", type=float, default=6.0,
                     help="Flag joins where entry is this many dB quieter than the track's own drop level (default 6.0)")
    args = ap.parse_args()
    from dj_mix import gate
    gate.enter()

    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    proj_dir = ROOT / "projects" / spec["project"]
    tracks = spec["tracks"]
    trans = spec["transitions"]

    any_flagged = False
    for i, t in enumerate(trans):
        if t.get("mode") != "beatmatch":
            continue
        b_file = tracks[i + 1]["file"]
        b_entry_bar = int(t.get("b_entry_bar", 0))
        r = entry_energy_gap(proj_dir, b_file, b_entry_bar)
        flag = r["gap_db"] > args.gap_db
        any_flagged = any_flagged or flag
        marker = "  <-- QUIET ENTRY" if flag else ""
        print(f"{i + 1:2d}. -> {b_file[:40]:40s} bar={b_entry_bar:3d} "
              f"section={r['entry_section']:7s} entry={r['entry_db']:6.1f}dB "
              f"drop_ref={r['drop_ref_db']:6.1f}dB gap={r['gap_db']:5.1f}dB{marker}")

    if any_flagged:
        print(f"\nSome joins hand off to B while it is still quietly building "
              f"(gap > {args.gap_db} dB vs its own drop level). Raise b_entry_bar "
              f"for those, or re-check the join design, before finalizing.")


if __name__ == "__main__":
    main()
