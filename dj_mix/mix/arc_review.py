#!/usr/bin/env python3
"""Read a whole mix and report what its arc is actually doing.

    dj-mix arc-review \
        --spec 'projects/<P>/recipes/configs/_arc_spec.json'

Why this is separate from critic_candidates.py
----------------------------------------------
That tool looks at one join. This one looks at the sequence, because a mix can be
made of joins that are each individually fine and still be monotonous — fourteen
well-formed handovers of the same shape in a row is a real defect that no
per-join view can see.

It needs no render and no audio: everything here comes from the arc-spec plus the
cached analysis, so it is instant and can be run while designing rather than after.

What it deliberately does NOT do
--------------------------------
It does not say what the arc SHOULD be. Rules of the form "at 30% of the way in,
do X" would just be another blanket template,
written without reference to the material. Deciding that a
stretch ought to lift or sink requires knowing what the mix is for, which nothing
here knows.

So it reports. Run against a real 15-track set it said: energy flat
within 3.6 dB, tempo climbing 118 to 131, one dip in two hours, and the same join
shape twice in a row in two places. Every one of those is a fact the designer can
act on, and none of them is a verdict.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from dj_mix.mix.assemble_beatmatch import ROOT
from dj_mix.mix.critic_candidates import (
    low_coexist_s,
    max_overlap_bars,
    phrase_alignment,
    trajectory,
    usable_bars,
)

BAR = "▁▂▃▄▅▆▇█"


def spark(values: list[float], lo: float, hi: float) -> str:
    if hi - lo < 1e-9:
        return BAR[0] * len(values)
    return "".join(BAR[min(len(BAR) - 1, int((v - lo) / (hi - lo) * len(BAR)))]
                   for v in values)


def track_energy(spec: dict, i: int) -> float | None:
    """Median energy over the part of the track the mix actually uses.

    Median rather than mean, and over the used window rather than the whole file,
    because a track's quiet intro is irrelevant when the mix skips it via
    b_entry_bar. Per-segment LUFS normalisation has already equalised integrated
    loudness, so what is left here is how dense or sparse the track FEELS.
    """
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
    y, hop = z["rms_db"], float(z["hop_s"])
    db = d.get("downbeats_s") or []
    if len(db) < 3:
        return float(np.median(y))
    tr = spec["transitions"]
    entry = int(tr[i - 1].get("b_entry_bar", 0)) if i > 0 else 0
    trim = int(tr[i].get("a_trim_bar", 0)) if i < len(tr) else len(db) - 1
    a = int(db[min(entry, len(db) - 1)] / hop)
    b = int(db[min(trim, len(db) - 1)] / hop)
    seg = y[a:b] if b > a + 10 else y
    return float(np.median(seg))


def runs(labels: list[str]) -> list[tuple[int, int, str]]:
    """Consecutive stretches of the same label, length 2 or more."""
    out, start = [], 0
    for i in range(1, len(labels) + 1):
        if i == len(labels) or labels[i] != labels[start]:
            if i - start >= 2:
                out.append((start, i - 1, labels[start]))
            start = i
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", required=True)
    args = ap.parse_args()

    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    T, TR = spec["tracks"], spec["transitions"]
    anchors = {a["track"]: a["bpm"]
               for a in spec.get("beatmatch", {}).get("tempo_anchors", [])}

    energy = [track_energy(spec, i) for i in range(len(T))]
    known = [e for e in energy if e is not None]
    if not known:
        print("no cached analysis for these tracks — run dj-mix analyze --missing")
        return 1
    lo, hi = min(known), max(known)

    print(f"\n{spec.get('mix_name', '(unnamed)')} — {len(T)} tracks, {len(TR)} joins\n")
    print(f"  {'#':>3} {'track':<30}{'energy':>8}{'bars':>6}{'bpm':>6}  contour")
    print("  " + "-" * 74)
    for i, t in enumerate(T):
        e = energy[i]
        ub = usable_bars(spec, i)
        n = 0 if e is None else int(round((e - lo) / (hi - lo + 1e-9) * 30))
        print(f"  {i:>3} {Path(t['file']).stem[:28]:<30}"
              f"{'' if e is None else f'{e:>7.1f}'}"
              f"{'' if ub is None else f'{ub:>6}'}"
              f"{'' if (i + 1) not in anchors else f'{anchors[i + 1]:>6.0f}'}"
              f"  {'#' * n}")

    # --- what is carrying the arc -------------------------------------------
    print(f"\n  energy span {hi - lo:.1f} dB", end="")
    if len(known) > 2:
        trimmed = sorted(known)[1:-1]
        print(f"  (excluding the single highest and lowest: "
              f"{max(trimmed) - min(trimmed):.1f} dB)")
    else:
        print()
    if anchors:
        bs = sorted(anchors.items())
        print(f"  tempo       {bs[0][1]:.0f} -> {bs[-1][1]:.0f} bpm "
              f"across {len(bs)} anchors")
        e_flat = (max(sorted(known)[1:-1]) - min(sorted(known)[1:-1])) < 4.0 \
            if len(known) > 2 else False
        if e_flat and abs(bs[-1][1] - bs[0][1]) >= 4:
            print("  -> the arc is carried by TEMPO; energy is essentially flat. For a")
            print("     sustained/hypnotic form that may be the intent, but it means the")
            print("     only dynamic events in the set are whichever tracks sit apart.")

    outliers = [i for i, e in enumerate(energy)
                if e is not None and e < lo + (hi - lo) * 0.25]
    if outliers:
        names = [f"#{i} {Path(T[i]['file']).stem[:22]}" for i in outliers]
        print(f"  dips: {', '.join(names)}")

    # --- the joins as a sequence --------------------------------------------
    print(f"\n  {'join':>5}{'xfade':>7}{'cap':>6}{'2kick':>7}  {'grid':<6}energy pairing")
    print("  " + "-" * 74)
    readings, shapes = [], []
    for k, r in enumerate(TR):
        cap = max_overlap_bars(spec, k)
        traj, reading = trajectory(spec, k, r)
        readings.append(traj.get("pairing", "?"))
        shapes.append(json.dumps({b: (r.get("band_swap") or {}).get(b)
                                  for b in ("low", "mid", "high")}, sort_keys=True))
        snap, _ = phrase_alignment(r)
        xb = r.get("xfade_bars") or r.get("xfade_s")
        bar_s = 4 * 60.0 / (anchors.get(k + 1) or 128.0)
        ov = (xb or 0) * bar_s if r.get("xfade_bars") else (xb or 0)
        kick = low_coexist_s(r, ov, bar_s) if ov else 0.0
        print(f"  {k:>5}{str(xb):>7}{'' if cap is None else f'{cap:>6}'}"
              f"{kick:>6.1f}s  {'off' if snap else 'ok':<6}{reading}")

    # --- monotony: the thing only a whole-mix view can see ------------------
    print()
    flagged = False
    for a, b, lab in runs(readings):
        if lab != "?":
            print(f"  joins {a}-{b} all read \"{lab}\" — {b - a + 1} in a row")
            flagged = True
    uniq = len(set(shapes))
    if uniq == 1 and len(shapes) > 3:
        print(f"  all {len(shapes)} joins share one band_swap choreography — the frequency"
              f"\n  crossovers may be per-pair but the TIMING is a single repeated shape")
        flagged = True
    elif uniq < len(shapes) / 2:
        print(f"  only {uniq} distinct choreographies across {len(shapes)} joins")
        flagged = True
    off = sum(1 for r in TR if phrase_alignment(r)[0])
    if off:
        print(f"  {off}/{len(TR)} joins have bar numbers off the 8-bar phrase grid")
        flagged = True
    if not flagged:
        print("  no repeated runs, and the choreography varies across joins")

    print("\n  Nothing above is a verdict. Whether a flat stretch or a repeated shape is")
    print("  wrong depends on what the mix is for, which this cannot know.\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
