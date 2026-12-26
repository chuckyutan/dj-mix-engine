#!/usr/bin/env python3
"""Print a cue sheet (start time + title per track) for a mix's current manifest.

Start time = where each track begins fading in = cumulative sum of the prior
recipes' a_transition_start_s (matches how assemble_mix.py lays out the timeline).
Tracks overlap the previous one by that join's xfade_s.

    dj-mix cue-sheet \
        --project "<Project>"                     # markdown table (default)
    ... --format plain                            # "mm:ss  Title" lines

Prints to stdout only unless --output is given. Run this whenever the track
structure changes (reorder / add / remove / swap / trim) so the shared cue sheet
stays in sync.

BEATMATCH MIXES (assemble_beatmatch.py, arc-spec driven, no manifest.json)
-------------------------------------------------------------------------
    ... --project "<P>" --spec "projects/<P>/recipes/configs/_arc_spec.json" \
        --offsets "projects/<P>/renders/offsets_v01.json" \
        --mix "projects/<P>/renders/candidates/active/<mix>_master.flac" \
        --valleys 6,10,20,30 --output "projects/<P>/CUE.md"

  --spec PATH     arc-spec; switches to beatmatch mode. Used automatically when
                  the project has no manifest.json and recipes/configs/_arc_spec.json
                  exists.
  --offsets PATH  the assembler's --dump-offsets JSON (real start of each track =
                  where its first sample sounds, pretease included). Default: the
                  newest renders/offsets_*.json of the project. Without any
                  offsets file the starts are computed from the spec with
                  tracklist.compute_offsets() (same placement math, no audio) and
                  the header says so.
  --mix PATH      rendered file: total length is read from it (else the computed
                  timeline length).
  --valleys LIST  1-based JOIN numbers of intentional valleys; the incoming track
                  of each is marked with a star. Transitions carrying "valley"
                  in the spec are marked too.
  --output PATH   also write the sheet there (markdown / plain as --format).
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from dj_mix.paths import ROOT


def mmss(s: float) -> str:
    s = int(round(s))
    return f"{s//3600}:{(s%3600)//60:02d}:{s%60:02d}" if s >= 3600 else f"{s//60}:{s%60:02d}"


def title(fname: str) -> str:
    return os.path.basename(fname).split(". ", 1)[-1].rsplit(".flac", 1)[0]


def beatmatch_sheet(args, base: Path) -> tuple[str, list[float], list[str], float, set[int], str]:
    spec_p = Path(args.spec) if args.spec else base / "recipes/configs/_arc_spec.json"
    spec = json.loads(spec_p.read_text(encoding="utf-8"))
    names = [t["file"] for t in spec["tracks"]]
    offp = Path(args.offsets) if args.offsets else None
    if offp is None:
        cands = sorted((base / "renders").glob("offsets_*.json"), key=lambda p: p.stat().st_mtime)
        offp = cands[-1] if cands else None
    if offp is not None:
        off = json.loads(offp.read_text(encoding="utf-8"))
        starts = [float(o["abs_start_s"]) for o in sorted(off, key=lambda o: o["i"])]
        assert [o["file"] for o in sorted(off, key=lambda o: o["i"])] == names, \
            f"{offp} does not list the spec's tracks in order - re-render with --dump-offsets"
        src = f"real offsets {offp.name}"
        total = None
    else:

        from dj_mix.mix.tracklist import compute_offsets
        starts, total = compute_offsets(spec, base / "analysis")
        src = "computed from the spec (no offsets file)"
    if args.mix:
        import soundfile as sf
        info = sf.info(args.mix)
        total = info.frames / info.samplerate
    if total is None:
        from dj_mix.mix.tracklist import compute_offsets
        total = compute_offsets(spec, base / "analysis")[1]
    valleys = {int(v) for v in (args.valleys or "").split(",") if v.strip()}
    valleys |= {k + 1 for k, t in enumerate(spec["transitions"]) if t.get("valley")}
    return spec.get("mix_name", args.project), starts, names, total, {v + 1 for v in valleys}, src


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    ap.add_argument("--manifest")
    ap.add_argument("--format", choices=["md", "plain"], default="md")
    ap.add_argument("--spec")
    ap.add_argument("--offsets")
    ap.add_argument("--mix")
    ap.add_argument("--valleys")
    ap.add_argument("--output")
    args = ap.parse_args()

    base = ROOT / "projects" / args.project
    mpath = Path(args.manifest) if args.manifest else base / "manifest.json"
    if args.spec or (not args.manifest and not mpath.exists()
                     and (base / "recipes/configs/_arc_spec.json").exists()):
        mix_name, starts, names, total, stars, src = beatmatch_sheet(args, base)
        out = []
        if args.format == "md":
            out.append(f"## {mix_name} — cue sheet ({mmss(total)})\n")
            out.append(f"Start = where each track's first sample sounds ({src})."
                       + (" ★ = intentional valley." if stars else ""))
            out.append("\n| # | Start | Track |\n|---|------|----|")
            for i, (st, n) in enumerate(zip(starts, names), 1):
                out.append(f"|{i}{' ★' if i in stars else ''}|{mmss(st)}|{title(n)}|")
        else:
            for i, (st, n) in enumerate(zip(starts, names), 1):
                out.append(f"{i:2d}{'*' if i in stars else ' '} {mmss(st):>7}  {title(n)}")
            out.append(f"total {mmss(total)}")
        text = "\n".join(out)
        print(text)
        if args.output:
            Path(args.output).write_text(text + "\n", encoding="utf-8")
        return
    m = json.loads(mpath.read_text(encoding="utf-8"))
    recipes = [json.loads((base / t["recipe"]).read_text(encoding="utf-8"))
               for t in m["transitions"]]

    names = [recipes[0]["tracks"]["a"]["path"]]
    for r in recipes:
        names.append(r["tracks"]["b"]["path"])

    cum, starts = 0.0, [0.0]
    for r in recipes:
        cum += float(r["recipe"]["a_transition_start_s"])
        starts.append(cum)
    total = starts[-1] + float(recipes[-1]["tracks"]["b"]["duration_s"])

    if args.format == "md":
        print(f"## {m.get('mix_name', args.project)} — cue sheet ({mmss(total)})")
        print("\n| # | Start | Track |\n|---|------|----|")
        for i, (s, n) in enumerate(zip(starts, names), 1):
            print(f"|{i}|{mmss(s)}|{title(n)}|")
    else:
        for i, (s, n) in enumerate(zip(starts, names), 1):
            print(f"{i:2d}  {mmss(s):>7}  {title(n)}")
        print(f"total {mmss(total)}")


if __name__ == "__main__":
    main()
