#!/usr/bin/env python3
"""Commands for liveset-style mixes (rebuilding tracks from their parts). Workflow: .claude/skills/build-liveset-mix/SKILL.md.

  dj-mix liveset init     --spec S --tracks key=path ...   create a starter spec (also finds each track's first bar)
  dj-mix liveset heads    --spec S [--force]               find the first bar (head_beats) and write it to the spec
  dj-mix liveset separate --spec S [--only k ...]          separate stems (one process per track)
  dj-mix liveset survey   --spec S                         survey the material (low-end runs, breaks, stem quality, bass match)
  dj-mix liveset draft    --spec S --order a b c [--stay 136]  write a skeleton (refused if the spec already has low/layers)
  dj-mix liveset ideas    --spec S --at BAR [--only k ...]  find material that fits what is playing at that bar
  dj-mix liveset clash    --spec S                         harmonic clashes between upper layers
  dj-mix liveset handoff  --spec S                         write CUE.md and the track list for other tooling
  dj-mix liveset check    --spec S                         checks before rendering
  dj-mix liveset render   --spec S --out X.flac [--bars A B]   render (--bars for a partial preview)
  dj-mix liveset review   --spec S --audio X.flac          measure the rendered audio
  dj-mix liveset learn    --name N --note SOURCE --audio A.flac [B.flac ...]  measure a live recording and store it as a reference
  dj-mix liveset compare  --audio X.flac                   compare your mix with the references (both accept --bpm LOW HIGH)
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from ..paths import ROOT
from .engine import STEMS, Session


def dump(p, d):
    """Write JSON with each group of bar numbers on one line, for readability"""
    import re
    t = json.dumps(d, ensure_ascii=False, indent=1)
    t = re.sub(r"\[\s+((?:-?[\d.]+,?\s*)+)\]", lambda m: "[" + ", ".join(m[1].replace(",", " ").split()) + "]", t)
    Path(p).write_text(t + "\n")


def rel(v, spec):
    """Store track paths relative to the project, so the folder can be moved"""
    import os
    v = Path(v).resolve()
    root = next((p for p in Path(spec).resolve().parents if (p / "project.json").exists()), None)
    if not v.exists():
        sys.exit(f"track not found: {v}")
    if root is None:
        sys.exit("put the spec inside a project that has a project.json")
    return os.path.relpath(v, root)


def main():
    ap = argparse.ArgumentParser(prog="dj-mix liveset", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices="init heads separate _sep1 survey draft ideas clash check render review handoff learn compare".split())
    ap.add_argument("--spec")
    ap.add_argument("--tracks", nargs="+")
    ap.add_argument("--only", nargs="+")
    ap.add_argument("--order", nargs="+")
    ap.add_argument("--stay", type=int, default=136)
    ap.add_argument("--span", type=int, default=40)
    ap.add_argument("--at", type=int)
    ap.add_argument("--out")
    ap.add_argument("--audio", nargs="+")
    ap.add_argument("--name")
    ap.add_argument("--note", default="")
    ap.add_argument("--bpm", type=float, nargs=2, default=(110, 150))
    ap.add_argument("--breathe", type=int, default=0, help="draft: every N bars, drop the low end for 8-16 bars and bring the same one back (0 = never)")
    ap.add_argument("--handover", choices=["morph", "gap"], default="morph", help="draft: low-end handover style; gap = leave a stretch without low end in between")
    ap.add_argument("--bars", type=float, nargs=2)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.cmd not in ("init", "separate", "handoff"):       # separate: the per-track children take the seats
        from dj_mix import gate
        gate.enter(heavy=a.cmd in ("render", "review", "learn", "compare", "_sep1"))
    if a.cmd in ("learn", "compare"):
        from dj_mix.liveset.learn import measure, references, save, table
        if not a.audio or (a.cmd == "learn" and not a.name):
            ap.error("--audio" + (" and --name" if a.cmd == "learn" else "") + " required")
        r = measure(a.audio, a.bpm)
        if a.cmd == "learn":
            save(a.name, r, a.note)
        print(table([(a.name or Path(a.audio[0]).stem, r)] + [(k, v) for k, v in references().items() if k != a.name]))
        return
    if not a.spec:
        ap.error("--spec required")
    if a.cmd == "init":
        if Path(a.spec).exists():
            sys.exit("the spec already exists")
        Path(a.spec).parent.mkdir(parents=True, exist_ok=True)
        dump(a.spec, dict(version="v01", tempo=120, total_bars=1, target_lufs=-11.8, low=[], swaps=[], layers=[],
                          tracks={k: {"file": rel(v, a.spec)} for k, v in (t.split("=", 1) for t in a.tracks)}))
    s = Session(a.spec)
    if a.cmd in ("init", "heads"):
        from dj_mix.liveset.survey import find_head
        for k, t in s.spec["tracks"].items():
            if "head_beats" in t and not a.force:
                continue
            if a.cmd == "heads" and s.spec["low"] and not a.force:
                sys.exit("this spec already has an arrangement. Moving the first bar shifts the source bar numbers and changes the audio. Use --force to do it anyway")
            h = find_head(s, k)
            t["head_beats"] = h["head_beats"]
            print(f"{k}: head_beats {h['head_beats']:+d}  {h['how']} (evidence {h['evidence']:.0%})", flush=True)
        dump(a.spec, s.spec)
        return
    if a.cmd == "_sep1":
        from dj_mix.separation.separate import separate_stems
        separate_stems(s.src_path(a.only[0]), s.stem_path(a.only[0], "x").parent.parent, model_name="htdemucs")
    elif a.cmd == "separate":
        import importlib.util
        if importlib.util.find_spec("demucs") is None or importlib.util.find_spec("torch") is None:
            sys.exit("stem separation needs PyTorch and Demucs: pip install -e '.[stems]'")
        failed = []
        for k in a.only or s.spec["tracks"]:
            if all(s.stem_path(k, q).exists() for q in STEMS):
                print(k, "already separated")
                continue
            r = subprocess.run([sys.executable, "-m", "dj_mix.liveset.cli", "_sep1", "--spec", a.spec, "--only", k], capture_output=True, text=True)
            print(k, "separated" if r.returncode == 0 else "failed\n" + r.stderr[-800:], flush=True)
            if r.returncode:
                failed.append(k)
        if failed:
            sys.exit(f"separation failed: {', '.join(failed)}")
    elif a.cmd == "survey":
        from dj_mix.liveset.survey import low_match, stem_quality, track_map
        ks = a.order or list(s.spec["tracks"])
        for k in ks:
            d = track_map(s, k)
            print(f"{k}: {d['bpm']:.2f} BPM {d['bars']} bars / with low end {d['low_runs']} / without {d['beatless']}")
            q = stem_quality(s, k)
            print("   stems:", q or "not separated")
        for x, y in zip(ks, ks[1:]):
            print(f"{x} -> {y}:", low_match(s, x, y))
    elif a.cmd == "draft":
        from dj_mix.liveset.draft import draft
        if s.spec["low"] and not a.force:
            sys.exit("this spec already has an arrangement. Write to another spec or use --force")
        d = draft(s, a.order or list(s.spec["tracks"]), a.stay, a.span, breathe=a.breathe, handover=a.handover)
        dump(a.spec, d)
        s = Session(a.spec)
        print(f"{d['total_bars']} bars / {s.sec(d['total_bars'])/60:.1f} min")
        print("\n".join(d["notes"]))
    elif a.cmd == "ideas":
        from dj_mix.liveset.ideas import WORD, ideas
        print(f"Material that can be added at bars {a.at}-{a.at+8} ({s.sec(a.at)//60:.0f}:{s.sec(a.at)%60:02.0f}), most tonal first:")
        for r in ideas(s, a.at, a.only):
            print(f"  {r['src']} {r['part']} source bar {r['bar']}  tonality {r['tone']}  {WORD[r['cls']]} ({r['clash']:+.3f})  speed {r['speed']:+.1f}%"
                  f"  bands with room {', '.join(r['room']) or 'none'}" + ("  (this track is already playing)" if r["playing"] else ""))
    elif a.cmd == "clash":
        from dj_mix.liveset.ideas import WORD, clashes
        for x, p, q, r in clashes(s):
            print(f"  bar {x} {p} x {q}: {WORD[r['cls']]}" + (f" (of {r['both']} bars where both are tonal, {r['bad']} clash)" if r["both"] else ""))
    elif a.cmd == "handoff":
        from dj_mix.liveset.handoff import write
        t, arc, o = write(s)
        print(t)
        if (ROOT / "scripts/registry.py").exists():
            print(f"To the registry: python scripts/registry.py sync --spec '{arc}' --status auto --offsets '{o}'")
    if a.cmd in ("draft", "check", "render"):
        from dj_mix.liveset.review import check
        c = check(s)
        print("\n".join(f"{x}: {y}" for x, y in c) or "check: no problems")
        if a.cmd == "render" and any(x == "ERROR" for x, _ in c):
            sys.exit("not rendering because of the errors above")
    if a.cmd == "render":
        from dj_mix.liveset.master import master
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=out.parent, prefix=".liveset_", suffix=".f32") as f:
            n = s.render(f.name, a.bars)
            print(out, master(f.name, n, out, s.spec.get("target_lufs", -11.8)))
    if a.cmd == "review":
        from dj_mix.liveset.review import review
        print("\n".join(review(s, a.audio[0])))


if __name__ == "__main__":
    main()
