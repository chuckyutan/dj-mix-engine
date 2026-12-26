#!/usr/bin/env python3
"""Join test bench: render 2-3 differently built versions of a difficult join and lock the one the listener picks.

    dj-mix join-bench make  --spec S --join 8 --candidate 'long melt={"xfade_bars":48,...}' --candidate 'full stop={...}'
    dj-mix join-bench pick  --spec S --join 8 --name 'long melt' --why "sounds more natural"
    dj-mix join-bench list  --spec S         # locked joins, and whether the spec still matches them
    dj-mix join-bench apply --spec S         # write the locked forms back into a regenerated spec
    dj-mix join-bench free  --spec S --join 8   # release a lock (when the listener wants to redo it)

--join is 0-based. A candidate overrides the current settings; a null value removes that setting. "track_a"/"track_b"
take track-side settings such as {"warp": "varispeed"}. The current settings are always rendered too, as "as is".
Output goes to renders/candidates/bench/join08/, each version with 40 s before and after.

Vary the construction, not just level or length (melt / drop to quiet first / clean cut / hand over the low end first).
Recommending one is fine, but the listener decides: run pick only after they have chosen.
"""
import argparse
import contextlib
import datetime
import io
import json
import re
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import soundfile as sf

from dj_mix.mix import join_lock as jl

AS_IS = "as is"                          # the current settings, always rendered as candidate 0
NAME_ALIASES = {"今のまま": AS_IS}       # name used by older bench.json files


def override(spec, k, over):
    s = json.loads(json.dumps(spec))
    over = dict(over)
    for key, i in (("track_a", k), ("track_b", k + 1)):
        s["tracks"][i].update(over.pop(key, {}))
    t = s["transitions"][k]
    for q, v in over.items():
        if v is None:
            t.pop(q, None)
        else:
            t[q] = v
    return s


def write(p, d):
    """Match the existing file's indentation."""
    m = re.search(r"\n( +)\"", p.read_text()) if p.exists() else None
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(d, ensure_ascii=False, indent=len(m[1]) if m else 1) + "\n")


def bench_dir(spec, k):
    return jl.ROOT / "projects" / spec["project"] / f"renders/candidates/bench/join{k:02d}"


@contextmanager
def only(spec, k):
    """Load only the two tracks of join k; place the rest by length alone. Offsets match a full load."""
    from dj_mix.mix import assemble_beatmatch as ab
    from dj_mix.mix.verify_mix import Ghost
    names = {spec["tracks"][i]["file"] for i in (k, k + 1)}
    ghost = lambda y: isinstance(y, Ghost)
    last = {}

    def load(path, *a, **q):
        if Path(path).name in names:
            return real["load_norm"](path, *a, **q)
        i = sf.info(str(path))
        return Ghost(round(i.frames * ab.SR / i.samplerate)), 0.0

    def key(*, source_path, **q):
        last["real"] = source_path.name in names
        return real["warp_cache_key"](source_path=source_path, **q)

    def loop(y, sr, *, loop_s, times, **q):
        if not ghost(y):
            return real_loop(y, sr, loop_s=loop_s, times=times, **q)
        n = int(loop_s * sr)
        return Ghost(len(y) + times * n) if 2 <= n <= len(y) and times >= 1 else y

    rb, pf = ab.rb_io, ab.perform
    fake = dict(
        load_norm=load, warp_cache_key=key,
        load_cached_warp=lambda d, q: real["load_cached_warp"](d, q) if last["real"] else None,
        save_cached_warp=lambda d, q, y, sr: None if ghost(y) else real["save_cached_warp"](d, q, y, sr),
        rb_io=SimpleNamespace(timemap_stretch=lambda y, sr, m, **q: Ghost(m[-1][1]) if ghost(y) else rb.timemap_stretch(y, sr, m, **q)),
        perform=SimpleNamespace(
            ladder=pf.ladder,
            take_low_out=lambda y, *a, **q: None if ghost(y) else pf.take_low_out(y, *a, **q),
            varispeed_to_grid=lambda y, g, m, sr: (*ab.timewarp_to_grid(y, g, m), 0.0) if ghost(y) else pf.varispeed_to_grid(y, g, m, sr)))
    real = {n: getattr(ab, n) for n in fake}
    real_loop = ab.mv.loop_tail
    for n, f in fake.items():
        setattr(ab, n, f)
    ab.mv.loop_tail = loop
    try:
        yield
    finally:
        for n, f in real.items():
            setattr(ab, n, f)
        ab.mv.loop_tail = real_loop


def make(spec, k, cands):
    import numpy as np

    from dj_mix.mix import assemble_beatmatch as ab
    from dj_mix.mix.critic_candidates import defects, measure
    from dj_mix.mix.render_join import render_join
    proj = jl.ROOT / "projects" / spec["project"]
    prep = SimpleNamespace(target_lufs_seg=-16.0, lufs_clamp_db=12.0, peak_ceiling=-1.0, dump_offsets=None)
    out = bench_dir(spec, k)
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("*.flac"):                     # only what this bench wrote last time
        f.unlink()
    rows = []
    for n, (name, over) in enumerate([(AS_IS, {})] + cands):
        s = override(spec, k, over)
        with only(s, k), contextlib.redirect_stdout(io.StringIO()):
            tl = ab.prepare_timeline(s, prep, proj / s.get("tracks_dir", "tracks/used"), proj / "analysis", proj / "renders/.warp_cache")
        y, info = render_join(tl, k, lead_s=40, tail_s=40)
        del tl
        f = out / f"{n}_{re.sub(r'[^0-9A-Za-zぁ-んァ-ヶー一-龠]+', '_', name)}.flac"
        sf.write(str(f), np.clip(y, -1, 1), ab.SR, subtype="PCM_24")
        m = measure(y, info["join_at_s"], info["overlap_s"])
        rows.append(dict(name=name, file=f.name, **jl.current(s, k)))
        print(f"\n[{n}] {name}: overlap {info['overlap_s']:.0f} s, next track enters at {info['join_at_s']:.0f} s, total {len(y)/ab.SR:.0f} s\n    {f}")
        for d in defects(m) if m else []:
            print(f"    measured: {d}")
    a, b = (spec["tracks"][i]["file"] for i in (k, k + 1))
    (out / "bench.json").write_text(json.dumps(dict(a=a, b=b, candidates=rows), ensure_ascii=False, indent=1))


def put(spec, k, x):
    t = spec["transitions"][k]
    keep = {q: v for q, v in t.items() if q in jl.NOT_SOUND}
    t.clear()
    t.update({**x["transition"], **keep})
    for i, w in zip((k, k + 1), x["warp"]):
        spec["tracks"][i].pop("warp", None)
        if w:
            spec["tracks"][i]["warp"] = w


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["make", "pick", "list", "apply", "free"])
    ap.add_argument("--spec", type=Path, required=True)
    ap.add_argument("--join", type=int)
    ap.add_argument("--candidate", action="append", default=[])
    ap.add_argument("--name")
    ap.add_argument("--why", default="")
    a = ap.parse_args()
    spec = json.loads(a.spec.read_text())
    locks, p = jl.load(spec), jl.path(spec)
    if a.cmd in ("make", "pick", "free") and (a.join is None or not 0 <= a.join < len(spec["transitions"])):
        ap.error(f"--join must be 0 to {len(spec['transitions'])-1} (0 is the first join)")
    k = a.join
    if a.cmd == "make":
        if not 1 <= len(a.candidate) <= 3:
            ap.error("give 1-3 --candidate options (dj-mix candidates suggests some)")
        from dj_mix import gate
        gate.enter()
        make(spec, k, [(n, json.loads(v)) for n, v in (c.split("=", 1) for c in a.candidate)])
        print("\nAfter the listener has chosen: dj-mix join-bench pick --name <name> --why <their reason>")
    elif a.cmd == "pick":
        d = json.loads((bench_dir(spec, k) / "bench.json").read_text())
        if [d["a"], d["b"]] != [spec["tracks"][i]["file"] for i in (k, k + 1)]:
            sys.exit("the tracks differ from when the bench was made (the order changed); start again from make")
        a.name = NAME_ALIASES.get(a.name, a.name)
        for c in d["candidates"]:
            c["name"] = NAME_ALIASES.get(c["name"], c["name"])
        x = next((c for c in d["candidates"] if c["name"] == a.name), None)
        if not x:
            sys.exit(f"candidates are {[c['name'] for c in d['candidates']]}")
        if not a.why:
            ap.error("--why needs the listener's reason")
        put(spec, k, x)
        write(a.spec, spec)
        locks = [q for q in locks if (q["a"], q["b"]) != (d["a"], d["b"])]
        locks.append(dict(a=d["a"], b=d["b"], choice=a.name, why=a.why, rejected=[c["name"] for c in d["candidates"] if c is not x],
                          date=datetime.date.today().isoformat(), transition=x["transition"], warp=x["warp"]))
        write(p, locks)
        print(f"locked: {a.name}\n  also rewrite the spec's note to match the chosen form and the reason")
    elif a.cmd == "apply":
        bad = jl.broken(spec)
        for j, x, d in bad:
            put(spec, j, x)
            print(f"join {j}: restored to \"{x['choice']}\" ({', '.join(d)})")
        if bad:
            write(a.spec, spec)
        else:
            print("all locked joins are unchanged")
    elif a.cmd == "free":
        x = jl.find(spec, k, locks)
        if not x:
            sys.exit("this join is not locked")
        write(p, [q for q in locks if q is not x])
        print(f"lock released: {x['choice']}")
    else:
        bad = {j: d for j, _, d in jl.broken(spec)}
        for j in range(len(spec["transitions"])):
            x = jl.find(spec, j, locks)
            if x:
                print(f"join {j} {x['a'][:34]} → {x['b'][:34]}: \"{x['choice']}\" {x['date']} {x['why']}" + (f"  * differs: {', '.join(bad[j])}" if j in bad else ""))
        print(f"{len(locks)} locked")


if __name__ == "__main__":
    main()
