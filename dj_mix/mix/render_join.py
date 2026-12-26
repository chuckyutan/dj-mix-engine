#!/usr/bin/env python3
"""Render ONE join out of an arc-spec, so a transition can be auditioned — and
compared against variants — without re-rendering the whole mix.

    # hear join 12 as the spec currently has it
    dj-mix render-join \
        --spec 'projects/<P>/recipes/configs/<mix>_arc_spec.json' \
        --join 12 --output /tmp/j12_base.flac

    # ...and three candidates, to pick from
    ... --join 12 --set xfade_bars=24            --output /tmp/j12_long.flac
    ... --join 12 --set 'b_hpf_open=[400,20]'    --output /tmp/j12_bloom.flac
    ... --join 12 --set a_fade=false             --output /tmp/j12_nofade.flac

Why it still prepares the WHOLE timeline first (and why that is fine)
---------------------------------------------------------------------
A join's audio cannot be derived from its two tracks alone. Each beatmatched
track is warped onto the master grid of its entire run, and the run's tempo curve
is interpolated over absolute bar index — so the warp of any one track depends on
every track before it. The overlap length likewise falls out of a cursor
accumulated across the whole spec. So this script runs the real
`prepare_timeline()` over the full spec and then mixes only the requested pair.

With a warm warp cache that setup costs ~40 s for a two-hour mix, which is the
whole point: you pay it once per candidate instead of rendering 121 minutes.

What this is NOT
----------------
The output is the two tracks' own contribution to the join, not a byte-exact
slice of the finished mix. Two things differ by design:
  * track A is heard at full level going in — its own fade-IN from the PREVIOUS
    join is not applied, because for auditioning you want A already established;
  * where a third track is still sounding across the join, the full mix contains
    it and this does not.
Use `--verify` to have it tell you whether the requested join is free of
third-track overlap, i.e. whether an exact comparison against the full mix is
even meaningful.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import soundfile as sf

from dj_mix.mix.assemble_beatmatch import (
    ROOT,
    SR,
    apply_incoming_edge,
    apply_outgoing_edge,
    prepare_timeline,
    raw_overlap,
)
from dj_mix.rendering.dsp import db_to_lin


def coerce(raw: str):
    """--set values are JSON when they parse as JSON, else a bare string."""
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


# Knobs that move the TIMELINE, not just the fade shape. Overriding any of these
# changes bar counts / overlap / placement, so the whole timeline must be prepared
# again. Everything else only reshapes audio inside an already-fixed window, so a
# caller sweeping those (the candidate generator) can prepare once and reuse.
PLACEMENT_KNOBS = frozenset({
    "mode", "xfade_bars", "xfade_s", "b_entry_bar", "a_trim_bar", "b_pretease_bars",
})


def affects_placement(keys) -> bool:
    return any(k in PLACEMENT_KNOBS for k in keys)


def render_join(tl, k: int, headroom_db: float = -2.5,
                 lead_s: float = 20.0, tail_s: float = 20.0) -> tuple[np.ndarray, dict]:
    """Mix just tracks k and k+1 out of an already-prepared timeline.

    Returns (audio, info). `info["join_at_s"]` is where the incoming track starts
    inside the returned excerpt — every measurement the candidate scorer makes is
    relative to that point, since candidates have different lengths.
    """
    r = tl.trans[k]
    y_a = np.array(tl.warped[k], copy=True)
    y_b = np.array(tl.warped[k + 1], copy=True)
    L_a, L_b = len(y_a), len(y_b)

    # The overlap is clamped per side against that side's own length; the two
    # clamps genuinely differ when one track is shorter than the overlap.
    raw_ov = raw_overlap(tl.modes[k], tl.offset[k], L_a,
                         tl.offset[k + 1], r.get("xfade_s", 24))
    ov_a, ov_b = min(raw_ov, L_a), min(raw_ov, L_b)
    bpm = tl.local_bpm(k)
    bar_s = tl.bpb * 60.0 / bpm
    label = f"{k}->{k + 1}"

    # Order matters and mirrors the assembler exactly: the outgoing edge is shaped
    # against the UNTOUCHED incoming track (tl.warped[k+1], not the local y_b that
    # is about to be faded), because that is the state the full-mix loop sees when
    # it reaches track k's A-edge. These are the same two functions the assembler
    # calls — this file used to carry its own copy, and the copy silently lost the
    # sidechain trigger.
    apply_outgoing_edge(y_a, r, ov_a, bar_s, tl.bpb, bpm, label, tl.warped[k + 1])
    apply_incoming_edge(y_b, r, ov_b, bar_s, tl.bpb, label)

    b_off = tl.offset[k + 1] - tl.offset[k]
    total = max(L_a, b_off + L_b)
    out = np.zeros((total, 2), dtype=np.float32)
    out[:L_a] += y_a
    out[b_off:b_off + L_b] += y_b

    lead = max(0, b_off - int(lead_s * SR))
    tail = min(total, b_off + max(ov_a, ov_b) + int(tail_s * SR))
    out = (out[lead:tail] * db_to_lin(headroom_db)).astype(np.float32)

    return out, {
        "join_at_s": (b_off - lead) / SR,
        "overlap_s": raw_ov / SR,
        "bpm": bpm,
        "mode": tl.modes[k],
        "a": tl.tracks_spec[k]["file"],
        "b": tl.tracks_spec[k + 1]["file"],
    }


def third_track_overlaps(tl, k: int) -> list[str]:
    """Which OTHER tracks are still sounding anywhere across join k's window."""
    lo = tl.offset[k + 1]
    hi = min(tl.offset[k] + tl.lengths[k], tl.offset[k + 1] + tl.lengths[k + 1])
    hits = []
    for j in range(tl.n):
        if j in (k, k + 1):
            continue
        if tl.offset[j] < hi and tl.offset[j] + tl.lengths[j] > lo:
            hits.append(tl.tracks_spec[j]["file"])
    return hits


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--spec", required=True)
    ap.add_argument("--join", type=int, required=True,
                    help="0-based join index (join k joins track k -> track k+1)")
    ap.add_argument("--output", required=True)
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override one transition knob for this render only, e.g. "
                         "xfade_bars=24 or 'b_hpf_open=[400,20]'. Repeatable. The "
                         "spec on disk is never modified.")
    ap.add_argument("--lead-s", type=float, default=20.0,
                    help="seconds of A to keep before the overlap starts (default 20)")
    ap.add_argument("--tail-s", type=float, default=20.0,
                    help="seconds of B to keep after the overlap ends (default 20)")
    ap.add_argument("--verify", action="store_true",
                    help="report whether a third track overlaps this join, i.e. whether "
                         "this render can be compared exactly against the full mix")
    ap.add_argument("--target-lufs-seg", type=float, default=-16.0)
    ap.add_argument("--lufs-clamp-db", type=float, default=12.0)
    ap.add_argument("--peak-ceiling", type=float, default=-1.0)
    ap.add_argument("--headroom-db", type=float, default=-2.5)
    ap.add_argument("--cache-dir", default=None)
    ap.add_argument("--no-cache", action="store_true")
    args = ap.parse_args()
    from dj_mix import gate
    gate.enter(heavy=True)

    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    proj = ROOT / "projects" / spec["project"]
    used = proj / spec.get("tracks_dir", "tracks/used")
    adir = proj / "analysis"
    cache_dir = None if args.no_cache else Path(
        args.cache_dir or (proj / "renders" / ".warp_cache"))

    k = args.join
    if not 0 <= k < len(spec["transitions"]):
        sys.exit(f"--join {k} out of range: use 0 to {len(spec['transitions'])-1} (0 is the first join)")

    # Overrides are applied to the in-memory spec BEFORE prepare_timeline, because
    # knobs like xfade_bars / b_entry_bar / a_trim_bar change the placement itself,
    # not just the fade shape. Applying them later would silently do nothing.
    for item in args.set:
        if "=" not in item:
            sys.exit(f"--set expects KEY=VALUE, got {item!r}")
        key, raw = item.split("=", 1)
        spec["transitions"][k][key.strip()] = coerce(raw.strip())
        print(f"  override: transitions[{k}].{key.strip()} = {coerce(raw.strip())!r}")

    prep = SimpleNamespace(target_lufs_seg=args.target_lufs_seg,
                           lufs_clamp_db=args.lufs_clamp_db,
                           peak_ceiling=args.peak_ceiling,
                           dump_offsets=None)
    tl = prepare_timeline(spec, prep, used, adir, cache_dir)

    a_name = tl.tracks_spec[k]["file"]
    b_name = tl.tracks_spec[k + 1]["file"]
    print(f"\nJoin {k}: {a_name}\n     -> {b_name}")

    if args.verify:
        others = third_track_overlaps(tl, k)
        if others:
            print(f"  NOTE: {len(others)} other track(s) also sound across this join, so "
                  f"this render is NOT a slice of the full mix:")
            for o in others:
                print(f"        - {o}")
        else:
            print("  no third track overlaps this join — the pair's contribution here IS "
                  "the full mix's content (modulo A's own fade-in from the previous join).")

    out, info = render_join(tl, k, headroom_db=args.headroom_db,
                            lead_s=args.lead_s, tail_s=args.tail_s)
    print(f"  overlap {info['overlap_s']:.1f}s   master {info['bpm']:.1f} bpm   "
          f"mode {info['mode']}")

    outp = Path(args.output)
    outp.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(outp), out, SR, subtype="PCM_24")
    peak = float(np.abs(out).max())
    print(f"\n✓ {outp}\n  {len(out) / SR:.1f}s   peak "
          f"{20 * np.log10(peak + 1e-12):.2f} dBFS   "
          f"(join lands at {info['join_at_s']:.1f}s in)")


if __name__ == "__main__":
    main()
