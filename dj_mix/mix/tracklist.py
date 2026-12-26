#!/usr/bin/env python3
"""Generate a human-readable tracklist (main chain start times + overlay/bed
placements + artist/title/label) for a beatmatch-assembler mix.

Why this exists: `cue_sheet.py` assumes the assemble_mix.py path (manifest.json
+ per-join recipe JSONs with `a_transition_start_s`), which does not apply to
`assemble_beatmatch.py` mixes — those are driven directly by an arc-spec with
bar-based crossfades, tempo-warped runs, b_entry_bar/a_trim_bar trims, etc.
This script reimplements assemble_beatmatch.py's placement math (same formulas
as `prepare_timeline()`) WITHOUT loading or warping any audio — it only needs
each track's cached analysis JSON (downbeats_s, duration_s) — so it is fast and
has no heavy dependencies (no rubberband/essentia needed to run this).

Verified against a real render: this reproduces the assembler's own total
duration to the second.

    dj-mix tracklist \
        --project "<Project>" \
        --spec "projects/<Project>/recipes/configs/<mix>_arc_spec.json" \
        --overlays "projects/<Project>/recipes/overlays/<mix>_overlays.json" \
        --output "projects/<Project>/TRACKLIST.md"

Re-run this whenever the arc-spec or overlay-spec changes (reorder / add /
remove / swap / re-trim a main track, or add/move/drop an overlay bed) so the
tracklist stays in sync — the same discipline as cue_sheet.py.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

try:
    from mutagen.flac import FLAC
except ImportError:
    FLAC = None

from dj_mix.paths import ROOT

SR = 44100


def mmss(s: float) -> str:
    s = max(0, int(round(s)))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m}:{sec:02d}"


def title_from_filename(fname: str) -> str:
    stem = Path(fname).stem.split(". ", 1)[-1]
    if " - " in stem:
        stem = stem.split(" - ", 1)[1]
    return stem


def label_from_copyright(c: str | None) -> str | None:
    """Some stores' copyright tags look like '2025 Label Name 2025 Label
    Name' (year + label, duplicated) or use (P)/(C)/©/℗ prefixes. Strip years
    and rights symbols and de-duplicate."""
    if not c:
        return None
    parts = re.split(r"\d{4}", c.strip())
    seen = []
    for p in parts:
        p = re.sub(r"\(P\)|\(C\)|[©℗]", "", p, flags=re.IGNORECASE)
        p = p.strip(" ().").strip()
        if p and p not in seen:
            seen.append(p)
    return seen[0] if seen else c.strip()


def read_tags(path: Path) -> dict:
    if FLAC is None or not path.exists():
        return {"artist": None, "title": title_from_filename(path.name),
                "album": None, "label": None}
    try:
        a = FLAC(str(path))
    except Exception:
        return {"artist": None, "title": title_from_filename(path.name),
                "album": None, "label": None}
    parsed_artist = None
    stem_parts = path.stem.split(". ", 1)
    if len(stem_parts) == 2 and " - " in stem_parts[1]:
        parsed_artist = stem_parts[1].split(" - ", 1)[0]
    return {
        "artist": a.get("artist", [None])[0] or parsed_artist,
        "title": a.get("title", [None])[0] or title_from_filename(path.name),
        "album": a.get("album", [None])[0],
        "label": label_from_copyright(a.get("copyright", [None])[0]),
    }


# ---------------------------------------------------------------------------
# Placement math — mirrors assemble_beatmatch.py's prepare_timeline(), but
# using only each track's analysis JSON (no audio load / no rubberband call).
# ---------------------------------------------------------------------------

def regular_grid(analysis: dict) -> np.ndarray:
    db = np.asarray(analysis["downbeats_s"], dtype=np.float64)
    dur = float(analysis["duration_s"])
    if len(db) >= 2:
        bar = float(np.median(np.diff(db)))
        phase = float(db[0]) % bar
    else:
        bpb = int(analysis.get("beats_per_bar", 4))
        bar = bpb * 60.0 / float(analysis["tempo_bpm"])
        phase = float(db[0]) if len(db) else 0.0
    n = int(np.floor((dur - phase) / bar)) + 1
    return phase + np.arange(max(n, 2)) * bar


def out_first_and_len(n_in_samples: int, grid_s: np.ndarray, master_s: np.ndarray):
    g = grid_s * SR
    m = master_s - master_s[0]
    r0 = (m[1] - m[0]) / (grid_s[1] - grid_s[0])
    rl = (m[-1] - m[-2]) / (grid_s[-1] - grid_s[-2])
    out_db = m + (grid_s[0] * r0)
    out_first = float(out_db[0])
    tail_out = out_db[-1] * SR + (n_in_samples - g[-1]) * rl
    return out_first, int(round(tail_out))


def compute_offsets(spec: dict, adir: Path) -> tuple[list[float], float]:
    tracks_spec = spec["tracks"]
    trans = spec["transitions"]
    n = len(tracks_spec)
    assert len(trans) == n - 1, "transitions must be tracks-1"

    bm = spec.get("beatmatch", {})
    bpb = int(bm.get("beats_per_bar", 4))
    default_xbars = int(bm.get("xfade_bars", 16))
    anchors = sorted(bm.get("tempo_anchors", []), key=lambda a: a["track"])

    modes = [t.get("mode", "blend") for t in trans]
    is_bm = [False] * n
    for i, mode in enumerate(modes):
        if mode == "beatmatch":
            is_bm[i] = is_bm[i + 1] = True

    durs, grids = [], []
    for idx, ts in enumerate(tracks_spec):
        a = json.loads((adir / (Path(ts["file"]).stem + ".json")).read_text())
        grid = regular_grid(a)
        dur_n = int(float(a["duration_s"]) * SR)
        b_entry = int(trans[idx - 1].get("b_entry_bar", 0)) if idx > 0 else 0
        if b_entry > 0 and b_entry < len(grid) - 1:
            cut = int(grid[b_entry] * SR)
            dur_n -= cut
            grid = grid[b_entry:] - grid[b_entry]
        a_trim = int(trans[idx].get("a_trim_bar", 0)) if idx < n - 1 else 0
        if a_trim > 0 and a_trim < len(grid) - 1:
            dur_n = int(grid[a_trim] * SR)
            grid = grid[: a_trim + 1]
        loop_cfg = trans[idx].get("a_loop") if idx < n - 1 else None
        if loop_cfg:
            bar_len = float(np.median(np.diff(grid))) if len(grid) > 2 else 2.0
            loop_bars = float(loop_cfg.get("bars", 4))
            times = int(loop_cfg.get("times", 1))
            dur_n += int(loop_bars * bar_len * SR * times)
            grid = np.concatenate(
                [grid, grid[-1] + bar_len * np.arange(1, int(round(loop_bars * times)) + 1)]
            )
        # assemble_mix.py path: skip start_s, then play use_dur (the last track
        # keeps its full remainder; the assembler only trims an outgoing A)
        if not any(t.get("mode") == "beatmatch" for t in trans):
            dur_n -= int(float(ts.get("start_s", 0.0)) * SR)
            if "use_dur" in ts and idx < n - 1:
                dur_n = min(dur_n, int(float(ts["use_dur"]) * SR))
        durs.append(dur_n)
        grids.append(grid)

    bm_idx = [i for i in range(n) if is_bm[i]]
    start_bar, run_of, run_master = {}, {}, {}
    if bm_idx:
        b, rid, run_tracks = 0, -1, []

        def _flush(run_tracks, rid):
            if not run_tracks:
                return
            ax = [start_bar[a["track"] - 1] for a in anchors
                  if (a["track"] - 1) in run_of and run_of[a["track"] - 1] == rid]
            ay = [float(a["bpm"]) for a in anchors
                  if (a["track"] - 1) in run_of and run_of[a["track"] - 1] == rid]
            if not ax:
                ax, ay = [0], [128.0]
            total_bars = start_bar[run_tracks[-1][0]] + run_tracks[-1][1] + 1
            bars = np.arange(total_bars + 2)
            bpm_curve = np.interp(bars, ax, ay)
            bar_len = bpb * 60.0 / bpm_curve
            run_master[rid] = np.concatenate([[0.0], np.cumsum(bar_len)])

        for k, i in enumerate(bm_idx):
            is_run_start = (k == 0 or bm_idx[k] != bm_idx[k - 1] + 1
                             or modes[bm_idx[k - 1]] != "beatmatch")
            if is_run_start:
                _flush(run_tracks, rid)
                rid += 1
                b, run_tracks = 0, []
            run_of[i] = rid
            start_bar[i] = b
            bars_i = len(grids[i]) - 1
            run_tracks.append((i, bars_i))
            if k < len(bm_idx) - 1 and bm_idx[k + 1] == i + 1 and modes[i] == "beatmatch":
                xb = int(trans[i].get("xfade_bars", default_xbars))
                xb += int(trans[i].get("b_pretease_bars", 0))
                xb = min(xb, bars_i - 1)
                b += bars_i - xb
        _flush(run_tracks, rid)

    offset, lengths = [0] * n, [0] * n
    base_time_by_run, cur = {}, 0
    for i in range(n):
        if is_bm[i]:
            rid = run_of[i]
            master = run_master[rid]
            sb = start_bar[i]
            mseg = master[sb: sb + len(grids[i])]
            out_first, out_len = out_first_and_len(durs[i], grids[i], mseg)
            lengths[i] = out_len
            if rid not in base_time_by_run:
                base_time_by_run[rid] = cur / SR
            off = int(round((base_time_by_run[rid] + master[sb] - out_first) * SR))
            offset[i] = off
            cur = off + lengths[i]
            if i < n - 1 and modes[i] != "beatmatch":
                xf = float(trans[i].get("xfade_s", 24))
                cur = max(cur - int(xf * SR), off + 1)
        else:
            lengths[i] = durs[i]
            offset[i] = cur
            if i < n - 1:
                xf = float(trans[i].get("xfade_s", 24))
                cur += max(lengths[i] - int(xf * SR), 1)

    min_off = min(offset)
    if min_off < 0:
        offset = [o - min_off for o in offset]
    total = max(offset[i] + lengths[i] for i in range(n))
    return [o / SR for o in offset], total / SR


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    ap.add_argument("--spec", required=True, help="arc-spec JSON path")
    ap.add_argument("--overlays", default=None, help="overlay-spec JSON path")
    ap.add_argument("--output", required=True)
    ap.add_argument("--liner-notes", action="store_true",
                    help="emit the mix's arc_note and each join's note as prose "
                         "alongside the times — a reading to accompany the audio, "
                         "for a sleeve, a distribution page, or a screen at a party")
    args = ap.parse_args()

    proj = ROOT / "projects" / args.project
    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    used = proj / spec.get("tracks_dir", "tracks/used")
    adir = proj / "analysis"

    starts, total = compute_offsets(spec, adir)

    lines = [f"# {args.project} — Tracklist", "",
              f"Total: {mmss(total)} · generated by `tracklist.py` "
              f"(spec: `{Path(args.spec).name}`"
              + (f", overlays: `{Path(args.overlays).name}`" if args.overlays else "")
              + "). **Regenerate after any change to the track order, joins or layers.**",
              "", "## Main chain", "",
              "| # | Start | Artist | Title | Label | Album |",
              "|---|------|---|---|---|---|"]
    for i, ts in enumerate(spec["tracks"]):
        tags = read_tags(used / ts["file"])
        lines.append(f"|{i+1}|{mmss(starts[i])}|{tags['artist'] or ''}|"
                      f"{tags['title'] or ''}|{tags['label'] or ''}|{tags['album'] or ''}|")

    if args.overlays:
        ov = json.loads(Path(args.overlays).read_text(encoding="utf-8"))
        beds = ov.get("beds", [])
        overlays_dir = proj / "tracks" / "used" / "overlays"
        if beds:
            lines += ["", "## Layers (overlays)", "",
                      "| Span | Artist | Title | Label | gain |",
                      "|------|---|---|---|---|"]
            for bed in sorted(beds, key=lambda b: b.get("start_s", 0)):
                p = overlays_dir / bed["track"]
                if not p.exists():
                    p = proj / "tracks" / "used" / bed["track"]
                if not p.exists():
                    p = proj / "tracks" / "considering" / bed["track"]
                tags = read_tags(p)
                span = f"{mmss(bed.get('start_s', 0))}–{mmss(bed.get('end_s', 0))}"
                gain = bed.get("gain_db")
                gain_s = f"{gain:+.1f}dB" if gain is not None else ""
                lines.append(f"|{span}|{tags['artist'] or ''}|{tags['title'] or ''}|"
                              f"{tags['label'] or ''}|{gain_s}|")

    out_path = Path(args.output)
    if args.liner_notes:
        # The rationale is already written per transition and once for the mix; this
        # only arranges it for reading. Nothing is invented here, so a note that is
        # missing or stale shows up as such rather than being papered over.
        lines += ["", "## About this design", ""]
        arc = spec.get("arc_note")
        lines += [arc if arc else
                  "_No arc_note. The rationale for the mix as a whole belongs in the arc-spec's "
                  "`arc_note` (see docs/beatmatch.md)._", ""]
        lines += ["## Join by join", ""]
        tr = spec.get("transitions", [])
        for i, r in enumerate(tr):
            a = Path(spec["tracks"][i]["file"]).stem
            b = Path(spec["tracks"][i + 1]["file"]).stem
            lines += [f"**{mmss(starts[i + 1])} — {a} → {b}**", ""]
            note = r.get("note")
            # The heading already names the pair; a note that opens by repeating it
            # reads as a report rather than prose, so drop that prefix for display
            # only. The stored note keeps it, because there it is what makes the
            # note legible on its own in the JSON.
            if note:
                for sep in (". ", " — "):
                    head, _, rest = note.partition(sep)
                    if "→" in head and rest and len(head) < 120:
                        note = rest
                        break
            lines += [note if note else
                      "_No note. Every join needs a stated reason "
                      "(see docs/beatmatch.md)._", ""]
        missing = sum(1 for r in tr if not r.get("note"))
        if missing or not arc:
            lines += [f"> Missing: arc_note {'absent' if not arc else 'present'}, "
                      f"{missing}/{len(tr)} joins without a note", ""]

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"-> {out_path} ({mmss(total)}, {len(spec['tracks'])} tracks, "
          f"{len(ov.get('beds', [])) if args.overlays else 0} beds)")


if __name__ == "__main__":
    main()
