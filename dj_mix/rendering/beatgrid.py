"""Shared master-beat-grid utilities: build a mix's master downbeat timeline from
an arc-spec + analysis JSONs, and warp arbitrary audio onto it.

Canonical home for the technique introduced in assemble_beatmatch.py (per-track
regular downbeat grid + rubberband timemap warp onto a shared master grid). Both
the main-track assembler and the overlay renderer (for beat-locked overlay beds)
use these so the warp math lives in exactly one place.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import rubberband_io as rb_io


def regular_grid(analysis: dict) -> np.ndarray:
    """Robust per-track downbeat grid (seconds): phase from the first detected
    downbeat, spacing from the median bar length — immune to per-downbeat
    detection jitter."""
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


def timewarp_to_grid(y: np.ndarray, sr: int, grid_s: np.ndarray, master_s: np.ndarray):
    """Warp track `y` so its bar grid `grid_s` lands on master downbeats `master_s`
    (same length). Intro before the first downbeat and outro after the last are
    stretched at the adjacent bar's ratio. Returns (warped_audio, out_first_db_s)
    where out_first_db_s is the first downbeat's time within the warped buffer."""
    n_in = len(y)
    g = grid_s * sr
    m = master_s - master_s[0]
    r0 = (m[1] - m[0]) / (grid_s[1] - grid_s[0])
    rl = (m[-1] - m[-2]) / (grid_s[-1] - grid_s[-2])
    out_db = m + (grid_s[0] * r0)
    out_first = float(out_db[0])
    pts = [(0, 0)]
    for j in range(len(g)):
        pts.append((int(round(g[j])), int(round(out_db[j] * sr))))
    tail_in = n_in
    tail_out = out_db[-1] * sr + (n_in - g[-1]) * rl
    pts.append((int(tail_in), int(round(tail_out))))
    clean = []
    for ix, ox in pts:
        ix = min(max(ix, 0), n_in)
        if clean and ix <= clean[-1][0]:
            continue
        if clean and ox <= clean[-1][1]:
            ox = clean[-1][1] + 1
        clean.append((ix, ox))
    warped = rb_io.timemap_stretch(y, sr, clean).astype(np.float32)
    return warped, out_first


def _build_timeline(spec: dict, analysis_dir: Path) -> dict:
    """Analysis-only reconstruction of assemble_beatmatch.py's full per-track
    placement timeline (no audio decoding — duration/grid come from the analysis
    JSON). Returns everything needed to answer "what are this track's absolute
    downbeat times in the rendered mix", for EITHER a beatmatched track (shares
    the master grid) or a blend/native track (plays at its own native tempo)."""
    tracks = spec["tracks"]
    trans = spec["transitions"]
    n = len(tracks)
    bm = spec.get("beatmatch", {})
    bpb = int(bm.get("beats_per_bar", 4))
    default_xbars = int(bm.get("xfade_bars", 16))
    anchors = sorted(bm.get("tempo_anchors", []), key=lambda a: a["track"])

    modes = [t.get("mode", "blend") for t in trans]
    is_bm = [False] * n
    for i, mode in enumerate(modes):
        if mode == "beatmatch":
            is_bm[i] = is_bm[i + 1] = True

    ana = [json.loads((analysis_dir / (Path(t["file"]).stem + ".json")).read_text())
           for t in tracks]
    grids = [regular_grid(a) for a in ana]
    dur = [a["duration_s"] for a in ana]

    for i in range(n):
        b_entry = int(trans[i - 1].get("b_entry_bar", 0)) if i > 0 else 0
        if b_entry > 0 and b_entry < len(grids[i]) - 1:
            cut = grids[i][b_entry]
            dur[i] -= cut
            grids[i] = grids[i][b_entry:] - grids[i][b_entry]
        a_trim = int(trans[i].get("a_trim_bar", 0)) if i < n - 1 else 0
        if a_trim > 0 and a_trim < len(grids[i]) - 1:
            dur[i] = grids[i][a_trim]
            grids[i] = grids[i][:a_trim + 1]

    bm_idx = [i for i in range(n) if is_bm[i]]
    start_bar, master = {}, np.array([])
    if bm_idx:
        b = 0
        for k, i in enumerate(bm_idx):
            start_bar[i] = b
            bars_i = len(grids[i]) - 1
            if k < len(bm_idx) - 1:
                xb = int(trans[i].get("xfade_bars", default_xbars))
                xb += int(trans[i].get("b_pretease_bars", 0))
                xb = min(xb, bars_i - 1)
                b += bars_i - xb
        total_bars = b + (len(grids[bm_idx[-1]]) - 1) + 1
        ax = [start_bar[a["track"] - 1] for a in anchors] if anchors else [0]
        ay = [float(a["bpm"]) for a in anchors] if anchors else [128.0]
        bars = np.arange(total_bars + 2)
        bpm_curve = np.interp(bars, ax, ay)
        master = np.concatenate([[0.0], np.cumsum(bpb * 60.0 / bpm_curve)])

    # per-track absolute offset (output seconds), matching assemble_beatmatch.py
    offset = [0.0] * n
    cur, base_time = 0.0, None
    for i in range(n):
        if is_bm[i]:
            sb = start_bar[i]
            g = grids[i]
            m = master[sb:sb + len(g)] - master[sb]
            r0 = (m[1] - m[0]) / (g[1] - g[0])
            out_first = g[0] * r0
            if base_time is None:
                base_time = cur
            offset[i] = base_time + master[sb] - out_first
            cur = offset[i] + (m[-1] + (dur[i] - g[-1]) *
                              ((m[-1] - m[-2]) / (g[-1] - g[-2])))
        else:
            offset[i] = cur
            if i < n - 1:
                xf = float(trans[i].get("xfade_s", 24))
                cur += max(dur[i] - xf, 0.0)

    # Mirrors the same fix in assemble_beatmatch.py: the first beatmatched
    # track's own lead-in (out_first) can exceed base_time, producing a
    # negative offset when a spec opens directly on a beatmatch track (no
    # blend intro) - shift everything, including base_time and master, so
    # the earliest offset lands at 0. Keeps this function's numbers in sync
    # with what assemble_beatmatch.py actually renders.
    min_offset = min(offset)
    if min_offset < 0:
        offset = [o - min_offset for o in offset]
        base_time = (base_time or 0.0) - min_offset

    return {"tracks": tracks, "grids": grids, "offset": offset, "is_bm": is_bm,
            "master": master, "base_time": base_time or 0.0, "start_bar": start_bar}


def compute_master_abs_downbeats(spec: dict, analysis_dir: Path) -> np.ndarray:
    """The FULL mix's shared master-grid downbeat times (absolute output seconds).
    Every beatmatched track shares this one grid, so any overlay wanting to
    beat-lock onto the beatmatched body just needs this array — it does not need
    to know which specific main track is sounding at a given moment."""
    tl = _build_timeline(spec, analysis_dir)
    if tl["master"].size == 0:
        return np.array([])
    return tl["base_time"] + tl["master"]


def compute_morph_abs_downbeats(spec: dict, analysis_dir: Path, host_a: str, host_b: str,
                                start_s: float, end_s: float,
                                beats_per_bar: int = 4) -> np.ndarray:
    """Absolute downbeat times (output seconds) for a bed that should tempo-morph
    from track `host_a`'s native tempo to track `host_b`'s native tempo across
    [start_s, end_s] — e.g. an overlay spanning a blend-zone crossfade where A and
    B play at different native BPMs, so a bed locked to A alone would feel wrong
    once B has taken over. Phase-anchors to A's real downbeat nearest start_s,
    then ramps bar duration linearly (in BPM) from A's to B's tempo, so it lands
    at B's tempo by end_s (a plain `beat_lock` to B afterward continues in phase,
    since bar duration matches B's own grid by construction at the ramp's end)."""
    tl = _build_timeline(spec, analysis_dir)
    idx_a = next(i for i, t in enumerate(tl["tracks"]) if t["file"] == host_a)
    idx_b = next(i for i, t in enumerate(tl["tracks"]) if t["file"] == host_b)
    grid_a, grid_b = tl["grids"][idx_a], tl["grids"][idx_b]
    abs_a = tl["offset"][idx_a] + grid_a
    bar_a = float(np.median(np.diff(grid_a)))
    bar_b = float(np.median(np.diff(grid_b)))
    bpm_a = beats_per_bar * 60.0 / bar_a
    bpm_b = beats_per_bar * 60.0 / bar_b

    i0 = int(np.searchsorted(abs_a, start_s))
    t = float(abs_a[min(i0, len(abs_a) - 1)])
    downbeats = [t]
    avg_bar_s = (60.0 * beats_per_bar / bpm_a + 60.0 * beats_per_bar / bpm_b) / 2.0
    approx_bars = max(int(np.ceil((end_s - t) / avg_bar_s)), 1)
    for k in range(1, approx_bars * 4):        # generous cap against edge cases
        frac = min(k / approx_bars, 1.0)
        bpm_k = bpm_a + (bpm_b - bpm_a) * frac
        t += beats_per_bar * 60.0 / bpm_k
        downbeats.append(t)
        if t >= end_s:
            break
    return np.array(downbeats)


def compute_track_abs_downbeats(spec: dict, analysis_dir: Path, host_file: str) -> np.ndarray:
    """Absolute downbeat times (output seconds) for ONE specific track — its own
    native grid if it plays at native tempo (blend join), or the shared master
    grid if it's part of the beatmatched body. Use this to beat-lock an overlay
    onto a track that sits BEFORE the beatmatched grid even starts (e.g. a slow
    blend-zone track), where `compute_master_abs_downbeats` has nothing to offer."""
    tl = _build_timeline(spec, analysis_dir)
    idx = next(i for i, t in enumerate(tl["tracks"]) if t["file"] == host_file)
    if tl["is_bm"][idx]:
        return tl["base_time"] + tl["master"]
    return tl["offset"][idx] + tl["grids"][idx]
