"""Content-hash cache for the expensive step in beat-warped rendering: the
pyrubberband `timemap_stretch` call. Used by both assemble_beatmatch.py (main
track warps) and render_overlays.py (beat_lock bed warps).

Design note (why hashing the RELATIVE target grid is enough, no manual
dependency tracking needed): a track's warp only depends on the *shape* of its
own local bar-duration curve (the target grid, expressed relative to its own
first bar). Changing an earlier transition's xfade_bars/bass_swap/etc. shifts
every downstream track's absolute bar index and output time, but the master
BPM curve is piecewise-linear in bar index — a uniform index shift does not
change the interpolated curve's *shape* under a fixed offset, so a track's own
relative bar-duration sequence is unchanged unless the edit actually alters the
curve near that track (a nearby anchor moves, or the track's own bar count
changes because of its own entry/exit trim). Hashing (source audio identity +
trim params + the relative target grid array) therefore invalidates exactly
the tracks that need it and nothing else — no separate "dependency" logic.
"""
from __future__ import annotations

import hashlib
import os
import threading
from pathlib import Path

import numpy as np
import soundfile as sf


def _hash_bytes(*parts: bytes) -> str:
    h = hashlib.sha1()
    for p in parts:
        h.update(p)
        h.update(b"|")
    return h.hexdigest()[:24]


# Bumped whenever the STORED AUDIO's meaning changes, so old entries can never be
# mistaken for current ones. v2: cache holds PCM_24 of a full-float rubberband warp
# (v1 was PCM_16 of a warp that had itself been through a PCM_16 temp file).
CACHE_FORMAT = "v2"


def warp_cache_key(*, source_path: Path, sr: int, extra: str,
                    target_grid_rel: np.ndarray,
                    source_grid: np.ndarray | None = None) -> str:
    """Cache key for a single warped-audio result.

    `extra` should fold in everything else that changes the INPUT audio or the
    warp itself but isn't captured by the grid array: entry/exit trim bars,
    loudness-normalization params, gain, etc. `target_grid_rel` must already be
    relative to its own first element (caller's responsibility) so upstream
    absolute-offset shifts don't spuriously invalidate the cache.
    """
    st = source_path.stat()
    src_id = f"{source_path.resolve()}|{st.st_mtime_ns}|{st.st_size}|sr={sr}".encode()
    grid_bytes = np.round(np.asarray(target_grid_rel, dtype=np.float64), 6).tobytes()
    # The SOURCE grid (built from the analysis JSON) sets the timemap's input
    # positions, so it changes the warp — but it used to be absent from the key.
    # Only a change in downbeat COUNT was caught, incidentally, via the target
    # array's length; a re-analysis that shifted phase or bar length while keeping
    # the count would silently reuse a stale warp.
    src_grid_bytes = (np.round(np.asarray(source_grid, dtype=np.float64), 6).tobytes()
                      if source_grid is not None else b"")
    return _hash_bytes(CACHE_FORMAT.encode(), src_id, extra.encode(),
                       grid_bytes, src_grid_bytes)


def load_cached_warp(cache_dir: Path, key: str) -> np.ndarray | None:
    p = cache_dir / f"{key}.flac"
    if not p.exists():
        return None
    try:
        y, _ = sf.read(str(p), dtype="float32", always_2d=True)
        return y
    except Exception:
        return None


def save_cached_warp(cache_dir: Path, key: str, audio: np.ndarray, sr: int) -> None:
    # The temp name must be unique per WRITER, not just per key: two renders that
    # miss the same key at the same moment would otherwise write into one file and
    # then rename it out from under each other, leaving a corrupted entry that every
    # later run happily reuses. os.replace is atomic, so a per-process temp makes
    # concurrent misses harmless (last writer wins, both files are complete).
    cache_dir.mkdir(parents=True, exist_ok=True)
    tmp = cache_dir / f"{key}.{os.getpid()}.{threading.get_ident()}.tmp.flac"
    try:
        # PCM_24, not libsndfile's PCM_16 default: the warp is float32 now, and
        # storing it at 16 bits would throw that away again on the very next hit.
        sf.write(str(tmp), audio, sr, format="FLAC", subtype="PCM_24")
        tmp.replace(cache_dir / f"{key}.flac")
    finally:
        tmp.unlink(missing_ok=True)
