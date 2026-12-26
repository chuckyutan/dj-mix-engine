"""Full-precision replacement for pyrubberband's timemap_stretch.

Why this exists: `pyrubberband.pyrb.__rubberband` hands audio to the rubberband
CLI through a temporary `.wav`, written with `sf.write(infile, y, sr)` and no
subtype — and soundfile's default subtype for WAV is PCM_16. So every warped
track in every mix was quantised to 16 bits on the way in and on the way out,
regardless of whether the source was 24-bit. This module does the same job with
32-bit float temp files, so the warp path keeps the precision the sources have.

It is a deliberate re-implementation rather than a patch of the installed
package: monkeypatching soundfile inside a third-party module would break
silently on upgrade, and the whole call is fifteen lines.

Nondeterminism note (unchanged by this module): the rubberband CLI defaults to
its R2 engine, which is multi-threaded, and two identical runs measurably differ
(isolated spikes to about -3.9 dBFS across ~0.03% of samples). Nothing here fixes
that; the warp cache is what makes renders reproducible.
"""
from __future__ import annotations

import os
import subprocess
import tempfile

import numpy as np
import soundfile as sf

RUBBERBAND = "rubberband"


def _run_rubberband(y: np.ndarray, sr: int, args: dict) -> np.ndarray:
    """Same contract as pyrb.__rubberband, but float32 in and float32 out."""
    assert sr > 0
    fd, infile = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    fd, outfile = tempfile.mkstemp(suffix=".wav")
    os.close(fd)
    try:
        # FLOAT (32-bit IEEE) rather than libsndfile's PCM_16 WAV default. This
        # single word is the entire point of the module.
        sf.write(infile, y, sr, subtype="FLOAT")
        argv = [RUBBERBAND, "-q"]
        for key, value in args.items():
            argv.append(str(key))
            if str(value).strip():
                argv.append(str(value))
        argv += [infile, outfile]
        subprocess.run(argv, check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        out, _ = sf.read(outfile, always_2d=True, dtype="float32")
        return np.squeeze(out) if y.ndim == 1 else out
    except FileNotFoundError as exc:
        raise RuntimeError(
            f"could not execute {RUBBERBAND!r} — install it with "
            f"`brew install rubberband`") from exc
    finally:
        for f in (infile, outfile):
            try:
                os.unlink(f)
            except OSError:
                pass


def timemap_stretch(y: np.ndarray, sr: int, time_map, **rbargs) -> np.ndarray:
    """Warp `y` so input sample time_map[i][0] lands at output time_map[i][1].

    Same validation and semantics as pyrubberband's version — it is the interface
    assemble_beatmatch.py already builds its timemaps for — just without the
    16-bit round trip.
    """
    time_map = [tuple(t) for t in time_map]
    if any(t[0] < 0 or t[1] < 0 for t in time_map):
        raise ValueError("time_map should be non-negative")
    if any(time_map[i][0] > time_map[i + 1][0] or time_map[i][1] > time_map[i + 1][1]
           for i in range(len(time_map) - 1)):
        raise ValueError("time_map is not monotonic")
    if time_map[-1][0] != len(y):
        raise ValueError("time_map[-1] should correspond to the last sample")

    rbargs.setdefault("--time", time_map[-1][1] * 1.0 / time_map[-1][0])
    tf = tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False)
    try:
        for a, b in time_map:
            tf.write(f"{a} {b}\n")
        tf.close()
        rbargs.setdefault("--timemap", tf.name)
        return _run_rubberband(y, sr, rbargs)
    finally:
        os.unlink(tf.name)
