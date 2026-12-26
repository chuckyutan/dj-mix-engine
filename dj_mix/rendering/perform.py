"""Live-set gestures for ordinary joins: tempo by varispeed, taking the low end out
and putting it back, and handing the low end over in five slow slices.

Same DSP as dj_mix/liveset/engine.py (linear-phase splits, 4x oversampled varispeed), but
applied to whole placed tracks, so assemble_beatmatch.py can use them without a mix
having to be rebuilt from parts. Everything here is deterministic: no rubberband.
"""
from __future__ import annotations

import numpy as np
import soxr
from scipy.signal import firwin

from ..liveset.engine import _BAND_FIR, _FIR, EDGES, XO, _fir


def varispeed_to_grid(y, grid_s, master_s, sr):
    """Like timewarp_to_grid, but speed and pitch move together (a record, not a stretch).

    Keeps transients and the low end intact, at the price of pitch: 1 % is 0.17 semitone.
    Returns (audio, first downbeat inside it in s, largest speed deviation)."""
    g = np.asarray(grid_s, float)
    m = np.asarray(master_s, float) - master_s[0]
    r0, rl = (m[1] - m[0]) / (g[1] - g[0]), (m[-1] - m[-2]) / (g[-1] - g[-2])
    out = m + g[0] * r0
    n_out = int(round((out[-1] + (len(y) / sr - g[-1]) * rl) * sr))
    xs = np.concatenate([[0.0], out, [n_out / sr]])
    ys = np.concatenate([[0.0], g, [len(y) / sr]])
    keep = np.concatenate([[True], np.diff(xs) > 1e-9])
    xs, ys = xs[keep], ys[keep]
    dev = float(np.abs(np.diff(g) / np.diff(m) - 1).max())
    res = np.empty((n_out, 2), np.float32)
    for i in range(0, n_out, sr * 4):
        p = np.interp(np.arange(i, min(i + sr * 4, n_out)) / sr, xs, ys) * sr
        a, e = int(p[0]) - 2048, int(p[-1]) + 2048
        x = y[max(a, 0):min(e, len(y))]
        x = np.pad(x, ((max(-a, 0), max(e - len(y), 0)), (0, 0)))
        z = soxr.resample(x, sr, sr * 4, quality="HQ")
        q = np.clip((p - a) * 4, 1, len(z) - 3)
        j = q.astype(np.int64)
        f = (q - j)[:, None]
        w, v0, v1, u = z[j - 1], z[j], z[j + 1], z[j + 2]
        res[i:i + len(p)] = v0 + .5 * f * (v1 - w + f * (2 * w - 5 * v0 + 4 * v1 - u
                                                        + f * (3 * (v0 - v1) + u - w)))
    return res, float(out[0]), dev


def take_low_out(y, a, b, out_n, in_n, sr, hz=XO):
    """Remove everything below `hz` between samples a and b, in place.

    The low leaves over out_n samples starting at a and is fully back exactly at b
    (in_n before it); 0 means at once, with 6 ms against clicks. Mids and highs are
    untouched: only the low band is subtracted."""
    k = int(.006 * sr)
    out_n, in_n = max(out_n, k), max(in_n, k)
    h = _FIR if hz == XO else firwin(8191, hz, fs=sr)
    pad = len(h)
    s, e = max(0, a - k - pad), min(len(y), b + pad)
    c, d = max(0, s - pad), min(len(y), e + pad)
    low = _fir(y[c:d], h)[s - c:e - c]
    t = np.arange(s, e)
    g = np.interp(t, [a - k, a - k + out_n, b - k - in_n, b - k], [1, 0, 0, 1])
    if max(out_n, in_n) > k:
        g = g ** 2
    y[s:e] -= (low * (1 - g)[:, None]).astype(np.float32)


def ladder(low, start_n, span_n, each_n, rising):
    """Hand a low band over in five slices, the top one first and the sub last."""
    t = np.arange(len(low))
    parts = [_fir(low, f) for f in _BAND_FIR] + [low]
    out = np.zeros_like(low)
    k = len(EDGES)
    for i in range(k + 1):
        band = parts[0] if i == 0 else parts[i] - parts[i - 1]
        at = start_n + (k - i) * (span_n - each_n) / k
        x = np.clip((t - at) / max(each_n, 1), 0, 1) * np.pi / 2
        out += band * (np.sin(x) if rising else np.cos(x))[:, None].astype(np.float32)
    return out
