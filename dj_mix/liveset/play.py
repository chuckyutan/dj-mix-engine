"""Manipulate cleanly separated sounds. Put [{"kind": ...}, ...] in a clip's "play"; effects apply in the order written.

  reverse  {"every": 4, "bars": 1}         reverse the last bars bars of every every bars (sucks into the next downbeat). every==bars reverses everything
  chop     {"bars": 2, "steps": 8, "order": [0,1,-1,3,...]}  cut each bar into steps slices and reorder them. -1 is a rest
  gate     {"steps": "x..x..x.", "rel": .7, "floor": -60}    open and close each bar in this pattern. rel is the sounding fraction of a step
  freeze   {"bar": 0, "beats": 2, "seed": 1}  stretch one instant of the clip into a motionless haze
  half     {}                                 half speed (one octave down), still on the grid
All randomness is seeded, so the result is the same every time.
"""
from __future__ import annotations

import numpy as np
import soxr

SR = 44100
KINDS = {"reverse", "chop", "gate", "freeze", "half"}
_X = int(.004 * SR)


def _window(n, x=_X):
    x = min(x, n // 2)
    w = np.ones(n, np.float32)
    w[:x] = np.sin(np.linspace(0, np.pi / 2, x))
    w[n - x:] = w[:x][::-1]
    return w[:, None]


def reverse(y, edge, L, every=4, bars=1):
    out = y.copy()
    for b in range(int(every), int(L) + 1, int(every)):
        a, e = edge(b - bars), edge(b)
        w = _window(e - a)
        out[a:e] = y[a:e][::-1] * w + y[a:e] * np.sqrt(np.maximum(0, 1 - w * w))    # blend into the original at the joins
    return out


def chop(y, edge, L, order, bars=2, steps=8):
    out, n = np.zeros_like(y), int(bars * steps)
    if len(order) != n:
        raise ValueError(f"chop: order needs {n} entries (got {len(order)})")
    for b in range(0, int(L), int(bars)):
        for i, j in enumerate(order):
            a, e = edge(b + i / steps), edge(b + (i + 1) / steps)
            s = edge(b + j / steps)
            if j < 0 or a >= len(y):
                continue
            m = min(e - a, len(y) - s, len(y) - a)
            if m > 0:
                out[a:a + m] = y[s:s + m] * _window(m)
    return out


def gate(y, edge, L, steps, rel=.7, floor=-60):
    g, n = np.full(len(y), 10 ** (floor / 20), np.float32), len(steps)
    for i in range(int(L * n)):
        if steps[i % n] == "x":
            a, e = edge(i / n), min(edge((i + rel) / n), len(y))
            if e > a:
                g[a:e] = np.maximum(g[a:e], _window(e - a)[:, 0])
    return y * g[:, None]


def freeze(y, edge, L, bar=0, beats=2, seed=1):
    s = y[edge(bar):edge(bar + beats / 4)]
    n = 1 << 15                                       # window of about 0.74s: hits vanish and only the chord remains
    if len(s) < n:
        s = np.pad(s, ((0, n - len(s)), (0, 0)), mode="wrap")
    w = np.hanning(n)[:, None]
    at = np.linspace(0, len(s) - n, 8).astype(int)
    M = np.sqrt(np.mean([np.abs(np.fft.rfft(s[a:a + n] * w, axis=0)) ** 2 for a in at], 0))
    rng, hop = np.random.default_rng(seed), n // 4
    out = np.zeros((len(y) + 2 * n, 2))
    for a in range(0, len(y) + n, hop):
        ph = rng.uniform(0, 2 * np.pi, (len(M), 1)) + rng.uniform(-.6, .6, (len(M), 2))   # offset left and right slightly for width
        out[a:a + n] += np.fft.irfft(M * np.exp(1j * ph), n, axis=0) * w
    out = out[n:n + len(y)]
    r = np.sqrt(np.mean(s ** 2)) / (np.sqrt(np.mean(out ** 2)) + 1e-12)
    return (out * r).astype(np.float32)


def half(y, edge, L):
    if abs(edge(L / 2) * 2 / edge(L) - 1) > .002:
        raise ValueError("half cannot be used where the tempo moves")
    z = soxr.resample(y[:len(y) // 2 + 4096], SR, SR * 2, quality="VHQ")[:len(y)]
    return np.pad(z, ((0, len(y) - len(z)), (0, 0)))


def apply(y, plays, edge, L):
    """edge(bar) = sample position from the clip start"""
    for p in plays:
        p = dict(p)
        k = p.pop("kind")
        if k not in KINDS:
            raise ValueError(f"unsupported play kind {k!r}; choose from {sorted(KINDS)}")
        y = globals()[k](y, edge, L, **p)
    return y
