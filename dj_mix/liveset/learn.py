"""Measure how live recordings are built. Every recording is measured the same way and stored as a reference in data/liveset_references.json.

This measures the use of time, not taste in sound: how often the low end drops out, whether the same low end returns,
how many bars mid and high material stays alive, and when the tempo moves. Only for music with a clear beat in the low end.
"""
from __future__ import annotations

import json
import subprocess

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import butter, sosfilt

from ..paths import DATA

DB = DATA / "liveset_references.json"
R_, H = 22050, 110
FR = R_ / H
BANDS = [(30, 100), (100, 250), (250, 800), (800, 2500), (2500, 6000), (6000, 10500)]
LAYER = {"低": [0, 1], "中": [2, 3], "高": [4, 5]}     # low, mid, high; these keys are stored in the JSON file, so keep them


def _envelopes(files):
    """Level per band (about 200 per second). Reads one file at a time, 30 seconds at a time"""
    out, cuts = [], [0.0]
    for f in files:
        p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(f), "-ac", "1", "-ar", str(R_), "-f", "f32le", "-"], stdout=subprocess.PIPE)
        sos = [butter(3, b, "band", fs=R_, output="sos") for b in BANDS]
        zi = [np.zeros((len(q), 2)) for q in sos]
        n = 0
        while True:
            buf = p.stdout.read(4 * H * 6000)
            y = np.frombuffer(buf[:len(buf) // 4 // H * H * 4], np.float32)
            if not len(y):
                break
            e = []
            for i, q in enumerate(sos):
                z, zi[i] = sosfilt(q, y, zi=zi[i])
                e.append((z.reshape(-1, H) ** 2).mean(1))
            out.append(np.array(e))
            n += len(y)
        if p.wait() or not n:
            raise SystemExit(f"cannot read: {f}")
        cuts.append(cuts[-1] + n / R_)
    return np.concatenate(out, 1), cuts


def _beats(E, lo, hi):
    """Beat positions (in frames, not seconds) and tempo. Measured in 20-second windows, choosing a path without sudden jumps"""
    d = lambda x: np.maximum(np.diff(np.sqrt(x), prepend=0), 0)
    on = d(E[0]) + .3 * d(E[1])
    W, hop = int(20 * FR), int(4 * FR)
    if len(on) < 2 * W:
        raise SystemExit("too short (needs at least 40 seconds)")
    win, F = np.hanning(W), np.arange(lo, hi, .05) / 60
    K = [np.exp(-2j * np.pi * h * np.outer(F, np.arange(W) / FR)) * win for h in (1, 2, 4)]
    st = range(0, len(on) - W, hop)
    C = np.array([sum(np.abs(k @ (on[i:i + W] / (on[i:i + W].mean() + 1e-12))) for k in K) for i in st]) / win.sum()
    T = np.array([i + W / 2 for i in st])
    P = np.abs(np.subtract.outer(np.arange(len(F)), np.arange(len(F)))) * .02
    D, bk = C[0].copy(), []
    for c in C[1:]:
        q = D[:, None] - P
        bk.append(q.argmax(0))
        D = q.max(0) + c
    p = [int(D.argmax())]
    for b in bk[::-1]:
        p.append(int(b[p[-1]]))
    bpm = F[p[::-1]] * 60
    x = np.arange(len(on))
    ph = np.cumsum(np.interp(x, T, median_filter(bpm, 5)) / 60) / FR
    a = np.unwrap([np.angle((on[i:i + W] * win * np.exp(-2j * np.pi * ph[i:i + W])).sum()) for i in st]) / (2 * np.pi)
    ph += np.interp(x, T, a)
    return np.interp(np.arange(np.ceil(ph[0]), np.floor(ph[-1])), ph, x), np.interp(x, T, bpm)


def measure(files, bpm=(110, 150)):
    E, cuts = _envelopes(files)
    beats, tempo = _beats(E, *bpm)
    cs = np.concatenate([np.zeros((6, 1)), np.cumsum(E, 1)], 1)
    best = None
    for q in np.arange(-.5, .5, .0625):                  # shift so the kick attack falls in the first 16th
        s = np.clip(np.interp(np.arange(0, (len(beats) - 1) * 4 + 1) / 4 + q, np.arange(len(beats)), beats), 0, E.shape[1]).astype(int)
        g = 10 * np.log10((cs[:, s[1:]] - cs[:, s[:-1]]) / np.maximum(np.diff(s), 1) + 1e-12)
        c = np.median(g[0, 0::4]) - np.median(g[0, 3::4])
        if best is None or c > best[0]:
            best = (c, g)
    kick, G = best
    n = G.shape[1] // 16
    G = G[:, :n * 16].reshape(6, n, 16)
    top = np.percentile(G, 95, axis=(1, 2), keepdims=True)
    G = np.maximum(G, top - 30) - top
    P = 10 ** (G / 10)
    lev = 10 * np.log10(P.mean(2))
    bt = beats[::4][:n] / FR
    mins = bt[-1] / 60
    blk = lambda ix, a, b: 10 * np.log10(P[ix][:, a:b].mean(1)).ravel()
    dist = lambda ix, a, b: float(np.sqrt(((blk(ix, *a) - blk(ix, *b)) ** 2).mean()))
    # Layer life: bars until the 4-bar pattern (16ths x bands) has changed by more than 5dB
    life = {}
    for nm, ix in LAYER.items():
        X = np.array([blk(ix, 4 * i, 4 * i + 4) for i in range(n // 4)])
        v = []
        for i in range(len(X) - 2):
            d = np.sqrt(((X[i + 1:] - X[i]) ** 2).mean(1)) > 5
            w = np.where(d[:-1] & d[1:])[0]
            v.append(4 * (int(w[0]) + 1) if len(w) else 4 * (len(X) - i))
        life[nm] = int(np.median(v))
    # Low-end dropouts
    off = lev[0] < np.median(lev[0]) - 7
    outs, i = [], 0
    while i < n:
        j = i
        while j < n and off[j]:
            j += 1
        if j - i >= 4 and i >= 10 and j <= n - 10:
            a, b = (i - 9, i - 1), (j + 1, j + 9)
            outs.append(dict(t=round(float(bt[i])), bars=j - i, same=dist([0, 1], a, b) < 3.5,
                             tempo=round(float(tempo[int(beats[4 * min(j + 6, n - 1)])] - tempo[int(beats[4 * max(i - 6, 0)])]), 1)))
        i = max(j, i + 1)
    tb = tempo[beats[::4][:n].astype(int)]
    held = float(np.mean([abs(tb[min(i + 16, n - 1)] - tb[max(i - 16, 0)]) < .3 for i in range(n)]))
    return dict(minutes=round(mins, 1), bars=n, bpm=[round(float(np.percentile(tb, q)), 1) for q in (5, 50, 95)],
                tempo_held=round(held, 2), kick_db=round(float(kick), 1), life=life,
                low_outs_per_10min=round(10 * len(outs) / mins, 1),
                low_out_bars=int(np.median([o["bars"] for o in outs])) if outs else 0,
                same_low_returns=round(float(np.mean([o["same"] for o in outs])), 2) if outs else None, outs=outs)


def references():
    return json.loads(DB.read_text()) if DB.exists() else {}


def save(name, r, note):
    if r["kick_db"] < 1.5:
        raise SystemExit(f"not saved: the beat was not tracked clearly (kick contrast {r['kick_db']}dB), so the numbers are unreliable")
    d = references()
    d[name] = dict(note=note, **r)
    DB.write_text(json.dumps(d, ensure_ascii=False, indent=1) + "\n")


def table(rows):
    """Tabulate [(name, result of measure)]"""
    p = lambda v: "-" if v is None else f"{v:.0%}"
    o = ["| | Min | BPM | Tempo held | Low life | Mid life | High life | Low-end drops/10 min | Length | Same low end returns |", "|---|---|---|---|---|---|---|---|---|---|"]
    for k, r in rows:
        L = r["life"]
        o.append(f"| {k} | {r['minutes']:.0f} | {r['bpm'][0]:.0f}-{r['bpm'][2]:.0f} | {p(r['tempo_held'])} | {L['低']} bars | {L['中']} bars | {L['高']} bars | "
                 f"{r['low_outs_per_10min']} | {r['low_out_bars'] or '-'} bars | {p(r['same_low_returns'])} |")
        if r["kick_db"] < 1.5:
            o.append(f"\nWARN: the beat of {k} was not tracked clearly (kick contrast {r['kick_db']}dB). Do not trust these numbers\n")
    return "\n".join(o)
