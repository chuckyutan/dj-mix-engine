"""Find material for highlights and bridges. Harmonic clashes are measured exactly as in dj_mix.mix.harmonic_clash."""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

from .. import gate
from ..mix import harmonic_clash
from .engine import PAD, SR
from .survey import NAMES, levels, stem_quality, track_map


def tonal_bars(y, n):
    """Tonal features per bar, with audio y (no PAD) split into n equal bars"""
    d = len(y) / n / SR
    with tempfile.NamedTemporaryFile(suffix=".wav") as f:
        sf.write(f.name, y, SR, subtype="FLOAT")
        return harmonic_clash.side_bars(Path(f.name), [(i * d, (i + 1) * d) for i in range(n)])


def pair(A, B):
    r = harmonic_clash.combine(A, B)
    return dict(cls=r["cls"], clash=r["clash_median"] or 0.0, both=len(r["both_tonal_bars"]), bad=len(r["clash_bars"]))


WORD = {"no_clash": "no risk of a pitch clash", "compatible_tonal": "both tonal, compatible", "clashing": "clashes"}


def clashes(s):
    """For each pair of upper layers heard together, measure the clash over the middle 8 bars of the overlap."""
    gate.enter()
    out, cache = [], {}
    L = s.spec["layers"]
    env = lambda c, b: np.interp(b - c["at"], *zip(*c.get("env", [[0, 0], [1, 0]])))
    for i, a in enumerate(L):
        for b in L[i + 1:]:
            if a["src"] == b["src"]:
                continue
            both = [x for x in range(int(max(a["at"], b["at"])), int(min(a["at"] + a["len"], b["at"] + b["len"])) - 7)
                    if min(env(a, x + 4), env(b, x + 4)) > -14]
            if not both:
                continue
            x = max(both, key=lambda q: min(env(a, q + 4), env(b, q + 4)) - abs(q - both[len(both) // 2]) * 1e-3)
            T = []
            for c in (a, b):
                key = (c["name"], x)
                if key not in cache:
                    c2 = {k: v for k, v in c.items() if k not in ("env", "echo", "verb", "loop", "lp", "hp")}
                    off = x - c["at"]
                    if c.get("loop"):
                        off %= c["loop"]
                        off = min(off, max(0, c["loop"] - 8))
                    kinds = [q["kind"] for q in c.get("play", [])]
                    if "freeze" in kinds:            # every bar plays the same stretched instant
                        off = 0
                    elif "half" in kinds:
                        off //= 2
                    cache[key] = tonal_bars(s.clip(dict(c2, bar=c["bar"] + off, at=x, len=8)), 8)
                T.append(cache[key])
            out.append((x, a["name"], b["name"], pair(*T)))
    return out


def candidates(s, k):
    """8-bar candidates from track k: raw excerpts (stretches without low end) and the other stem."""
    d = track_map(s, k)
    R = np.array(d["levels"])
    c = [("full", a) for r in d["beatless"] for a in range(-(-r[0] // 8) * 8, r[1] - 7, 8)] or \
        [("full", r[0]) for r in d["beatless"] if r[1] - r[0] >= 8]
    c = [(p, a) for p, a in c if R[3, a:a + 8].mean() > -45]
    q = stem_quality(s, k)
    if q and not q["verdict"].startswith("unusable"):
        # Three spots, well apart, where the mids are loud and moving
        n = d["bars"]
        a = np.arange(0, n - 7, 8)
        sc = np.array([R[2:5, x:x + 8].mean() + .5 * R[3, x:x + 8].std() for x in a])
        got = []
        for i in np.argsort(-sc):
            if all(abs(a[i] - g) >= 24 for g in got):
                got.append(int(a[i]))
            if len(got) == 3:
                break
        c += [("other", x) for x in got]
    return c


def ideas(s, at, only=None, top=8):
    """List material that can be added to what is playing in the 8 bars from mix bar at."""
    with tempfile.NamedTemporaryFile(suffix=".f32") as f:
        n = s.render(f.name, (at, at + 8))
        now = np.fromfile(f.name, np.float32).reshape(n, 2)
    st = np.linspace(0, n, 9).astype(int)
    lv = lambda y: levels(y.mean(1), st[:-1], np.diff(st)).mean(1)
    base, T = lv(now), tonal_bars(now, 8)
    playing = {c["src"] for c in s.spec["layers"] if c["at"] < at + 8 and c["at"] + c["len"] > at}
    rows = []
    for k in only or s.spec["tracks"]:
        mix_bar = float(s.sec(at + 1) - s.sec(at))
        r = s.grids[k][1] / mix_bar - 1
        if abs(r) > .04:
            continue
        for part, bar in candidates(s, k):
            y = s.fetch(k, part, bar, 8, at)[PAD:PAD + n]
            C = tonal_bars(y, 8)
            p = pair(T, C)
            v = lv(y)
            tone = float(np.mean([harmonic_clash.tonal_of(x) for x in C]))
            # Bands from low-mid to high where it can sit in front of the current sound (levels matched on the mids)
            v = v + (base[3] - v[3])
            room = [NAMES[i] for i in range(2, 5) if v[i] >= base[i] - 1]
            rows.append(dict(src=k, part=part, bar=bar, tone=round(tone, 2), playing=k in playing,
                             cls=p["cls"], clash=round(p["clash"], 3), speed=round(100 * r, 1), room=room))
    rows.sort(key=lambda r: (r["cls"] == "clashing", r["playing"], -r["tone"]))
    return rows[:top]
