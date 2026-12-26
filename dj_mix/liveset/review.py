"""Checks before rendering (check) and measurements of the rendered audio (review). Rationale: docs/listening_principles.md."""
from __future__ import annotations

import json
from collections import Counter

import numpy as np
import soundfile as sf

from .engine import MAX_VARISPEED, STEMS
from .survey import NAMES, levels, runs, step, track_map


def _clips(s):
    for o in s.spec["low"]:
        for i, (bar, at, L) in enumerate(o["segments"]):
            yield f"low:{o['src']}#{i}", o["src"], bar, at, L, o.get("part", "low")
    for c in s.spec["layers"]:
        yield c["name"], c["src"], c["bar"], c["at"], c.get("loop") or c["len"], c["part"]


def _low_on(s, b):
    for o in s.spec["low"]:
        for bar, at, L in o["segments"]:
            if at <= b < at + L:
                q = bar + b - at
                if any(r[0] <= q < r[1] for r in track_map(s, o["src"])["low_runs"]):
                    return True
    return False


def _src_low(s, c, b):
    """Whether the source has low end in that bar (non-bass stems always count as possible)"""
    if c["part"] in STEMS and c["part"] != "bass":
        return True
    q = c["bar"] + (b - c["at"]) % (c.get("loop") or 1e9)
    return any(r[0] <= q < r[1] for r in track_map(s, c["src"])["low_runs"])


def check(s):
    """[(severity, message)]. ERROR blocks rendering until fixed."""
    out, heads = [], []
    for name, k, bar, at, L, part in _clips(s):
        ph, b, n = s.grids[k]
        if bar * b + ph < -.25 or bar + L > n + 1.1:
            out.append(("ERROR", f"{name}: source only has bars {-int(ph/b)}-{n}, but {bar}-{bar+L} is used"))
        if part not in ("full", "low", "high") and not s.stem_path(k, "vocals").exists():
            out.append(("ERROR", f"{name}: {k} has no stems (run dj-mix liveset separate)"))
        if (at - bar) % 1:
            out.append(("ERROR", f"{name}: off the beat (at-bar={at-bar:g})"))
        r = s.grids[k][1] / (float(s.sec(at + 1) - s.sec(at)))
        if abs(r - 1) > MAX_VARISPEED:
            out.append(("ERROR", f"{name}: speed changed by {100*(r-1):+.1f}% (limit ±{MAX_VARISPEED*100:g}%)"))
        heads.append((name, (at - bar) % 8, at))
    for k, t in s.spec["tracks"].items():
        if "head_beats" not in t and any(h[0].startswith(f"low:{k}#") for h in heads):
            out.append(("WARN", f"{k}: no head_beats (the downbeat may be 1-3 beats off). Run dj-mix liveset heads"))
        g = json.loads(s.analysis_path(k).read_text()).get("grid_fit")
        if not g:
            out.append(("WARN", f"{k}: dj-mix grid-refit has not been run (tempo and beat positions may be inaccurate)"))
        elif g.get("no_grid") or (g.get("local_err_max_ms") or 0) > 20:
            out.append(("WARN", f"{k}: beats drift by up to {g.get('local_err_max_ms')}ms. Kicks will slip apart in long overlaps"))
    # Compare phrase starts among clips close in time
    for name, h, at in heads:
        near = Counter(x[1] for x in heads if abs(x[2] - at) <= 96)
        top, c = near.most_common(1)[0]
        if h != top and c > 1:
            out.append(("WARN", f"{name}: phrase start is {(h-top)%8:g} bars off from its neighbours"))
    sw, lows = s.swaps(), s.spec["low"]
    for i, x in enumerate(sw):
        for o, w in ((lows[i], "outgoing"), (lows[i + 1], "incoming")):
            cov = np.zeros(int(x["span"]), bool)
            d = track_map(s, o["src"])
            for bar, at, L in o["segments"]:
                for b in range(int(x["span"])):
                    q = x["at"] + b - at
                    if 0 <= q < L and any(r[0] <= bar + q < r[1] for r in d["low_runs"]):
                        cov[b] = True
            gap = runs(~cov)
            if any(e - a > 1 for a, e in gap):
                out.append(("WARN", f"low-end handover {x['at']}-: {w} {o['src']} has bars without low end {[(int(x['at']+a), int(x['at']+e)) for a, e in gap]}"))
        if i and x["at"] - (sw[i - 1]["at"] + sw[i - 1]["span"]) < 32:
            out.append(("WARN", f"low-end handover {x['at']}: less than 32 bars after the previous one ended"))
        if x["span"] < 24 and not any(o['at'] <= x['at'] and o['at'] + o['len'] >= x['at'] + x['span'] for o in s.spec.get('low_out', [])):
            out.append(("WARN", f"low-end handover {x['at']}: {x['span']} bars is short (it will be noticed)"))
    for o in lows:
        z = o["segments"]
        for x, y in zip(z, z[1:]):
            if x[1] + x[2] != y[1]:
                w = "gap" if y[1] > x[1] + x[2] else "overlap"
                out.append(("ERROR", f"low:{o['src']}: join {x[1]+x[2]}-{y[1]} has a segment {w}"))
    for o in s.spec.get("low_out", []):
        a, b = o["at"], o["at"] + o["len"]
        if o.get("out", 0) + o.get("in", 0) > o["len"] - 1:
            out.append(("ERROR", f"low_out {a}-{b}: out + in is longer than the dropout itself"))
        near = next((h[1] for h in sorted(heads, key=lambda h: abs(h[2] - b)) if h[0].startswith("low:") and h[2] <= b), 0)
        if (b - near) % 8:
            out.append(("WARN", f"low_out {a}-{b}: low end returns off the phrase start (by {(b-near)%8:g} bars)"))
        for w in s.swaps():
            if a < w["at"] + w["span"] and w["at"] < b and not (a <= w["at"] and w["at"] + w["span"] <= b):
                out.append(("WARN", f"low_out {a}-{b}: partly overlaps the low-end handover {w['at']}-{w['at']+w['span']}"))
        if not any(c["at"] <= a and c["at"] + c["len"] >= b and min(np.interp([a - c["at"], b - c["at"]], *zip(*c.get("env", [[0, 0], [1, 0]])))) > -12
                   for c in s.spec["layers"]):
            out.append(("WARN", f"low_out {a}-{b}: no upper layer carries the dropout (none stays above -12dB throughout)"))
    # One low-end owner at a time: is a layer containing low end stacked where the low end is already playing?
    for c in s.spec["layers"]:
        if c["part"] == "high":
            continue
        e, hp = c.get("env", [[0, 0], [1, 0]]), c.get("hp", [[0, 20]])
        bad = [b for b in range(int(np.ceil(c["at"])), int(c["at"] + c["len"]))
               if np.interp(b - c["at"], *zip(*e)) + c.get("gain", 0) > -20 and np.interp(b - c["at"], *zip(*hp)) < 90
               and _low_on(s, b) and _src_low(s, c, b)]
        if len(bad) >= 2:
            out.append(("WARN", f"{c['name']}: low end left in while overlapping the low-end owner (bars {bad[0]}-{bad[-1]+1}). Set hp to 150 or higher"))
    crowd = [b for b in range(0, int(s.total)) if sum(
        c["at"] <= b < c["at"] + c["len"] and np.interp(b - c["at"], *zip(*c.get("env", [[0, 0], [1, 0]]))) > -24
        for c in s.spec["layers"]) > 3]
    if crowd:
        m = np.zeros(int(s.total), bool)
        m[crowd] = True
        out.append(("WARN", f"bars with 4 or more upper layers at once: {[(int(a), int(b)) for a, b in runs(m)]}"))
    return out


def review(s, audio):
    """Report measured from the audio (a list of lines). It passes no judgement."""
    y, _ = sf.read(str(audio), dtype="float32")
    m = y.mean(1)
    del y
    N = int(s.total)
    st = np.array([s.smp(i) for i in range(N + 1)])
    R = levels(m, st[:-1], np.diff(st))
    D = step(R)
    t = lambda b: f"{int(s.sec(b)//60)}:{int(s.sec(b)%60):02d}"
    hid = [(x["at"], x["at"] + x["span"], "low-end handover") for x in s.swaps()] + \
          [(c["at"], c["at"] + c["len"], c["name"]) for c in s.spec["layers"] if c.get("intent") == "hidden"]
    out, ev = ["## Changes that should be noticeable (a band moves 6dB or more between 2 bars before and after)"], []
    S = np.where(R.max(0) > -50, np.abs(D).max(0), 0)
    for a, e in runs(S >= 6):
        p = a + int(S[a:e].argmax())
        b = int(np.abs(D[:, p]).argmax())
        ev.append(p)
        out.append(f"  {t(p)} bar {p} {NAMES[b]} {D[b, p]:+.0f}dB" + ("  <- meant to be hidden" if any(x <= p < z for x, z, n in hid if n == "low-end handover") else ""))
    out.append("## Stretches without a noticeable change (90 seconds or more)")
    e = [0] + ev + [N]
    out += [f"  {t(a)}-{t(b)}  {int(s.sec(b)-s.sec(a))}s" for a, b in zip(e, e[1:]) if s.sec(b) - s.sec(a) >= 90] or ["  none"]
    out.append("## Stretches without low end")
    low = R[:2].max(0)
    out += [f"  {t(a)}-{t(b)}" for a, b in runs(low < np.median(low) - 12) if b - a > 1] or ["  none"]
    out.append("## Low-end handovers (largest movement of the 4-bar average, dB per bar; aim for 1 or less in the two lowest bands)")
    for x in s.swaps():
        a, b = int(x["at"]), int(x["at"] + x["span"])
        M = np.array([R[:, i:i + 4].mean(1) for i in range(a, b, 4)])
        v = np.abs(np.diff(M, axis=0)).max(0) / 4
        out.append(f"  {t(a)}-{t(b)}  " + " ".join(f"{n} {q:.2f}" for n, q in zip(NAMES, v)))
    out.append("## Do highlights (intent: salient) start on a phrase boundary?")
    sal = [c for c in s.spec["layers"] if c.get("intent") == "salient"]
    out += [f"  {c['name']} {t(c['at'])} {'on a phrase boundary' if (c['at']-s.spec.get('phrase_mod', 0)) % 8 == 0 else 'off the phrase boundary by ' + format((c['at']-s.spec.get('phrase_mod', 0)) % 8, 'g') + ' bars'}" for c in sal] or ["  none marked"]
    return out
