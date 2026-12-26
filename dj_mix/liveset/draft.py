"""Draft: from a track order and a bar count per track, build a skeleton of low-end handovers and long fades only.

The skeleton is just a base that holds together. The interest (returning melodies, highlights) is added by hand with the help of ideas.
Source bar numbers are already corrected by head_beats, so multiples of 8 are phrase starts in every track. Placement uses multiples of 8 only.
"""
from __future__ import annotations

from .survey import track_map


def _clear(d, a, b):
    return any(r[0] <= a and b <= r[1] for r in d["low_runs"])


def _up(x):
    return -(-x // 8) * 8


def _pieces(d, st, end, protect, keep_break):
    """Split source bars st-end into [[a, b], ...], skipping breaks not kept as valleys. protect lists ranges to leave alone."""
    out, cut, a0, kept = [], [], st, []
    for a, b in d["beatless"]:
        if a < st or b > end:
            continue
        x, y = a // 8 * 8, _up(b)                        # join phrase start to phrase start
        if keep_break(a, b, st) or x <= a0 or y >= end or not _clear(d, y, min(y + 8, end)) \
                or any(x < q and y > p for p, q in protect):
            kept.append((a, b))
            continue
        out.append([a0, x])
        cut.append((a, b))
        a0 = y
    return out + [[a0, end]], cut, kept


def _breathe(lows, swaps, maps, total, every):
    """Choose where to drop the low end and bring the same one back: on phrase starts, at least 24 bars away from any handover."""
    out, last = [], 0
    for i, o in enumerate(lows):
        a = swaps[i - 1]["at"] + swaps[i - 1]["span"] if i else 0
        b = swaps[i]["at"] if i < len(swaps) else total - 72
        for t in range(_up(a + 24), b - 24 - 7, 8):
            L = 16 if len(out) % 2 and t + 16 <= b - 24 else 8      # alternate 8 and 16 so the length varies
            if t - last < every:
                continue
            sg = next((x for x in o["segments"] if x[1] <= t and t + L <= x[1] + x[2]), None)
            if sg and _clear(maps[o["src"]], sg[0] + t - 8 - sg[1], sg[0] + t + L + 8 - sg[1]):
                out.append(dict(at=t, len=L))
                last = t
    return out


def draft(s, order, stay=136, span=40, tail=48, valley_gap=300, breathe=0, handover="morph"):
    """order=[track keys]. stay = rough number of bars each track owns the low end; valley_gap = minimum bars between valleys.
    breathe=N drops the low end about every N bars and brings the same one back. handover="gap" puts a stretch without low end into each handover."""
    maps = {k: track_map(s, k) for k in order}
    lows, layers, swaps, tempo, notes = [], [], [], [], []
    ref = sorted(d["low_level"] for d in maps.values())[len(maps) // 2]
    begin, last_valley = 0, -10 ** 6 + 0
    total = 0
    for i, k in enumerate(order):
        d, last = maps[k], i == len(order) - 1
        n = int(d["bars"])
        gain = round(max(-6., min(6., ref - d["low_level"])), 1)
        st = next((a for a in range(0, n, 8) if _clear(d, a, a + (span if i else 8))), None)
        if st is None:
            raise ValueError(f"{k}: the low end never runs for {span} bars; cannot be a low-end owner")

        def keep(a, b, st=st, begin=begin):
            nonlocal last_valley
            at = begin + a - st                          # joins pull this slightly earlier, but it is close enough for spacing
            if b - a >= 6 and at - last_valley >= valley_gap and at >= 96:
                last_valley = at
                return True
            return False
        protect = [(st, st + span)] if i else []
        o = None
        if not last:
            # Handover start: low end present from just before to the end, and the length after skipping breaks close to stay
            best = None
            for a in range(st + (span if i else 0) + 24, n - span + 1, 8):
                if not _clear(d, max(st, a - 8), a + span):
                    continue
                skipped = sum(_up(q) - p // 8 * 8 for p, q in d["beatless"] if st <= p and q <= a)
                m = a - st - skipped
                if m < (span if i else 0) + 24:
                    continue
                if best is None or abs(m - stay) < abs(best[1] - stay):
                    best = (a, m)
            if best is None:
                raise ValueError(f"{k}: no {span} bars usable for a handover in the later part (low end {d['low_runs']}). Place it last or use it as an upper layer")
            o = best[0]
            protect.append((o - 8, o + span))
        end = n if last else o + span
        pcs, cut, kept = _pieces(d, st, end, protect, keep)
        segs, at = [], begin
        for a, b in pcs:
            segs.append([a, at, b - a])
            at += b - a
        L = at - begin
        lows.append(dict(src=k, segments=segs, gain=gain))
        # Upper layers enter before the low end and outlast it. env is one line over the whole track, so cut it at each join
        extra = 0 if last else min(n - end, 16)
        line = [[0, -34 if i else -24], [span * .75 if i else 16, 0]]
        line += [[L, 0]] if last else [[L - span, 0], [L - span * .4, -6], [L + extra, -40]]
        for q, (a, at0, ln) in enumerate(segs):
            ln += extra if q == len(segs) - 1 else 0
            x0, x1 = at0 - begin, at0 - begin + ln
            v = lambda x: _interp(line, x)
            env = [[0, v(x0)]] + [[p - x0, g] for p, g in line if x0 < p < x1] + [[ln, v(x1)]]
            layers.append(dict(name=f"{k}_top" + (f"_{q+1}" if len(segs) > 1 else ""), src=k, part="high", bar=a, at=at0,
                               len=ln, gain=gain, env=[[round(p, 2), round(g, 1)] for p, g in env],
                               fade=.03 if q == 0 else .004))
        for a, b in cut:
            notes.append(f"{k}: skipped the original break {a}-{b}. If the upper layers change abruptly at the join, bridge it with the other stem")
        for a, b in kept:
            q = next((x for x in segs if x[0] <= a < x[0] + x[2]), None)
            if q:
                notes.append(f"{k}: kept the original break as a valley (mix bars {q[1]+a-q[0]}-{q[1]+b-q[0]})")
        if not last and abs(L - span - stay) > 32:
            notes.append(f"{k}: asked for {stay} bars, handover after {L-span}")
        lo, hi = begin + (span if i else 0), begin + L - (0 if last else span)
        tempo += [[lo, round(d["bpm"], 2)], [hi, round(d["bpm"], 2)]]
        total = begin + L
        if not last:
            begin += L - span
            swaps.append(dict(at=begin, span=span, each=16))
    outs = _breathe(lows, swaps, maps, total, breathe) if breathe else []
    if handover == "gap":
        # The old low end drops out at once, and the next one enters on the phrase start that ends the gap. The tempo also moves during it
        for w in swaps:
            w["span"] = 16
            w["at"] += span - 16
            outs.append(dict(at=w["at"], len=16))
        tempo = [[b if j % 2 == 0 or j == len(tempo) - 1 else b + span - 16, v] for j, (b, v) in enumerate(tempo)]
    outs.sort(key=lambda o: o["at"])
    return dict(s.spec, tempo=tempo, low_out=outs, total_bars=total, phrase_mod=0, low=lows, swaps=swaps, layers=layers,
                fade_out=[[total - tail, 0], [total - tail // 3, -14], [total - 1, -45]], notes=notes)


def _interp(line, x):
    for (a, p), (b, q) in zip(line, line[1:]):
        if a <= x <= b:
            return p + (q - p) * (x - a) / (b - a) if b > a else q
    return line[-1][1]
