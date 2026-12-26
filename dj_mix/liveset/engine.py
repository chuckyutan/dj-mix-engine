"""Read a spec (JSON), lay the parts out on one grid and render them.

All times are in mix bars. Write tempo as [[bar, bpm], ...] to move the tempo within the mix.
Material is matched by varispeed (pitch moves with speed, as on a record). Unlike rubberband, the result is identical
every time, and bands and stems taken from the same track stay in phase.
RAM: only the bars in use are read, and the mix bus is a memmap on disk, so even a two-hour mix fits.
"""
from __future__ import annotations

import json
from math import gcd
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
from scipy.signal import fftconvolve, firwin

from ..rendering.dsp import biquad_filter, time_varying_filter
from ..rendering.moves import _schroeder_reverb
from . import play

SR = 44100
XO = 150                       # low / high split
EDGES = (42, 58, 80, 110)      # edges of the 5 bands used in a low-end handover
PAD = SR // 4
STEMS = ("drums", "bass", "other", "vocals")
MODEL = "htdemucs"
MAX_VARISPEED = 0.04
_FIR = firwin(8191, XO, fs=SR)
_BAND_FIR = [firwin(8191, e, fs=SR) for e in EDGES]


def _fir(y, h, block=1 << 19):
    """Linear-phase FIR. One FFT over several minutes takes gigabytes, so work in overlapping blocks (same result)."""
    out, m = np.empty(y.shape, np.float32), len(h) // 2
    for i in range(0, len(y), block):
        a, e = max(0, i - m), min(len(y), i + block + m)
        for c in range(y.shape[1]):
            z = fftconvolve(y[a:e, c].astype(np.float64), h, "full")
            out[i:i + block, c] = z[i - a + m:i - a + m + min(block, len(y) - i)]
    return out


def _db(v):
    return 10 ** (v / 20)


class Session:
    """The tracks, grids and tempo of one spec."""

    def __init__(self, spec_path):
        self.path = Path(spec_path).resolve()
        self.spec = json.loads(self.path.read_text())
        self.root = next(p for p in self.path.parents if (p / "project.json").exists()
                         or p.parent.name == "projects")
        self.total = self.spec["total_bars"]
        t = self.spec["tempo"]
        t = [[0, t]] if isinstance(t, (int, float)) else t
        n = np.arange(int(self.total) + 65)
        bpm = np.interp(n + .5, [p[0] for p in t], [p[1] for p in t])
        self._bars = n
        self._sec = np.concatenate([[0], np.cumsum(240 / bpm)[:-1]])
        self.grids = {k: self._grid(k) for k in self.spec["tracks"]}

    # --- tracks -------------------------------------------------------------------
    def src_path(self, k) -> Path:
        p = Path(self.spec["tracks"][k]["file"])
        return p if p.is_absolute() else (self.root / p).resolve()

    def analysis_path(self, k) -> Path:
        t = self.spec["tracks"][k]
        if "analysis" in t:
            return (self.root / t["analysis"]).resolve()
        src = self.src_path(k)               # projects/<P>/tracks/used/x.flac -> projects/<P>/analysis/x.json
        return src.parents[2] / "analysis" / f"{src.stem}.json"

    def stem_path(self, k, s) -> Path:
        base = self.root / self.spec.get("stems_dir", "stems")
        return base / f"{self.src_path(k).stem}__{MODEL}" / f"{s}.wav"

    def _grid(self, k):
        d = json.loads(self.analysis_path(k).read_text())
        db = np.array(d["downbeats_s"])
        if len(db) < 8:
            raise ValueError(f"{k}: no bar grid (beatless tracks cannot be used)")
        bar, phase = np.polyfit(np.arange(len(db)), db, 1)
        dev = np.abs(db - (phase + bar * np.arange(len(db)))).max()
        if dev > .03:
            print(f"WARN {k}: tempo is not steady (off by up to {dev*1000:.0f}ms). Run dj-mix grid-refit first")
        hb = self.spec["tracks"][k].get("head_beats")
        if hb is None:                       # legacy: the first analysed bar is source bar 0
            return phase, bar, len(db)
        # The analysed downbeat is often 1-3 beats off (inaudible with four-on-the-floor).
        # head_beats is the correction in beats, found by survey.find_head. Bar 0 is then the track's first bar.
        phase += hb * bar / 4
        info = sf.info(str(self.src_path(k)))
        return phase, bar, int((info.frames / info.samplerate - phase) / bar + .02)

    # --- time -----------------------------------------------------------------
    def sec(self, bar):
        return np.interp(bar, self._bars, self._sec)

    def smp(self, bar) -> int:
        return int(round(float(self.sec(bar)) * SR))

    def bar_axis(self, at, n):
        """Bar position, relative to at, of each of n samples starting at bar at"""
        t = float(self.sec(at)) + np.arange(n) / SR
        return np.interp(t, self._sec, self._bars) - at

    # --- source material -----------------------------------------------------------------
    @staticmethod
    def _read(p, s, n):
        info = sf.info(str(p))
        r = info.samplerate
        if r != SR:
            # Start reading where samples of both rates coincide. A fractional start is up to 10 microseconds
            # off from stems made at 44.1k, and subtraction (nodrums etc.) then leaves high-end residue.
            g = gcd(r, SR)
            o, i = SR // g, r // g           # o output samples = i input samples
            b0 = (s - SR // 10) // o
            b1 = -(-(s + n + SR // 10) // o)
            y = soxr.resample(Session._read_raw(p, b0 * i, (b1 - b0) * i, info), r, SR, quality="VHQ")
            y = y[s - b0 * o:][:n]
            return np.pad(y, ((0, n - len(y)), (0, 0)))
        return Session._read_raw(p, s, n, info)

    @staticmethod
    def _read_raw(p, s, n, info):
        out = np.zeros((n, 2), np.float32)
        a, e = max(s, 0), min(s + n, info.frames)
        if e > a:
            y, _ = sf.read(str(p), start=a, stop=e, dtype="float32", always_2d=True)
            out[a - s:a - s + len(y)] = y if y.shape[1] == 2 else np.repeat(y[:, :1], 2, 1)
        return out

    def _source(self, k, part, s, n):
        rd = lambda p: self._read(p, s, n)
        if part in ("full", "low", "high"):
            y = rd(self.src_path(k))
            if part == "full":
                return y
            lo = _fir(y, _FIR)
            return lo if part == "low" else y - lo
        if part.startswith("no") and part[2:] in STEMS:
            return rd(self.src_path(k)) - rd(self.stem_path(k, part[2:]))
        if part in STEMS:
            return rd(self.stem_path(k, part))
        raise ValueError(f"unsupported part {part!r}")

    def fetch(self, k, part, bar, bars, at=None):
        """Return bars bars from source bar bar, sized to sit at mix bar at (with PAD on both sides).
        at=None keeps the original tempo."""
        ph, b, _ = self.grids[k]
        s0 = ph + bar * b + self.spec["tracks"][k].get("nudge_ms", 0) / 1000
        if at is None:
            m = np.array([b])
            N = int(round(bars * b * SR))
        else:
            e = np.unique(np.concatenate([[at], np.arange(np.ceil(at), at + bars), [at + bars]]))
            m = np.diff(self.sec(e)) / np.diff(e)
            N = self.smp(at + bars) - self.smp(at)
        s = int(round(s0 * SR))
        ratio = b / m
        if np.ptp(ratio) < 1e-6:             # steady tempo
            r = float(ratio[0])
            pad = int(round(PAD * r)) + 4096
            y = self._source(k, part, s - pad, int(round(bars * b * SR)) + 2 * pad)
            if abs(r - 1) > 1e-3:
                y = soxr.resample(y, SR * r, SR, quality="VHQ")
                pad /= r
            o = int(round(pad)) - PAD
            y = y[o:o + N + 2 * PAD]
            return np.pad(y, ((0, N + 2 * PAD - len(y)), (0, 0)))
        # Moving tempo: upsample 4x, then read with cubic interpolation
        pos = (np.interp(float(self.sec(at)) + (np.arange(N + 2 * PAD) - PAD) / SR,
                         self._sec, self._bars) - at) * b * SR
        pos[:PAD] = (np.arange(PAD) - PAD) * ratio[0]      # the table has nothing before at=0
        pad = int(PAD * ratio.max()) + 4096
        y = self._source(k, part, s - pad, int(round(bars * b * SR)) + 2 * pad)
        out = np.empty((len(pos), 2), np.float32)
        for i in range(0, len(pos), SR * 4):               # 4 seconds at a time (saves RAM)
            p = pos[i:i + SR * 4] + pad
            a = max(0, int(p[0]) - 2048)
            z = soxr.resample(y[a:int(p[-1]) + 2048], SR, SR * 4, quality="HQ")
            q = np.clip((p - a) * 4, 1, len(z) - 3)
            j = q.astype(np.int64)
            f = (q - j)[:, None]
            w, x, v, u = z[j - 1], z[j], z[j + 1], z[j + 2]
            out[i:i + len(p)] = x + .5 * f * (v - w + f * (2 * w - 5 * x + 4 * v - u
                                                         + f * (3 * (x - v) + u - w)))
        return out

    # --- clip -----------------------------------------------------------------
    def clip(self, c):
        """Render {src, part, bar, at, len, gain, env, lp, hp, pan, loop, fade, play} to audio. env/lp/hp are in bars from the clip start."""
        at, L, k = c["at"], c["len"], c["src"]
        N = self.smp(at + L) - self.smp(at)
        lp = c.get("loop")
        if lp:
            xf = int(.006 * SR)
            y = np.zeros((N + 2 * PAD, 2), np.float32)
            i = 0
            while i * lp < L:
                u = self.fetch(k, c["part"], c["bar"], lp, at + i * lp)
                U = len(u) - 2 * PAD
                w = np.ones(U + 2 * xf, np.float32)
                w[:2 * xf] = np.linspace(0, 1, 2 * xf)
                w[-2 * xf:] = np.linspace(1, 0, 2 * xf)
                s = PAD - xf + self.smp(at + i * lp) - self.smp(at)
                e = min(s + len(w), len(y))
                y[s:e] += (u[PAD - xf:PAD + U + xf] * w[:, None])[:e - s]
                i += 1
        else:
            y = self.fetch(k, c["part"], c["bar"], L, at)
        y = y[PAD:PAD + N].copy()
        if "play" in c:
            y = play.apply(y, c["play"], lambda b: self.smp(at + b) - self.smp(at), L)
        for kind, key in (("lowpass", "lp"), ("highpass", "hp")):
            if key in c:
                xs, ys = [p[0] / L for p in c[key]], [np.log(p[1]) for p in c[key]]
                y = time_varying_filter(y, SR, kind, lambda fr: float(np.exp(np.interp(fr, xs, ys))),
                                        order=2, block_s=.01)
        g = _db(c.get("gain", 0)) * np.ones(N)
        if "env" in c:
            g *= _db(np.interp(self.bar_axis(at, N), *zip(*c["env"])))
        f = max(1, int(c.get("fade", .004) * SR))
        g[:f] *= np.linspace(0, 1, f)
        g[-f:] *= np.linspace(1, 0, f)
        y *= g[:, None].astype(np.float32)
        if "pan" in c:
            y *= np.array([min(1, 1 - c["pan"]), min(1, 1 + c["pan"])], np.float32)
        return self._fx(y, c) if ("echo" in c or "verb" in c) else y

    def _fx(self, y, c):
        """echo={beats,fb,wet,from,hp} verb={decay,wet,from,hp}. Tails ring past the end of the clip."""
        x = np.concatenate([y, np.zeros((8 * SR, 2), np.float32)])
        out = x.copy()

        def send(e, hp):
            z = x.copy()
            z[:self.smp(c["at"] + e.get("from", 0)) - self.smp(c["at"])] = 0
            return biquad_filter(z, SR, btype="highpass", cutoff_hz=e.get("hp", hp), slope_db_oct=12)
        e = c.get("echo")
        if e:
            z = send(e, 300)
            d = (self.smp(c["at"] + c["len"]) - self.smp(c["at"] + c["len"] - 1)) * e["beats"] / 4
            for i in range(1, 40):
                o = int(i * d)
                if e["fb"] ** i < .002 or o >= len(z):
                    break
                h = z[:-o] * _db(e["wet"]) * e["fb"] ** (i - 1)
                out[o:] += (h if i % 2 else h[:, ::-1]).astype(np.float32)
        v = c.get("verb")
        if v:
            z = send(v, 250)
            wet = [_schroeder_reverb(q, SR, v["decay"])[:, 0]
                   for q in (z[:, :1], np.roll(z[:, 1:], int(.011 * SR), 0))]
            out += np.stack(wet, 1) * _db(v["wet"])
        return out

    # --- low end -----------------------------------------------------------------
    def swaps(self):
        return [{"span": 40, "each": 16, **s} for s in self.spec.get("swaps", [])]

    def _swap(self, y, at, s, rising):
        """Low-end handover: equal power, band by band from the top, with the sub last."""
        # Split into bands only during the handover. Outside it the full band passes untouched (or is silent)
        m = len(_BAND_FIR[0])
        a = max(0, self.smp(max(at, s["at"])) - self.smp(at) - m)
        e = min(len(y), self.smp(min(self.total, s["at"] + s["span"])) - self.smp(at) + m)
        ret = y.copy()
        if rising:
            ret[:max(a, 0)] = 0
        else:
            ret[max(e, 0):] = 0
        if e <= a:
            return ret
        t = self.bar_axis(at, len(y))[a:e] + at
        c, d = max(0, a - m), min(len(y), e + m)         # include the FIR tails
        lows = [_fir(y[c:d], f)[a - c:e - c] for f in _BAND_FIR] + [y[a:e]]
        out = np.zeros_like(y[a:e])
        for i in range(5):
            b = lows[0] if i == 0 else lows[i] - lows[i - 1]
            st = s["at"] + (4 - i) * (s["span"] - s["each"]) / 4
            x = np.clip((t - st) / s["each"], 0, 1) * np.pi / 2
            out += b * (np.sin(x) if rising else np.cos(x))[:, None].astype(np.float32)
        ret[a:e] = out
        return ret

    def _outs(self, y, at):
        """low_out: stretches without low end, {at, len, out, in}. out/in = bars taken to remove/restore it (default: at once)."""
        L = at + len(y) / SR / float(self.sec(at + 1) - self.sec(at)) + 1
        for o in self.spec.get("low_out", []):
            a, b = o["at"], o["at"] + o["len"]
            if b < at or a > L:
                continue
            t = self.bar_axis(at, len(y)) + at
            k = .006 / float(self.sec(at + 1) - self.sec(at))   # at least 6ms even when instant (prevents clicks)
            u, v = max(o.get("out", 0), k), max(o.get("in", 0), k)
            # Removal starts on the downbeat; the return is fully open at the start of b
            g = np.interp(t, [a - k, a - k + u, b - k - v, b - k], [1, 0, 0, 1])
            y = y * (g ** 2 if max(u, v) > k else g)[:, None].astype(np.float32)
        return y

    def low_clips(self):
        """The sequence of low-end owners. low[i] hands over to low[i+1] at swaps[i]."""
        lows, sw = self.spec["low"], self.swaps()
        if len(sw) != max(len(lows) - 1, 0):
            raise ValueError(f"{len(lows)} low-end tracks need {max(len(lows)-1, 0)} swaps (got {len(sw)})")
        for i, o in enumerate(lows):
            for bar, at, L in o["segments"]:
                c = dict(src=o["src"], part=o.get("part", "low"), bar=bar, at=at, len=L, gain=o.get("gain", 0))
                if "hp" in o:                # hp is written in mix bars
                    v = lambda b: float(np.exp(np.interp(b, [p[0] for p in o["hp"]], [np.log(p[1]) for p in o["hp"]])))
                    pts = [at] + [p[0] for p in o["hp"] if at < p[0] < at + L] + [at + L]
                    c["hp"] = [[p - at, v(p)] for p in pts]
                y = self.clip(c)
                if c["part"] not in ("low", "bass"):
                    y = _fir(y, _FIR)
                if i and at < sw[i - 1]["at"] + sw[i - 1]["span"]:
                    y = self._swap(y, at, sw[i - 1], True)
                if i < len(sw) and at + L > sw[i]["at"]:
                    y = self._swap(y, at, sw[i], False)
                y = self._outs(y, at)
                yield o["src"], at, y

    # --- render ---------------------------------------------------------------
    def render(self, raw_path, bars=None):
        """Mix into raw (a float32 .f32 file). bars=[a,b] renders only that range. Returns the number of samples."""
        a, b = bars or (0, self.total)
        s0, n = self.smp(a), self.smp(b) - self.smp(a) + (0 if bars else 8 * SR)
        bus = np.memmap(raw_path, np.float32, "w+", shape=(n, 2))

        def put(at, y):
            s = self.smp(at) - s0
            i, j = max(s, 0), min(s + len(y), n)
            if j > i:
                bus[i:j] += y[i - s:j - s]
        hit = lambda at, L: at < b and at + L + 5 > a
        for c in self.spec["layers"]:
            if hit(c["at"], c["len"]):
                put(c["at"], self.clip(c))
        if bars and not any(hit(x[1], x[2]) for o in self.spec["low"] for x in o["segments"]):
            pass
        else:
            for _, at, y in self.low_clips():
                put(at, y)
        fo = self.spec.get("fade_out")
        if fo:
            for i in range(0, n, SR * 30):
                t = np.interp((s0 + np.arange(i, min(i + SR * 30, n))) / SR, self._sec, self._bars)
                bus[i:i + len(t)] *= _db(np.interp(t, *zip(*fo)))[:, None].astype(np.float32)
        bus.flush()
        return n
