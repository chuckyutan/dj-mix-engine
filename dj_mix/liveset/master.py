"""Fixed gain plus a look-ahead peak limiter.

`dj-mix master` (loudnorm) falls back to dynamic mode when peaks hit the ceiling, which lifts
quiet valleys (gain moved by 5-10dB between sections in testing). Here a single gain is used throughout.
Loudness is measured with ffmpeg ebur128.
"""
from __future__ import annotations

import re
import subprocess

import numpy as np
import soundfile as sf
import soxr
from scipy.ndimage import maximum_filter1d, uniform_filter1d

SR = 44100


def loudness(path, raw=False):
    src = ["-f", "f32le", "-ar", str(SR), "-ac", "2"] if raw else []
    e = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", *src, "-i", str(path), "-af",
                        "ebur128=peak=true:framelog=quiet", "-f", "null", "-"], capture_output=True, text=True).stderr
    if "Integrated loudness:" not in e or re.search(r"I:\s+-70\.0 LUFS", e) or "-inf dBFS" in e:
        raise ValueError(f"no measurable sound in {path}")
    return (float(re.findall(r"I:\s+(-?[\d.]+) LUFS", e)[-1]), float(re.findall(r"Peak:\s+(-?[\d.]+) dBFS", e)[-1]))


def _limit(raw, n, out, gain, ceil_db):
    """Process 30 seconds at a time with 1 second of overlap on each side. Joins fall inside the overlap, so the result equals a single pass."""
    x_all = np.memmap(raw, np.float32, "r", shape=(n, 2))
    C, w, B, V = 10 ** (ceil_db / 20), int(.006 * SR), 30 * SR, SR
    worst, over = 1.0, 0
    with sf.SoundFile(str(out), "w", SR, 2, subtype="PCM_24") as f:
        for i in range(0, n, B):
            a, e = max(0, i - V), min(n, i + B + V)
            x = np.array(x_all[a:e]) * np.float32(10 ** (gain / 20))
            up = np.abs(soxr.resample(x, SR, SR * 4)).max(1)
            up = np.pad(up, (0, max(0, 4 * len(x) - len(up))))[:4 * len(x)].reshape(-1, 4).max(1)
            pk = np.maximum(np.abs(x).max(1), up)
            need = np.minimum(1, C / np.maximum(pk, 1e-9))
            red = uniform_filter1d(-maximum_filter1d(-need, 2 * w + 1), w)
            s, t = i - a, min(i + B, n) - a
            f.write(x[s:t] * red[s:t, None].astype(np.float32))
            worst = min(worst, float(red[s:t].min()))
            over += int((red[s:t] < 10 ** (-3 / 20)).sum())
    return 20 * np.log10(worst), over / n * 100


def master(raw, n, out, target=-11.8, ceil_db=-1.2):
    """Turn raw (.f32) into a 24-bit FLAC at target LUFS."""
    gain = target - loudness(raw, raw=True)[0]
    for _ in range(3):
        worst, over = _limit(raw, n, out, gain, ceil_db)
        lufs, tp = loudness(out)
        if abs(lufs - target) <= .15:
            break
        gain += target - lufs
    r = dict(gain_db=round(gain, 1), lufs=lufs, true_peak=tp, limiter_max_db=round(float(worst), 1), limited_3db_pct=round(over, 2))
    if over > 2:
        r["warning"] = "the limiter is working too hard; lower the upper layers that stick out, or lower target"
    return r
