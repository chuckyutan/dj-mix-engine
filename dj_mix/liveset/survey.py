"""Material survey: bands per bar, low-end presence, phrase starts, stem quality, and how well two low ends match."""
from __future__ import annotations

import json

import numpy as np
from scipy.signal import butter, sosfilt

from .engine import PAD, SR, STEMS

BANDS = ((25, 58), (58, 110), (110, 400), (400, 2500), (2500, 8000), (8000, 16000))
NAMES = ("sub", "bass", "low-mid", "mid", "high", "air")
_rms = lambda x: 10 * np.log10(np.mean(np.square(x)) + 1e-12)


def levels(m, starts, n):
    """dB as [band, bar]. The floor is -70."""
    f = [sosfilt(butter(3, b, "band", fs=SR, output="sos"), m) for b in BANDS]
    return np.array([[10 * np.log10(np.mean(x[s:e] ** 2) + 1e-7) if e > s else -70.
                      for s, e in zip(starts, np.asarray(starts) + n)] for x in f])


def step(R, w=2):
    """Change in dB at each downbeat, from the w bars before to the w bars after"""
    n = R.shape[1]
    return np.array([R[:, i:i + w].mean(1) - R[:, i - w:i].mean(1) if w <= i <= n - w
                     else np.zeros(len(R)) for i in range(n)]).T


def runs(mask):
    out, i = [], 0
    while i < len(mask):
        j = i
        while j < len(mask) and mask[j] == mask[i]:
            j += 1
        if mask[i]:
            out.append((i, j))
        i = j
    return out


def find_head(s, k):
    """Find a track's true first bar. Returns the shift in beats from the first analysed bar (head_beats) and how sure it is.

    Two clues: (1) audio files usually start on the first downbeat; (2) changes (parts entering and leaving)
    start on bar and 8-bar boundaries. Over about 35 test tracks, wherever (2) was clear it nearly always
    agreed with (1). So (1) is the default, and (2) wins only when it clearly points to another beat.
    """
    d = json.loads(s.analysis_path(k).read_text())
    db = np.array(d["downbeats_s"])
    bar, ph = np.polyfit(np.arange(len(db)), db, 1)
    bt = bar / 4
    back = int(np.floor((ph + .06) / bt))                # beats before the first analysed bar
    n = (len(db) - 1) * 4
    y = s._read(s.src_path(k), 0, int((ph + n * bt) * SR)).mean(1)
    lead = int(.012 * SR)                                # cut slightly early so attacks are not missed
    R = np.maximum(levels(y, [max(0, int((ph + i * bt) * SR) - lead) for i in range(-back, n)], int(bt * SR)), -58)
    M = R.shape[1]
    e = np.zeros_like(R)
    e[:, 4:] = np.minimum(np.abs(R[:, 4:] - R[:, :-4]), 12)      # difference from the same beat one bar earlier
    z = np.array([(e[:, i:i + 4].mean(1) - e[:, i - 4:i].mean(1)).max() if 8 <= i < M - 8 else 0 for i in range(M)])
    h = np.zeros(32)
    for i in range(8, M - 8):
        if z[i] >= 2 and z[i] == z[max(0, i - 3):i + 4].max():
            keep = np.abs(R[:, i:i + 16].mean(1) - R[:, max(0, i - 16):i].mean(1)).max()
            h[i % 32] += min(z[i], 8) * (1 if keep < 2 else 2)   # lasting changes count double
    if h.sum() == 0:
        return dict(head_beats=-back, how="file start only (no changes to confirm it)", evidence=0.0)
    h /= h.sum()
    beat = h.reshape(8, 4).sum(0)                        # position in the bar, counted from the first beat
    b = int(beat.argmax())
    if b and beat[b] >= .5 and beat[b] >= 2 * beat[0]:
        how = f"{b} beats after the file start ({beat[b]:.0%} of changes agree). Confirm by ear"
    else:
        b, how = 0, "confirmed" if beat[0] >= .4 and beat[0] == beat.max() else "file start only (changes are inconclusive)"
    h8 = h[b::4]
    p = int(h8.argmax())
    if p and h8[p] >= .3 and h8[p] >= 2.5 * h8[0]:       # track starts with a partial phrase
        b += 4 * p
        how += f" / 8-bar phrase starts {p} bars later"
    return dict(head_beats=b - back, how=how, evidence=round(float(beat[b % 4]), 2))


def track_map(s, k):
    """Bands per bar and low-end runs. Cached in survey/ next to the spec."""
    p = s.path.parent / "survey" / f"{k}.json"
    src = s.src_path(k)
    ph, b, n = s.grids[k]
    key = [3, str(src), src.stat().st_mtime, round(ph, 5), round(b, 7)]
    if p.exists():
        d = json.loads(p.read_text())
        if d["key"] == key:
            return d
    y = s._read(src, 0, int((ph + n * b) * SR)).mean(1)
    R = levels(y, [max(0, int((ph + i * b) * SR)) for i in range(n)], int(b * SR))
    sub = R[:2].max(0)
    on = sub > np.median(sub) - 9
    for a, e in runs(~on):                               # a one-bar dropout (a fill) still counts as low end
        if e - a <= 1 and a > 0:
            on[a:e] = True
    d = dict(key=key, bpm=240 / b, bars=n, low_level=float(np.median(sub[on])),
             low_runs=[r for r in runs(on) if r[1] - r[0] >= 8],
             beatless=[r for r in runs(~on) if r[1] - r[0] >= 4], levels=np.round(R, 1).tolist())
    p.parent.mkdir(exist_ok=True)
    p.write_text(json.dumps(d))
    return json.loads(json.dumps(d))


def stem_quality(s, k):
    """How much beat remains once drums are removed, and whether the drums stem has swallowed the bass or upper layers."""
    if not s.stem_path(k, "vocals").exists():
        return None
    d = track_map(s, k)
    a, e = max(d["low_runs"], key=lambda r: r[1] - r[0])
    b = a + max(0, (e - a - 8) // 2)
    y = s.fetch(k, "full", b, 8)
    st = {q: s.fetch(k, q, b, 8) for q in STEMS}
    lv = {q: round(float(_rms(x) - _rms(y)), 1) for q, x in st.items()}
    beat = (len(y) - 2 * PAD) // 32
    m = sosfilt(butter(2, 60, "high", fs=SR, output="sos"), (y - st["drums"]).mean(1))
    w = SR // 25
    A = sum(np.mean(m[PAD + i * beat:PAD + i * beat + w] ** 2) for i in range(32))
    B = sum(np.mean(m[PAD + i * beat + beat // 2:PAD + i * beat + beat // 2 + w] ** 2) for i in range(32))
    left = round(float(10 * np.log10(A / B)), 1)
    lump = lv["drums"] > -.6          # nearly everything ended up in drums
    v = "unusable (split by band instead)" if lump else "probably usable solo" if left < -3.5 else "usable when layered" if left < 1 else "beat remains; use with care"
    return dict(level=lv, beat_left_db=left, verdict=v, bar=b)


def low_match(s, a, b):
    """How well low end a matches b (difference in sub pitch and level).

    Small kick-attack offsets are not measured: in bass-heavy tracks the sub masks them and the values were unreliable.
    dj-mix grid-refit already aligns the bar lines to the kick. Set any remaining offset by ear in tracks.<k>.nudge_ms (positive = earlier).
    """
    hz = []
    for k in (a, b):
        q = max(track_map(s, k)["low_runs"], key=lambda r: r[1] - r[0])
        z = s.fetch(k, "low", q[0] + max(0, (q[1] - q[0] - 8) // 2), 8).mean(1)[PAD:-PAD]
        F = np.abs(np.fft.rfft(z * np.hanning(len(z)), 2 ** 20))
        f = np.fft.rfftfreq(2 ** 20, 1 / SR)
        F[(f < 28) | (f > 120)] = 0
        hz.append(round(float(f[F.argmax()]), 1))
    return dict(sub_hz=hz, semitones=round(12 * float(np.log2(hz[1] / hz[0])), 1),
                level_db=round(track_map(s, b)["low_level"] - track_map(s, a)["low_level"], 1))
