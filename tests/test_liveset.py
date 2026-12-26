"""Tests for the liveset engine. All material is synthesised here (no dependency on real projects)."""
import json

import numpy as np
import pytest
import soundfile as sf

from dj_mix.liveset.engine import SR, Session
from dj_mix.liveset.master import master
from dj_mix.liveset.review import check


def _track(root, name, bpm, bars=48, phase=.5, hz=50):
    """A click on every beat over a constant sub"""
    n = int((phase + (bars + 1) * 240 / bpm) * SR)
    t = np.arange(n) / SR
    y = .2 * np.sin(2 * np.pi * hz * t)
    for i in range(bars * 4):
        s = int(round((phase + i * 60 / bpm) * SR))
        y[s:s + 40] += .6
    used, an = root / "tracks/used", root / "analysis"
    used.mkdir(parents=True, exist_ok=True)
    an.mkdir(exist_ok=True)
    sf.write(used / f"{name}.flac", np.stack([y, y], 1), SR, subtype="PCM_24")
    (an / f"{name}.json").write_text(json.dumps({"downbeats_s": [phase + i * 240 / bpm for i in range(bars)]}))


@pytest.fixture
def make(tmp_path):
    root = tmp_path / "projects/P"
    for n, b, h in (("a", 124, 50), ("b", 126, 55)):
        _track(root, n, b, hz=h)
    (root / "project.json").write_text("{}")

    def f(**kw):
        spec = dict(tempo=124, total_bars=40, low=[], swaps=[], layers=[],
                    tracks={k: {"file": f"tracks/used/{k}.flac"} for k in "ab"})
        spec.update(kw)
        p = root / "liveset.json"
        p.write_text(json.dumps(spec))
        return Session(p)
    return f


def _clicks(y):
    d = np.abs(np.diff(y.mean(1)))
    i = np.where(d > .25)[0]
    return i[np.insert(np.diff(i) > 2000, 0, True)]


def test_low_plus_high_is_original(make):
    s = make()
    y = s.fetch("a", "full", 8, 4, 8)
    z = s.fetch("a", "low", 8, 4, 8) + s.fetch("a", "high", 8, 4, 8)
    assert np.abs(y - z).max() < 1e-5


@pytest.mark.parametrize("tempo", [124, 126, [[0, 122], [20, 128]]])
def test_beats_land_on_grid(make, tempo):
    """Clicks land on the mix's beats (within 1ms) even when the tempo differs or moves"""
    s = make(tempo=tempo)
    y = s.clip(dict(src="b", part="full", bar=4, at=8, len=16))
    want = np.array([s.smp(8 + i / 4) - s.smp(8) for i in range(1, 63)])
    got = _clicks(y)
    err = np.array([np.abs(got - w).min() for w in want])
    assert err.max() < SR * .001


def test_swap_keeps_level_and_hands_over(make):
    seg = [[0, 0, 40]]
    s = make(low=[dict(src="a", segments=seg), dict(src="b", segments=seg)], swaps=[dict(at=8, span=24, each=8)])
    out = {k: y for k, _, y in s.low_clips()}
    r = lambda y, b: np.sqrt(np.mean(y[s.smp(b):s.smp(b + 2)] ** 2))
    assert r(out["b"], 4) < 1e-3 and r(out["a"], 36) < 1e-3
    p = [10 * np.log10(r(out["a"], b) ** 2 + r(out["b"], b) ** 2) for b in range(4, 36, 2)]
    assert np.ptp(p) < 1.5


def test_partial_render_equals_full(make, tmp_path):
    s = make(layers=[dict(name="x", src="b", part="full", bar=0, at=4, len=24, env=[[0, -20], [24, 0]])],
             low=[dict(src="a", segments=[[0, 0, 40]])])
    n = s.render(tmp_path / "f")
    m = s.render(tmp_path / "p", (10, 14))
    f = np.fromfile(tmp_path / "f", np.float32).reshape(n, 2)[s.smp(10):s.smp(14)]
    p = np.fromfile(tmp_path / "p", np.float32).reshape(m, 2)
    assert np.abs(f - p).max() < 1e-6


def test_check_catches_mistakes(make):
    ok = dict(name="ok", src="a", part="full", bar=0, at=0, len=16)
    msg = lambda **k: check(make(layers=[ok, dict(ok, name="ok2"), dict(ok, name="x", **k)]))
    assert not any(a == "ERROR" for a, _ in check(make(layers=[ok])))
    assert any("off the beat" in b for a, b in msg(at=.5) if a == "ERROR")
    assert any("source only has" in b for a, b in msg(bar=40) if a == "ERROR")
    assert any("has no stems" in b for a, b in msg(part="drums") if a == "ERROR")
    assert any("phrase start" in b for a, b in msg(at=4) if a == "WARN")
    assert any("speed" in b for a, b in check(make(tempo=134, layers=[ok])) if a == "ERROR")


def test_master_does_not_lift_quiet_part(tmp_path):
    """Guards against loudnorm-style dynamic gain: the quiet/loud difference is kept and peaks stay under the ceiling"""
    t = np.arange(SR * 40) / SR
    x = .05 * np.sin(2 * np.pi * 200 * t)
    x[: SR * 20] *= .1
    x[SR * 25::SR // 2] = .9
    raw = tmp_path / "r.f32"
    np.stack([x, x], 1).astype(np.float32).tofile(raw)
    r = master(raw, len(x), tmp_path / "o.flac", target=-20)
    y, _ = sf.read(tmp_path / "o.flac")
    q = lambda z, a: 20 * np.log10(np.sqrt(np.mean(z[SR * a:SR * (a + 3)] ** 2)))
    assert abs((q(y[:, 0], 21) - q(y[:, 0], 5)) - (q(x, 21) - q(x, 5))) < .3
    assert r["true_peak"] <= -.8


def test_hires_source_aligns_with_44k_stem(make):
    """Subtracting 44.1k stems from a 96k/48k track cancels all the way up"""
    import soxr
    s = make()
    rng = np.random.default_rng(1)
    for r in (48000, 96000):
        x = soxr.resample(rng.normal(0, .1, (SR * 6, 2)), SR, r, quality="VHQ")
        p = s.root / f"h{r}.wav"
        sf.write(p, x, r, subtype="FLOAT")
        ref = soxr.resample(x, r, SR, quality="VHQ")
        for a in (50001, 77777):
            assert np.abs(s._read(p, a, 30000) - ref[a:a + 30000]).max() < 2e-3


def test_low_out_removes_and_restores_same_low(make):
    seg = dict(src="a", segments=[[0, 0, 40]])
    s, q = make(low=[seg], low_out=[dict(at=16, len=8)]), make(low=[seg])
    y, z = next(s.low_clips())[2], next(q.low_clips())[2]
    i, j = s.smp(16), s.smp(24)
    assert np.abs(y[i + 50:j - 600]).max() == 0
    assert np.array_equal(y[j + 50:], z[j + 50:]) and np.array_equal(y[:i - 600], z[:i - 600])


def test_check_low_ownership(make):
    low = [dict(src="a", segments=[[0, 0, 16], [16, 18, 16]])]
    assert any("gap" in b for a, b in check(make(low=low)) if a == "ERROR")
    low = [dict(src="a", segments=[[0, 0, 40]])]
    full = dict(name="f", src="b", part="full", bar=0, at=8, len=16)
    assert any("low end left in" in b for _, b in check(make(low=low, layers=[full])))
    assert not any("low end left in" in b for _, b in check(make(low=low, layers=[dict(full, hp=[[0, 200], [16, 200]])])))
    assert any("low end returns" in b for _, b in check(make(low=low, low_out=[dict(at=10, len=8)])))


def test_limiter_blocks_join_seamlessly(tmp_path):
    """Same as a single pass even with peaks on both sides of the 30-second join"""
    from dj_mix.liveset import master as M
    x = np.random.default_rng(0).normal(0, .1, (SR * 64, 2)).astype(np.float32)
    x[SR * 30 - 90:SR * 30 + 90:30] = 1.4
    x.tofile(tmp_path / "r")
    M._limit(tmp_path / "r", len(x), tmp_path / "a.flac", 0, -1.2)
    a, _ = sf.read(tmp_path / "a.flac")
    x[SR * 10:].tofile(tmp_path / "s")                   # process the same spot with the join elsewhere
    M._limit(tmp_path / "s", len(x) - SR * 10, tmp_path / "b.flac", 0, -1.2)
    b, _ = sf.read(tmp_path / "b.flac")
    assert np.abs(a[SR * 28:SR * 32] - b[SR * 18:SR * 22]).max() < 1e-3


def _groove(bars, bpm, outs=()):
    """Kick, bass, hat and a drone. outs=[(bar, length)] drops the kick and bass"""
    n = int(bars * 240 / bpm * SR)
    t = np.arange(n) / SR
    y = .05 * np.sin(2 * np.pi * 600 * t)
    k = np.sin(2 * np.pi * 55 * np.arange(6000) / SR) * np.exp(-np.arange(6000) / 1500)
    h = np.random.default_rng(0).normal(0, .05, 1500) * np.exp(-np.arange(1500) / 300)
    for i in range(bars * 4 - 1):
        s = int(i * 60 / bpm * SR)
        if not any(a <= i // 4 < a + L for a, L in outs):
            y[s:s + 6000] += .6 * k
        s += int(30 / bpm * SR)
        y[s:s + 1500] += h
    return y


def test_learn_counts_low_outs(tmp_path):
    from dj_mix.liveset.learn import measure
    sf.write(tmp_path / "g.wav", _groove(160, 126, [(40, 8), (96, 16)]), SR)
    r = measure([tmp_path / "g.wav"])
    assert abs(r["bpm"][1] - 126) < .3
    assert [abs(o["bars"] - w) <= 1 for o, w in zip(r["outs"], (8, 16))] == [True, True] and len(r["outs"]) == 2
    assert r["same_low_returns"] == 1


def test_find_head_corrects_shifted_downbeat(make):
    """Corrects to the track's first bar even when the analysed downbeat is 2 beats off"""
    from dj_mix.liveset.survey import find_head
    s = make()
    y = _groove(64, 124, [(16, 8), (40, 8)])
    sf.write(s.src_path("a"), np.stack([y, y], 1), SR)
    s.analysis_path("a").write_text(json.dumps({"downbeats_s": [(2 + 4 * i) * 60 / 124 for i in range(60)]}))
    assert find_head(s, "a")["head_beats"] == -2
