"""Live-set gestures on ordinary joins (dj_mix/rendering/perform.py)."""

import numpy as np
import pytest

from dj_mix.mix import assemble_beatmatch as ab
from dj_mix.rendering import perform

SR = 44100
rms = lambda x: 20 * np.log10(np.sqrt(np.mean(np.asarray(x, float) ** 2)) + 1e-12)


def tone(hz, s):
    t = np.arange(int(s * SR)) / SR
    return np.repeat((.3 * np.sin(2 * np.pi * hz * t))[:, None], 2, 1).astype(np.float32)


def test_varispeed_puts_every_downbeat_on_the_master_grid():
    grid = .3 + np.arange(17) * 2.0                       # 120 bpm
    y = np.zeros((int(35 * SR), 2), np.float32)
    for g in grid:
        y[int(g * SR):int(g * SR) + 40] = 1
    master = np.concatenate([[0], np.cumsum(np.linspace(1.98, 1.94, 16))])   # tempo rises during the track
    out, first, dev = perform.varispeed_to_grid(y, grid, master, SR)
    for m in master:
        c = int((first + m) * SR)
        a = np.flatnonzero(np.abs(out[c - 2000:c + 2000, 0]) > .5)
        assert abs(a[0] - 2000) < 30                      # within 0.7 ms
    assert dev == pytest.approx(2 / 1.94 - 1, rel=.01)


def test_varispeed_keeps_level_and_moves_pitch():
    y = tone(60, 20)
    out, _, _ = perform.varispeed_to_grid(y, np.arange(10) * 2.0, np.arange(10) * 1.96, SR)
    m = out[SR:SR * 17]
    assert rms(m) == pytest.approx(rms(y), abs=.05)
    f = np.argmax(np.abs(np.fft.rfft(m[:, 0] * np.hanning(len(m)), SR * 100))) / 100
    assert f == pytest.approx(60 * 2 / 1.96, abs=.05)


def test_low_out_removes_only_the_low_and_returns_it():
    low, high = tone(60, 20), tone(1000, 20)
    y = low + high
    perform.take_low_out(y, 8 * SR, 12 * SR, 0, 0, SR)
    assert rms((y - high)[int(8.1 * SR):int(11.9 * SR)]) < -60   # low gone, highs untouched
    assert rms((y - high - low)[:int(7.8 * SR)]) < -80           # untouched before it
    assert rms((y - high - low)[int(12.01 * SR):]) < -80         # fully back exactly at b


def test_ladder_sides_are_complementary_and_sub_goes_last():
    n = 20 * SR
    x = tone(50, 20)
    a = perform.ladder(x, 2 * SR, 16 * SR, 6 * SR, False)
    b = perform.ladder(x, 2 * SR, 16 * SR, 6 * SR, True)
    mid = slice(10 * SR, 11 * SR)
    assert rms(np.hypot(a[mid], b[mid])) == pytest.approx(rms(x[mid]), abs=.3)
    top = perform.ladder(tone(130, 20), 2 * SR, 16 * SR, 6 * SR, True)
    t = slice(int(6.5 * SR), 7 * SR)
    assert rms(top[t]) - rms(b[t]) > 20                    # top first, sub last
    assert rms(b[:SR]) < -80 and rms(a[n - SR:]) < -80


def test_feather_needs_opt_in():
    n = SR
    f = {"feather": {"floor_db": -40, "exp": 1.0}}
    assert ab.join_feather(f, n, True) is None
    up = ab.join_feather({**f, "fade": "feather"}, n, True)
    dn = ab.join_feather({**f, "fade": "feather"}, n, False)
    assert 20 * np.log10(up[n // 2]) == pytest.approx(-20, abs=.1)
    assert np.allclose(up ** 2 + dn ** 2, 1, atol=1e-5)
