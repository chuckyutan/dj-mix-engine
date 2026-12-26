import numpy as np
import pytest

from dj_mix.liveset import play

SR, L = play.SR, 8
BAR = 2 * SR - 13                      # bar length that is not a round number
edge = lambda b: int(round(b * BAR))
t = np.arange(edge(L)) / SR
Y = np.stack([np.sin(2 * np.pi * 220 * t), np.sin(2 * np.pi * 330 * t)], 1).astype(np.float32) * .3
P = {"reverse": dict(every=4, bars=2), "chop": dict(bars=1, steps=4, order=[0, -1, 3, 2]), "gate": dict(steps="x..x"),
     "freeze": dict(bar=1, beats=4), "half": {}}


@pytest.mark.parametrize("k", sorted(play.KINDS))
def test_same_length_repeatable_and_no_clicks(k):
    a, b = (play.apply(Y.copy(), [dict(kind=k, **P[k])], edge, L) for _ in range(2))
    assert a.shape == Y.shape and np.array_equal(a, b)
    assert np.abs(a).max() < 1.2
    assert np.abs(np.diff(a, axis=0)).max() < 3 * np.abs(np.diff(Y, axis=0)).max()


def test_reverse_only_touches_its_bars():
    a = play.reverse(Y, edge, L, 4, 1)
    assert np.array_equal(a[:edge(3)], Y[:edge(3)]) and not np.array_equal(a[edge(3):edge(4)], Y[edge(3):edge(4)])


def test_chop_rest_is_silent_and_order_is_checked():
    a = play.chop(Y, edge, L, [0, -1, 3, 2], 1, 4)
    assert not a[edge(.25) + 1:edge(.5) - 1].any()
    with pytest.raises(ValueError):
        play.chop(Y, edge, L, [0, 1], 1, 4)


def test_half_is_one_octave_down():
    a = play.half(Y, edge, L)[SR:3 * SR, 0]
    assert abs(np.abs(np.fft.rfft(a)).argmax() / 2 - 110) < 1


def test_freeze_keeps_pitch_and_is_steady():
    a = play.freeze(Y, edge, L, 1, 4)
    assert abs(np.abs(np.fft.rfft(a[SR:3 * SR, 0])).argmax() / 2 - 220) < 2
    r = [np.sqrt(np.mean(a[i:i + SR] ** 2)) for i in range(0, len(a) - SR, SR)]
    assert max(r) / min(r) < 2


def test_unknown_kind():
    with pytest.raises(ValueError):
        play.apply(Y, [dict(kind="nope")], edge, L)
