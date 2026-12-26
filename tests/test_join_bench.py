"""Join bench, locks and the pre-listening check: the parts that need no audio."""
import json
import sys

import numpy as np
import pytest

from dj_mix.mix import ear_check as ec
from dj_mix.mix import join_bench as jb
from dj_mix.mix import join_lock as jl


@pytest.fixture
def spec(tmp_path, monkeypatch):
    monkeypatch.setattr(jl, "ROOT", tmp_path)
    return dict(project="P", tracks=[dict(file=f"{c}.flac") for c in "abc"],
                transitions=[dict(xfade_bars=16, note="x"), dict(xfade_bars=24, note="y")])


def pick(spec, monkeypatch, tmp_path, k=0):
    s = jb.override(spec, k, {"xfade_bars": 48, "track_b": {"warp": "varispeed"}})
    d = jb.bench_dir(spec, k)
    d.mkdir(parents=True)
    (d / "bench.json").write_text(json.dumps(dict(a="a.flac", b="b.flac", candidates=[dict(name="longer", file="-", **jl.current(s, k))])))
    p = tmp_path / "spec.json"
    p.write_text(json.dumps(spec))
    monkeypatch.setattr(sys, "argv", ["x", "pick", "--spec", str(p), "--join", str(k), "--name", "longer", "--why", "natural"])
    jb.main()
    return json.loads(p.read_text())


def test_pick_writes_choice_and_lock_survives_reorder(spec, monkeypatch, tmp_path):
    s = pick(spec, monkeypatch, tmp_path)
    assert s["transitions"][0]["xfade_bars"] == 48 and s["tracks"][1]["warp"] == "varispeed"
    assert s["transitions"][0]["note"] == "x"
    assert jl.broken(s) == []
    s["tracks"].insert(0, dict(file="new.flac"))             # still found by track pair when a track is added before it
    s["transitions"].insert(0, dict(xfade_bars=8))
    assert jl.broken(s) == []
    s["transitions"][1]["note"] = "only the note changes"
    assert jl.broken(s) == []
    s["transitions"][1]["xfade_bars"] = 16
    assert [(k, d) for k, _, d in jl.broken(s)] == [(1, ["xfade_bars"])]


def test_apply_restores_a_rebuilt_spec(spec, monkeypatch, tmp_path):
    pick(spec, monkeypatch, tmp_path)
    k, x, d = jl.broken(spec)[0]                              # as if a build script had regenerated the original form
    assert d == ["xfade_bars", "warp"]
    jb.put(spec, k, x)
    assert jl.broken(spec) == []


def test_calibration_on_past_notes_does_not_regress():
    r = ec.calibrate(ec.load_truth())
    assert not r["abrupt"]["miss"] and not r["cluttered"]["miss"]
    for v in r.values():
        assert len(v["false"]) <= .1 * len(v["clean"])


def test_features_see_a_cut_a_blend_and_a_clash():
    up = lambda t0, t1: np.interp(np.arange(400), [t0, t1], [1e-9, 1])
    one = np.ones((5, 1))
    cut = ec.features(one * (1 - up(198, 202)), one * up(198, 202), 190, 210, 2, 120, 120, "beatmatch")
    slow = ec.features(one * (1 - up(120, 280)), one * up(120, 280), 120, 280, 2, 98.7, 120, "blend")
    assert [k for k, _ in ec.judge(cut)] == ["abrupt"]
    assert [k for k, _ in ec.judge(slow)] == ["cluttered"]
    assert ec.judge({**slow, "tempo": [60, 120]}) == [] and ec.judge({**slow, "tempo": [None, 120]}) == []


def test_bench_stand_in_covers_everything_the_assembler_uses(spec):
    """`make` swaps out dj_mix.rendering.perform; a name missing from the stand-in crashes it."""
    import inspect
    import re

    from dj_mix.mix import assemble_beatmatch as ab
    used = set(re.findall(r"\bperform\.(\w+)", inspect.getsource(ab))) - {"py"}
    with jb.only(spec, 0):
        assert not [n for n in used if not hasattr(ab.perform, n)]
