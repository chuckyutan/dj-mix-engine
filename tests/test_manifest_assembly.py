"""Tests for assemble_from_manifest()."""
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from dj_mix.rendering.assembler import assemble_from_manifest

SR = 8000
XFADE_S = 0.1


def _tone(path: Path, freq: float = 440.0, seconds: float = 1.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.linspace(0, seconds, int(SR * seconds), dtype=np.float32)
    tone = (0.3 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    sf.write(str(path), np.stack([tone, tone], axis=1), SR, subtype="PCM_16")
    return path


def _recipe(path: Path, track_a: Path, track_b: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "metadata": {"id": path.parent.name, "version": "v01", "template": "simple_crossfade"},
        "tracks": {
            "a": {"path": str(track_a)},
            "b": {"path": str(track_b)},
        },
        "recipe": {
            "sr": SR,
            "output_bits": 16,
            "a_transition_start_s": 0.5,
            "b_start_src_s": 0.0,
            "xfade_s": XFADE_S,
        },
    }))
    return path


def _manifest(path: Path, transitions: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "schema_version": 1,
        "project": "Test",
        "tracks": [],
        "transitions": transitions,
    }))
    return path


def test_manifest_two_transitions(tmp_path):
    tracks = tmp_path / "tracks"
    t1 = _tone(tracks / "a.flac", 220)
    t2 = _tone(tracks / "b.flac", 330)
    t3 = _tone(tracks / "c.flac", 440)

    recipes = tmp_path / "recipes"
    _recipe(recipes / "a_to_b" / "v01.json", t1, t2)
    _recipe(recipes / "b_to_c" / "v01.json", t2, t3)

    manifest = _manifest(tmp_path / "manifest.json", [
        {"from_track": "A", "to_track": "B",
         "recipe": "recipes/a_to_b/v01.json"},
        {"from_track": "B", "to_track": "C",
         "recipe": "recipes/b_to_c/v01.json"},
    ])

    out = tmp_path / "mix.flac"
    result = assemble_from_manifest(
        manifest, out,
        project_root=tmp_path,
        sr=SR,
        skip_fingerprint_check=True,
    )

    assert Path(result.output_path).is_file()
    audio, sr_out = sf.read(str(out), dtype="float32", always_2d=True)
    assert sr_out == SR
    # 3 tracks × 1s each, overlapping by XFADE_S at each junction → ~2.8s
    assert result.duration_s == pytest.approx(3.0 - 2 * 0.5, abs=0.2)


def test_manifest_flac_only_skipped(tmp_path):
    tracks = tmp_path / "tracks"
    t1 = _tone(tracks / "a.flac", 220)
    t2 = _tone(tracks / "b.flac", 330)

    _recipe(tmp_path / "recipes" / "a_to_b" / "v01.json", t1, t2)

    manifest = _manifest(tmp_path / "manifest.json", [
        {"from_track": "A", "to_track": "B",
         "recipe": "recipes/a_to_b/v01.json"},
        {"from_track": "B", "to_track": "C",
         "recipe": None,
         "flac_fallback": "renders/final/b_to_c.flac"},
    ])

    out = tmp_path / "mix.flac"
    result = assemble_from_manifest(
        manifest, out,
        project_root=tmp_path,
        sr=SR,
        skip_fingerprint_check=True,
    )
    # Mix assembles successfully; FLAC-only transition is skipped with a warning.
    assert Path(result.output_path).is_file()


def test_manifest_missing_recipe_raises(tmp_path):
    manifest = _manifest(tmp_path / "manifest.json", [
        {"from_track": "A", "to_track": "B",
         "recipe": "recipes/nonexistent/v01.json"},
    ])
    with pytest.raises(FileNotFoundError, match="Recipe not found"):
        assemble_from_manifest(
            manifest, tmp_path / "mix.flac",
            project_root=tmp_path,
            sr=SR,
            skip_fingerprint_check=True,
        )


def test_manifest_3track_recipe_segment(tmp_path):
    """3-track recipe with recipe_segment='a_to_b' is split and assembled."""
    tracks = tmp_path / "tracks"
    t1 = _tone(tracks / "a.flac", 220)
    t2 = _tone(tracks / "b.flac", 330)
    t3 = _tone(tracks / "c.flac", 440)

    rec_path = tmp_path / "recipes" / "abc" / "v01.json"
    rec_path.parent.mkdir(parents=True)
    rec_path.write_text(json.dumps({
        "metadata": {"id": "abc", "version": "v01", "template": "three_track"},
        "tracks": {
            "a": {"path": str(t1)},
            "b": {"path": str(t2)},
            "c": {"path": str(t3)},
        },
        "recipe": {
            "sr": SR,
            "a_to_b": {
                "a_transition_start_s": 0.5,
                "b_start_src_s": 0.0,
                "xfade_s": XFADE_S,
            },
            "b_to_c": {
                "b_transition_start_s": 0.5,
                "c_start_src_s": 0.0,
                "xfade_s": XFADE_S,
            },
        },
    }))

    manifest = _manifest(tmp_path / "manifest.json", [
        {"from_track": "A", "to_track": "B",
         "recipe": "recipes/abc/v01.json", "recipe_segment": "a_to_b"},
        {"from_track": "B", "to_track": "C",
         "recipe": "recipes/abc/v01.json", "recipe_segment": "b_to_c"},
    ])

    out = tmp_path / "mix.flac"
    result = assemble_from_manifest(
        manifest, out,
        project_root=tmp_path,
        sr=SR,
        skip_fingerprint_check=True,
    )
    assert Path(result.output_path).is_file()
    assert result.duration_s > 0


def test_resampled_tracks_stay_stereo(tmp_path):
    """A track at another sample rate must keep its left and right channels."""
    file_sr = 48000
    t = np.arange(file_sr) / file_sr
    left, right = 0.3 * np.sin(2 * np.pi * 220 * t), 0.3 * np.sin(2 * np.pi * 550 * t)
    paths = [tmp_path / "tracks" / f"{n}.flac" for n in "ab"]
    paths[0].parent.mkdir()
    for p in paths:
        sf.write(str(p), np.stack([left, right], axis=1), file_sr)
    _recipe(tmp_path / "r.json", *paths)
    manifest = _manifest(tmp_path / "manifest.json", [
        {"from_track": "A", "to_track": "B", "recipe": "r.json"}])

    out = tmp_path / "mix.flac"
    assemble_from_manifest(manifest, out, project_root=tmp_path, sr=44100,
                           skip_fingerprint_check=True)

    y, sr = sf.read(str(out), always_2d=True)
    head = y[: int(0.4 * sr)]  # track A alone
    freqs = np.fft.rfftfreq(len(head), 1 / sr)
    peaks = [freqs[np.abs(np.fft.rfft(head[:, ch])).argmax()] for ch in (0, 1)]
    assert peaks == pytest.approx([220, 550], abs=5)


def _bursts(path: Path, offset: float) -> Path:
    """1 s of silence with one tone per 0.1 s, so output position reveals source position."""
    path.parent.mkdir(parents=True, exist_ok=True)
    n = int(0.1 * SR)
    t = np.arange(n) / SR
    y = np.concatenate([0.3 * np.sin(2 * np.pi * (offset + 100 * k) * t) for k in range(20)])
    sf.write(str(path), np.stack([y, y], axis=1), SR, subtype="PCM_24")
    return path


def _source_time(y: np.ndarray, at_s: float, offset: float) -> float:
    """Which 0.1 s slot of the source is sounding at output time at_s."""
    a = int(round(at_s * SR))
    seg = y[a:a + int(0.1 * SR), 0]
    f = np.fft.rfftfreq(len(seg), 1 / SR)[np.abs(np.fft.rfft(seg)).argmax()]
    return round((f - offset) / 100) / 10


@pytest.mark.parametrize("relative", [False, True])
def test_middle_track_starts_at_b_start_src_s(tmp_path, relative):
    """Every track, not just the last, starts where its recipe says.

    relative=False: a_transition_start_s is source time (hand-written recipes).
    relative=True: a_start_src_s is present, so it counts from that trimmed start
    (gen_recipes.py).
    """
    tr = [_bursts(tmp_path / "tracks" / f"{n}.flac", 200.0) for n in "abc"]
    starts = [0.3, 0.6, 0.4]           # where each track begins, in source time
    if not relative:
        starts[0] = 0.0                # only a_start_src_s can trim the first track
    played = 0.8                       # each track runs this long before the next enters
    entries = []
    for i in (0, 1):
        p = _recipe(tmp_path / f"r{i}.json", tr[i], tr[i + 1])
        d = json.loads(p.read_text())
        d["recipe"]["b_start_src_s"] = starts[i + 1]
        d["recipe"]["a_transition_start_s"] = played + (0.0 if relative else starts[i])
        if relative:
            d["recipe"]["a_start_src_s"] = starts[i]
        p.write_text(json.dumps(d))
        entries.append({"from_track": str(i), "to_track": str(i + 1), "recipe": p.name})
    out = tmp_path / "mix.flac"
    res = assemble_from_manifest(_manifest(tmp_path / "manifest.json", entries), out,
                                 project_root=tmp_path, sr=SR, skip_fingerprint_check=True)
    y, _ = sf.read(str(out), always_2d=True)
    for i, start in enumerate(starts):
        for into in (0.3, 0.6):        # clear of the crossfades
            assert _source_time(y, i * played + into, 200.0) == pytest.approx(start + into)
    assert res.duration_s == pytest.approx(2 * played + 2.0 - starts[2], abs=0.01)


@pytest.mark.parametrize("change, message", [
    ({"a_transition_start_s": 0.2}, "before"),
    ({"a_start_src_s": 0.1}, "a_start_src_s"),
])
def test_impossible_start_times_are_rejected(tmp_path, change, message):
    tr = [_bursts(tmp_path / "tracks" / f"{n}.flac", 200.0) for n in "abc"]
    entries = []
    for i, extra in enumerate([{"b_start_src_s": 0.4}, change]):
        p = _recipe(tmp_path / f"r{i}.json", tr[i], tr[i + 1])
        d = json.loads(p.read_text())
        d["recipe"].update(extra)
        p.write_text(json.dumps(d))
        entries.append({"from_track": str(i), "to_track": str(i + 1), "recipe": p.name})
    with pytest.raises(ValueError, match=message):
        assemble_from_manifest(_manifest(tmp_path / "manifest.json", entries), tmp_path / "m.flac",
                               project_root=tmp_path, sr=SR, skip_fingerprint_check=True)


def test_energy_arc_follows_a_trimmed_track(tmp_path, monkeypatch):
    """Analysis bar times are source times; a trimmed head must shift them."""
    import dj_mix.rendering.assembler as asm
    tr = [_bursts(tmp_path / "tracks" / f"{n}.flac", 200.0) for n in "ab"]
    (tmp_path / "analysis").mkdir()
    (tmp_path / "analysis" / "b.json").write_text(json.dumps(
        {"rms_bar_db": [-20, -21, -22], "bar_times_s": [0.0, 0.5, 1.0]}))
    p = _recipe(tmp_path / "r.json", *tr)
    d = json.loads(p.read_text())
    d["recipe"]["b_start_src_s"] = 0.4
    p.write_text(json.dumps(d))
    seen = {}

    def spy(**kw):
        seen.update(kw)
        return np.ones(kw["total_samples"], dtype=np.float32)

    monkeypatch.setattr(asm, "energy_arc_curve", spy)
    assemble_from_manifest(
        _manifest(tmp_path / "manifest.json", [{"from_track": "A", "to_track": "B", "recipe": "r.json"}]),
        tmp_path / "m.flac", project_root=tmp_path, sr=SR, skip_fingerprint_check=True)
    assert seen["bar_times_s"] == pytest.approx([0.6, 1.1])   # B enters at 0.5 s
    assert seen["bar_rms_db"] == [-21, -22]


def test_start_does_not_carry_over_a_skipped_transition():
    """After a FLAC-only gap, the next recipe's A is a different track."""
    from dj_mix.rendering.assembler import _build_slots
    rec = lambda a, b, start: {"tracks": {"a": {"path": a}, "b": {"path": b}},
                               "recipe": {"a_transition_start_s": 50, "b_start_src_s": start, "xfade_s": 5}}
    slots = _build_slots([rec("a", "b", 10.0), rec("c", "d", 0.0)])
    assert [(str(p), start, trans) for p, start, trans, _ in slots] == [
        ("a", 0.0, 50.0), ("c", 0.0, 50.0), ("d", 0.0, 1e9)]
