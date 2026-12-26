import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from dj_mix.runtime.finalizer import MixFinalizer


def _tiny_flac(path: Path, seconds: float = 0.1, freq: float = 440.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    sr = 8000
    t = np.linspace(0, seconds, int(sr * seconds), dtype=np.float32)
    tone = (0.5 * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    sf.write(str(path), np.stack([tone, tone], axis=1), sr, subtype="PCM_16")
    return path


def _write_recipe(path: Path, *, template: str = "simple_crossfade",
                  tracks: dict | None = None, recipe: dict | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "metadata": {"id": path.parent.name, "version": "v03", "template": template},
        "tracks": tracks or {},
        "recipe": recipe or {},
    }))
    return path


def test_finalize_moves_audio_and_snapshots_recipe(tmp_path):
    audio = tmp_path / "projects/demo/renders/candidates/active/test.flac"
    audio.parent.mkdir(parents=True)
    audio.write_bytes(b"fake audio")
    recipe = _write_recipe(tmp_path / "projects/demo/recipes/active/test_mix/config.json")

    result = MixFinalizer(tmp_path, project="demo").finalize(audio, recipe, final_name="test_final.flac")

    final_audio = tmp_path / "projects/demo/renders/final/test_final.flac"
    snapshot = tmp_path / "projects/demo/recipes/final/test_mix/v03.json"
    assert not audio.exists()
    assert final_audio.read_bytes() == b"fake audio"
    assert json.loads(snapshot.read_text())["metadata"]["status"] == "final"
    assert result["audio_path"] == str(final_audio)
    assert '"event": "finalized"' in (
        tmp_path / "data/finalized_mixes.jsonl"
    ).read_text()


def test_finalize_rejects_different_existing_audio(tmp_path):
    audio = tmp_path / "candidate.flac"
    audio.write_bytes(b"new")
    destination = tmp_path / "projects/demo/renders/final/final.flac"
    destination.parent.mkdir(parents=True)
    destination.write_bytes(b"old")
    recipe = _write_recipe(tmp_path / "recipes/x/config.json")

    with pytest.raises(FileExistsError):
        MixFinalizer(tmp_path, project="demo").finalize(audio, recipe, final_name="final.flac")


def test_finalize_rejects_unregistered_template(tmp_path):
    audio = tmp_path / "candidate.flac"
    audio.write_bytes(b"audio")
    recipe = _write_recipe(tmp_path / "recipes/y/config.json",
                           template="my_adhoc_template")

    with pytest.raises(ValueError, match="no registered processor"):
        MixFinalizer(tmp_path, project="demo").finalize(audio, recipe)
    # Audio must not have been moved by a failed finalize.
    assert audio.exists()


def test_finalize_allows_unregistered_template_with_flag(tmp_path):
    audio = tmp_path / "candidate.flac"
    audio.write_bytes(b"audio")
    recipe = _write_recipe(tmp_path / "recipes/y2/config.json",
                           template="my_adhoc_template")

    result = MixFinalizer(tmp_path, project="demo").finalize(
        audio, recipe, allow_unregistered_template=True,
    )
    assert Path(result["recipe_path"]).exists()


def test_finalize_rejects_tracks_outside_used(tmp_path):
    audio = tmp_path / "candidate.flac"
    audio.write_bytes(b"audio")
    src = _tiny_flac(tmp_path / "projects/demo/tracks/considering/somealbum/a.flac")
    recipe = _write_recipe(tmp_path / "recipes/z/config.json",
                           tracks={"a": {"path": str(src)}})

    with pytest.raises(ValueError, match="outside tracks/used"):
        MixFinalizer(tmp_path, project="demo").finalize(audio, recipe)
    assert audio.exists()


def test_finalize_promotes_tracks_and_stamps_fingerprints(tmp_path):
    audio = tmp_path / "candidate.flac"
    audio.write_bytes(b"audio")
    src = _tiny_flac(tmp_path / "projects/demo/tracks/considering/somealbum/a.flac")
    recipe = _write_recipe(tmp_path / "recipes/promo/config.json",
                           tracks={"a": {"path": str(src)}})

    result = MixFinalizer(tmp_path, project="demo").finalize(audio, recipe, promote_tracks=True)

    frozen = json.loads(Path(result["recipe_path"]).read_text())
    promoted = Path(frozen["tracks"]["a"]["path"])
    assert promoted == tmp_path / "projects/demo/tracks/used/a.flac"
    assert promoted.exists()
    # Source copy stays where it was; the frozen recipe points at used/.
    assert src.exists()
    # Fingerprints stamped at freeze time.
    assert frozen["tracks"]["a"]["sha256_prefix"]
    assert frozen["tracks"]["a"]["duration_s"] > 0


def test_finalize_rejects_stale_fingerprint(tmp_path):
    audio = tmp_path / "candidate.flac"
    audio.write_bytes(b"audio")
    src = _tiny_flac(tmp_path / "projects/demo/tracks/used/a.flac")
    recipe = _write_recipe(
        tmp_path / "recipes/stale/config.json",
        tracks={"a": {"path": str(src), "duration_s": 0.1,
                      "sha256_prefix": "deadbeefdeadbeef"}},
    )

    with pytest.raises(ValueError, match="fingerprint mismatch"):
        MixFinalizer(tmp_path, project="demo").finalize(audio, recipe)


def test_verify_render_passes_when_recipe_reproduces_audio(tmp_path, monkeypatch):
    sr_audio = _tiny_flac(tmp_path / "approved.flac", freq=330.0)
    track = _tiny_flac(tmp_path / "projects/demo/tracks/used/a.flac")
    recipe = _write_recipe(
        tmp_path / "recipes/verify_ok/config.json",
        tracks={"a": {"path": str(track)}, "b": {"path": str(track)}},
        recipe={"sr": 44100, "a_transition_start_s": 0.05},
    )

    from dj_mix.engine.template_registry import TemplateRegistry

    class FakeResult:
        def __init__(self, output_path):
            self.output_path = output_path
            self.duration_sec = 0.1

    def fake_instantiate(config):
        # "Re-render" by emitting the approved audio exactly.
        out = Path(config.recipe["output_path"])
        data, sr = sf.read(str(sr_audio), dtype="float32")
        sf.write(str(out), data, sr, subtype="PCM_16")
        return FakeResult(out)

    monkeypatch.setattr(TemplateRegistry, "instantiate", staticmethod(fake_instantiate))

    result = MixFinalizer(tmp_path, project="demo").finalize(sr_audio, recipe, verify_render=True)
    assert Path(result["recipe_path"]).exists()


def test_verify_render_fails_on_mismatch(tmp_path, monkeypatch):
    approved = _tiny_flac(tmp_path / "approved.flac", freq=330.0)
    different = _tiny_flac(tmp_path / "different.flac", freq=550.0)
    track = _tiny_flac(tmp_path / "projects/demo/tracks/used/a.flac")
    recipe = _write_recipe(
        tmp_path / "recipes/verify_ng/config.json",
        tracks={"a": {"path": str(track)}, "b": {"path": str(track)}},
        recipe={"sr": 44100, "a_transition_start_s": 0.05},
    )

    from dj_mix.engine.template_registry import TemplateRegistry

    class FakeResult:
        def __init__(self, output_path):
            self.output_path = output_path
            self.duration_sec = 0.1

    def fake_instantiate(config):
        out = Path(config.recipe["output_path"])
        data, sr = sf.read(str(different), dtype="float32")
        sf.write(str(out), data, sr, subtype="PCM_16")
        return FakeResult(out)

    monkeypatch.setattr(TemplateRegistry, "instantiate", staticmethod(fake_instantiate))

    with pytest.raises(RuntimeError, match="verify-render failed"):
        MixFinalizer(tmp_path, project="demo").finalize(approved, recipe, verify_render=True)
    assert approved.exists()


def _write_3track_recipe(path: Path, track_a: Path, track_b: Path, track_c: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({
        "metadata": {
            "id": "foo_bar_baz_20260613",
            "version": "v02",
            "template": "three_track_texture_bridge",
        },
        "tracks": {
            "a": {"path": str(track_a)},
            "b": {"path": str(track_b)},
            "c": {"path": str(track_c)},
        },
        "recipe": {
            "sr": 48000,
            "output_bits": 24,
            "a_to_b": {
                "a_transition_start_s": 250.0,
                "b_start_src_s": 10.0,
                "xfade_s": 30.0,
                "a_gain_curve": [[0.0, 1.0], [1.0, 0.0]],
                "b_gain_curve": [[0.0, 0.0], [1.0, 1.0]],
            },
            "b_to_c": {
                "b_transition_start_s": 370.0,
                "c_start_src_s": 5.0,
                "xfade_s": 20.0,
                "b_gain_curve": [[0.0, 1.0], [1.0, 0.0]],
                "c_gain_curve": [[0.0, 0.0], [1.0, 1.0]],
                "b_hpf_curve_hz": [[0.0, 30.0], [1.0, 800.0]],
            },
        },
    }))
    return path


def test_finalize_3track_splits_into_two_recipes(tmp_path):
    used = tmp_path / "projects/demo/tracks/used"
    used.mkdir(parents=True)
    track_a = _tiny_flac(used / "track_a.flac")
    track_b = _tiny_flac(used / "track_b.flac")
    track_c = _tiny_flac(used / "track_c.flac")

    audio = tmp_path / "projects/demo/renders/candidates/active/combo.flac"
    _tiny_flac(audio)
    recipe = _write_3track_recipe(
        tmp_path / "projects/demo/recipes/active/foo_bar_baz/config.json",
        track_a, track_b, track_c,
    )

    result = MixFinalizer(tmp_path, project="demo").finalize(
        audio, recipe, skip_track_location_check=True,
    )

    # Both split recipes are frozen.
    assert len(result["recipe_paths"]) == 2
    a_to_b_path = next(p for p in result["recipe_paths"] if "_a_to_b" in p)
    b_to_c_path = next(p for p in result["recipe_paths"] if "_b_to_c" in p)

    a_to_b = json.loads(Path(a_to_b_path).read_text())
    b_to_c = json.loads(Path(b_to_c_path).read_text())

    # A→B: tracks are a and b, recipe has standard 2-track keys.
    assert set(a_to_b["tracks"].keys()) == {"a", "b"}
    assert str(track_a) in a_to_b["tracks"]["a"]["path"]
    assert "a_transition_start_s" in a_to_b["recipe"]
    assert "a_to_b" not in a_to_b["recipe"]

    # B→C: tracks are b and c; b_* remapped to a_*, c_* to b_*.
    assert set(b_to_c["tracks"].keys()) == {"a", "b"}
    assert str(track_b) in b_to_c["tracks"]["a"]["path"]
    assert str(track_c) in b_to_c["tracks"]["b"]["path"]
    assert "a_transition_start_s" in b_to_c["recipe"]
    assert "b_transition_start_s" not in b_to_c["recipe"]
    assert "a_hpf_curve_hz" in b_to_c["recipe"]   # b_hpf_curve_hz → a_hpf_curve_hz
    assert "b_hpf_curve_hz" not in b_to_c["recipe"]  # no c_hpf_curve_hz in test data
    assert "b_to_c" not in b_to_c["recipe"]

    # Metadata.
    assert a_to_b["metadata"]["id"] == "foo_bar_baz_20260613_a_to_b"
    assert b_to_c["metadata"]["id"] == "foo_bar_baz_20260613_b_to_c"
    assert a_to_b["metadata"]["split_from"] == "foo_bar_baz_20260613"
    assert a_to_b["metadata"]["status"] == "final"

    # Splice is auto-derived for a→b.
    assert "splice" in a_to_b
    assert a_to_b["splice"]["a_out_s"] == pytest.approx(280.0)

    # Original audio is moved to final.
    assert not audio.exists()
    assert result["split_from_3track"] == "foo_bar_baz_20260613"
