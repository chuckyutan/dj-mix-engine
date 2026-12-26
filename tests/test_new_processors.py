"""Tests for the processors added to retire custom build scripts.

Audio-free tests: event generation, modulation curves, registry/schema wiring,
and validation of the previously script-dependent final recipes.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from dj_mix.engine.processors.grid_chop_transition_processor import (  # noqa: E402
    generate_chop_events,
)
from dj_mix.engine.template_registry import TemplateRegistry  # noqa: E402
from dj_mix.rendering.dsp import tremolo_curve  # noqa: E402

GRID_BEAT = 60.0 / 66.0
DK_SRCS = [0.00, 1.486, 3.506, 5.921, 8.313, 10.728, 13.119, 15.511, 17.926,
           20.317, 22.732, 25.0]


def _script_events():
    """Reference implementation the generated events must match."""
    def beat_grid(start_s, end_s, every_beats):
        step = GRID_BEAT * every_beats
        t, result = start_s, []
        while t < end_s:
            result.append(round(t, 4))
            t += step
        return result

    events = []
    for i, t in enumerate(beat_grid(1.8, 20.0, 8)):
        events.append((t, DK_SRCS[i % 12], GRID_BEAT, 0.20 + 0.018 * i))
    for i, t in enumerate(beat_grid(20.0, 40.0, 4)):
        events.append((t, DK_SRCS[(i + 3) % 12], GRID_BEAT, 0.42 + 0.015 * min(i, 8)))
    for i, t in enumerate(beat_grid(40.0, 56.0, 2)):
        events.append((t, DK_SRCS[(i + 6) % 12], GRID_BEAT * 2, 0.58))
    for i, t in enumerate(beat_grid(56.0, 66.0, 1)):
        events.append((t, DK_SRCS[(i + 9) % 12], GRID_BEAT * 2, max(0.62 - 0.04 * i, 0.22)))
    return events


def test_generate_chop_events_matches_v05_script():
    phases = [
        {"start_s": 1.8, "end_s": 20.0, "every_beats": 8, "snippet_beats": 1,
         "gain_start": 0.20, "gain_step": 0.018, "src_index_offset": 0},
        {"start_s": 20.0, "end_s": 40.0, "every_beats": 4, "snippet_beats": 1,
         "gain_start": 0.42, "gain_step": 0.015, "gain_step_cap": 8,
         "src_index_offset": 3},
        {"start_s": 40.0, "end_s": 56.0, "every_beats": 2, "snippet_beats": 2,
         "gain_start": 0.58, "gain_step": 0.0, "src_index_offset": 6},
        {"start_s": 56.0, "end_s": 66.0, "every_beats": 1, "snippet_beats": 2,
         "gain_start": 0.62, "gain_step": -0.04, "gain_min": 0.22,
         "src_index_offset": 9},
    ]
    got = generate_chop_events(66.0, phases, DK_SRCS)
    want = _script_events()
    assert len(got) == len(want)
    for g, w in zip(got, want):
        assert g[0] == pytest.approx(w[0])
        assert g[1] == pytest.approx(w[1])
        assert g[2] == pytest.approx(w[2])
        assert g[3] == pytest.approx(w[3])


def test_tremolo_curve_range_and_endpoints():
    sr = 44100
    n = sr * 2
    curve = tremolo_curve(n, sr, rate_start_hz=4.0, rate_end_hz=12.0,
                          depth_start=0.0, depth_end=0.8)
    assert curve.shape == (n,)
    assert curve.dtype == np.float32
    assert float(curve.max()) <= 1.0 + 1e-6
    assert float(curve.min()) >= 1.0 - 0.8 - 1e-6
    # depth 0 at the start -> no modulation early on
    assert float(np.abs(curve[:100] - 1.0).max()) < 0.01
    # deep modulation by the end
    assert float(curve[-sr // 2:].min()) < 0.35


def test_tremolo_curve_constant_rate():
    sr = 1000
    curve = tremolo_curve(sr, sr, rate_start_hz=2.0, depth_start=0.5)
    # 2 Hz over 1 s -> two full dips
    dips = (curve < 0.55).astype(int)
    n_dip_regions = int(np.count_nonzero(np.diff(dips) == 1))
    assert n_dip_regions == 2


NEW_TEMPLATES = [
    "freeform_transition",
    "custom_freeform",
    "three_track_curve_transition",
    "custom_three_track_curve_transition",
    "three_track_texture_bridge",
    "grid_chop_transition",
    "custom_halftime_grid_chop",
    "bell_loop_transition",
    "custom_bell_loop",
]


@pytest.mark.parametrize("name", NEW_TEMPLATES)
def test_new_templates_registered_with_schema(name):
    assert name in TemplateRegistry.TEMPLATES
    tmpl = TemplateRegistry.TEMPLATES[name]
    assert tmpl["processor"] is not None
    assert (ROOT / "dj_mix" / tmpl["schema_file"]).exists()
    TemplateRegistry.get_schema(name)


FROZEN_RECIPES = sorted(
    str(p.relative_to(ROOT))
    for p in (ROOT / "projects").glob("*/recipes/final/*/v*.json")
    if not p.name.endswith(".delta.json")
)


@pytest.mark.parametrize("recipe_path", FROZEN_RECIPES)
def test_previously_script_dependent_finals_validate(recipe_path):
    """Finalized recipes of these templates on disk validate against their schemas."""
    data = json.loads((ROOT / recipe_path).read_text())
    template = data["metadata"]["template"]
    if template not in NEW_TEMPLATES:
        pytest.skip(f"{template} is covered elsewhere")
    assert template in TemplateRegistry.TEMPLATES, (
        f"{recipe_path}: template {template} not registered"
    )
    TemplateRegistry.validate(template, data["recipe"])
