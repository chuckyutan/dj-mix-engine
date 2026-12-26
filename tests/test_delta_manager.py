"""Test delta management and config reconstruction."""
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dj_mix.runtime.delta_manager import DeltaManager


class TestDeltaComputation:
    """Test delta computation between configs."""

    def test_compute_simple_delta(self):
        """Test computing delta for simple parameter change."""
        old_config = {
            'recipe': {
                'silence': {'bars': 1.0},
                'sr': 44100,
            },
        }

        new_config = {
            'recipe': {
                'silence': {'bars': 0.75},
                'sr': 44100,
            },
        }

        delta = DeltaManager.compute_delta(old_config, new_config)

        assert 'recipe.silence.bars' in delta
        assert delta['recipe.silence.bars']['from'] == 1.0
        assert delta['recipe.silence.bars']['to'] == 0.75
        assert 'recipe.sr' not in delta  # Unchanged
        print("✓ Simple delta computed correctly")

    def test_compute_multi_level_delta(self):
        """Test delta with nested structure changes."""
        old_config = {
            'recipe': {
                'a_tension': {
                    'texturize': {
                        'lpf_start_hz': 22000.0,
                        'lpf_end_hz': 1500.0,
                        'reverb_wet_curve': [0.0, 0.25],
                    },
                },
            },
        }

        new_config = {
            'recipe': {
                'a_tension': {
                    'texturize': {
                        'lpf_start_hz': 22000.0,
                        'lpf_end_hz': 1200.0,
                        'reverb_wet_curve': [0.0, 0.4],
                    },
                },
            },
        }

        delta = DeltaManager.compute_delta(old_config, new_config)

        assert 'recipe.a_tension.texturize.lpf_end_hz' in delta
        assert delta['recipe.a_tension.texturize.lpf_end_hz']['from'] == 1500.0
        assert delta['recipe.a_tension.texturize.lpf_end_hz']['to'] == 1200.0

        # This one is tricky: list comparison
        assert 'recipe.a_tension.texturize.reverb_wet_curve' in delta
        print("✓ Multi-level delta computed correctly")

    def test_empty_delta(self):
        """Test that identical configs produce empty delta."""
        config = {
            'recipe': {
                'silence': {'bars': 0.5},
                'sr': 44100,
            },
        }

        delta = DeltaManager.compute_delta(config, config)
        assert len(delta) == 0
        print("✓ Identical configs produce empty delta")


class TestDeltaApplication:
    """Test applying deltas to configs."""

    def test_apply_simple_delta(self):
        """Test applying a simple parameter change delta."""
        base_config = {
            'recipe': {
                'silence': {'bars': 1.0},
                'sr': 44100,
            },
        }

        delta = {
            'recipe.silence.bars': {'from': 1.0, 'to': 0.75},
        }

        result = DeltaManager._apply_delta(base_config, delta)

        assert result['recipe']['silence']['bars'] == 0.75
        assert result['recipe']['sr'] == 44100  # Unchanged
        print("✓ Simple delta applied correctly")

    def test_apply_multi_change_delta(self):
        """Test applying delta with multiple changes."""
        base_config = {
            'recipe': {
                'silence': {'bars': 1.0},
                'b_breakdown': {'hpf_hold_hz': 700.0},
                'sr': 44100,
            },
        }

        delta = {
            'recipe.silence.bars': {'from': 1.0, 'to': 0.75},
            'recipe.b_breakdown.hpf_hold_hz': {'from': 700.0, 'to': 600.0},
        }

        result = DeltaManager._apply_delta(base_config, delta)

        assert result['recipe']['silence']['bars'] == 0.75
        assert result['recipe']['b_breakdown']['hpf_hold_hz'] == 600.0
        print("✓ Multi-change delta applied correctly")

    def test_apply_null_delta(self):
        """Test applying delta that deletes a field."""
        base_config = {
            'recipe': {
                'a_fadeout': {'bars': 4, 'peak_boost_db': 2.0},
            },
        }

        delta = {
            'recipe.a_fadeout.peak_boost_db': {'from': 2.0, 'to': None},
        }

        result = DeltaManager._apply_delta(base_config, delta)

        assert 'peak_boost_db' not in result['recipe']['a_fadeout']
        assert result['recipe']['a_fadeout']['bars'] == 4  # Unchanged
        print("✓ Null delta (deletion) applied correctly")


class TestDeltaStorage:
    """Test saving and loading deltas."""

    def test_save_and_load_delta(self):
        """Test round-trip: save delta, load, reconstruct config."""
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = DeltaManager(tmpdir)

            # Create and save base config
            base_config = {
                'metadata': {
                    'id': 'test_config',
                    'version': 'v01',
                    'template': 'tension_build_with_texturize',
                    'created_ts': '2026-06-05T00:00:00',
                    'parent_version': None,
                },
                'recipe': {
                    'silence': {'bars': 1.0},
                    'sr': 44100,
                },
            }

            manager.save_full_config('test_config', 'v01', base_config)

            # Create and save delta
            delta_dict = {
                'recipe.silence.bars': {'from': 1.0, 'to': 0.75},
            }

            manager.save_delta(
                'test_config',
                'v02',
                'v01',
                delta_dict,
                notes='Shortened silence',
            )

            # Reconstruct v02
            reconstructed = manager.load_full_config('test_config', 'v02')

            assert reconstructed['recipe']['silence']['bars'] == 0.75
            assert reconstructed['metadata']['version'] == 'v02'
            print("✓ Save and load delta round-trip successful")

    def test_delta_chain_reconstruction(self):
        """Test reconstructing config from multi-level delta chain."""
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = DeltaManager(tmpdir)

            # Base: v01
            v01 = {
                'metadata': {
                    'id': 'chain_test',
                    'version': 'v01',
                    'template': 'tension_build_with_texturize',
                    'created_ts': '2026-06-05T00:00:00',
                    'parent_version': None,
                },
                'recipe': {
                    'silence': {'bars': 1.0},
                    'b_breakdown': {'hpf_hold_hz': 700.0},
                },
            }
            manager.save_full_config('chain_test', 'v01', v01)

            # v02: change silence
            delta_v02 = {
                'recipe.silence.bars': {'from': 1.0, 'to': 0.75},
            }
            manager.save_delta('chain_test', 'v02', 'v01', delta_v02)

            # v03: change HPF
            delta_v03 = {
                'recipe.b_breakdown.hpf_hold_hz': {'from': 700.0, 'to': 600.0},
            }
            manager.save_delta('chain_test', 'v03', 'v02', delta_v03)

            # Reconstruct v03 (should walk v01 → v02 → v03)
            v03 = manager.load_full_config('chain_test', 'v03')

            assert v03['recipe']['silence']['bars'] == 0.75  # From v02 delta
            assert v03['recipe']['b_breakdown']['hpf_hold_hz'] == 600.0  # From v03 delta
            print("✓ Multi-level delta chain reconstructs correctly")


class TestDeltaSummary:
    """Test human-readable delta summaries."""

    def test_print_delta_summary(self, capsys=None):
        """Test that delta summary is human-readable."""
        with tempfile.TemporaryDirectory() as tmpdir:
            manager = DeltaManager(tmpdir)

            # Save base
            base = {
                'metadata': {
                    'id': 'summary_test',
                    'version': 'v01',
                    'template': 'tension_build_with_texturize',
                    'created_ts': '2026-06-05T00:00:00',
                    'parent_version': None,
                },
                'recipe': {'silence': {'bars': 1.0}},
            }
            manager.save_full_config('summary_test', 'v01', base)

            # Save delta
            delta = {
                'recipe.silence.bars': {'from': 1.0, 'to': 0.75},
            }
            manager.save_delta(
                'summary_test',
                'v02',
                'v01',
                delta,
                notes='Shortened silence',
            )

            # Print summary
            manager.print_delta_summary('summary_test', 'v02')
            print("✓ Delta summary prints successfully")


def test_legacy_config_json_loads_without_a_delta(tmp_path):
    config_dir = tmp_path / "track_a_to_track_b"
    config_dir.mkdir()
    (config_dir / "config.json").write_text(json.dumps({"metadata": {"version": "v01"}}))
    config = DeltaManager(tmp_path).load_full_config("track_a_to_track_b", "v01")
    assert config["metadata"]["version"] == "v01"
