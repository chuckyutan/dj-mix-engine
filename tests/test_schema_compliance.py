"""Test schema compliance and validation."""
import json
import sys
from pathlib import Path

import pytest

# Add parent to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from dj_mix.engine.mix_config import MixConfig
from dj_mix.engine.template_registry import TemplateRegistry


class TestSchemaLoading:
    """Test that schemas load and parse correctly."""

    def test_core_schema_loads(self):
        """Verify core mix_config schema is valid JSON."""
        schema_path = Path(__file__).parent.parent / 'dj_mix/schemas/mix_config.schema.json'
        assert schema_path.exists(), f"Schema not found: {schema_path}"

        with open(schema_path) as f:
            schema = json.load(f)

        assert schema['$schema'] == 'http://json-schema.org/draft-07/schema#'
        assert 'properties' in schema
        assert 'metadata' in schema['properties']
        assert 'tracks' in schema['properties']
        assert 'recipe' in schema['properties']

    def test_all_template_schemas_load(self):
        """Verify all template-specific schemas load correctly."""
        templates = TemplateRegistry.list_templates()

        for template_name in templates.keys():
            schema = TemplateRegistry.get_schema(template_name)
            assert schema is not None
            assert '$schema' in schema
            assert 'properties' in schema
            print(f"✓ {template_name} schema loads")

    def test_template_registry_initialized(self):
        """Verify template registry has all expected templates."""
        expected_templates = [
            'tension_build_with_texturize',
            'simple_crossfade',
            'bass_swap_crossfade',
            'overlay_blend',
            'phrase_transition',
        ]

        templates = TemplateRegistry.list_templates()
        for expected in expected_templates:
            assert expected in templates, f"Missing template: {expected}"
            print(f"✓ Template registered: {expected}")


class TestMixConfigParsing:
    """Test MixConfig data class."""

    def test_mixconfig_from_dict_basic(self):
        """Test creating MixConfig from dict."""
        config_dict = {
            'metadata': {
                'id': 'test_20260605',
                'version': 'v01',
                'template': 'tension_build_with_texturize',
                'created_ts': '2026-06-05T00:00:00',
            },
            'tracks': {
                'a': {'path': '/tmp/a.flac'},
                'b': {'path': '/tmp/b.flac'},
            },
            'recipe': {
                'sr': 44100,
                'silence': {'bars': 0.5},
            },
        }

        config = MixConfig.from_dict(config_dict)
        assert config.metadata.id == 'test_20260605'
        assert config.metadata.version == 'v01'
        assert config.tracks['a'].path == '/tmp/a.flac'
        assert config.recipe['sr'] == 44100

    def test_mixconfig_roundtrip(self):
        """Test dict → MixConfig → dict roundtrip."""
        original = {
            'metadata': {
                'id': 'test_roundtrip',
                'version': 'v01',
                'template': 'tension_build_with_texturize',
                'created_ts': '2026-06-05T00:00:00',
                'parent_version': None,
                'notes': 'Test config',
            },
            'tracks': {
                'a': {'path': '/tmp/a.flac'},
                'b': {'path': '/tmp/b.flac'},
            },
            'recipe': {
                'sr': 44100,
                'output_bits': 24,
                'silence': {'bars': 0.5},
            },
        }

        config = MixConfig.from_dict(original)
        regenerated = config.to_dict()

        assert regenerated['metadata']['id'] == original['metadata']['id']
        assert regenerated['recipe']['sr'] == original['recipe']['sr']
        print("✓ MixConfig roundtrip successful")


class TestSchemaValidation:
    """Test recipe validation against schemas."""

    def test_tension_build_valid_recipe(self):
        """Test that a valid tension_build recipe passes validation."""
        recipe = {
            'sr': 44100,
            'output_bits': 24,
            'a_ramp': {
                'enabled': True,
                'start_src_s': 60.0,
                'end_src_s': 250.0,
            },
            'a_tension': {
                'bars': 24,
                'cut_src_s': 356.0,
                'texturize': {
                    'lpf_start_hz': 22000.0,
                    'lpf_end_hz': 1500.0,
                    'reverb_wet_curve': [0.0, 0.25],
                },
            },
            'b_breakdown': {
                'start_in_src_s': 4.36,
            },
            'master': {
                'limiter_threshold_db': -1.0,
            },
        }

        # Should not raise
        TemplateRegistry.validate('tension_build_with_texturize', recipe)
        print("✓ Valid tension_build recipe passes validation")

    def test_tension_build_invalid_recipe_missing_required(self):
        """Test that missing required fields fail validation."""
        recipe = {
            'sr': 44100,
            # Missing a_ramp, a_tension, b_breakdown, master
        }

        with pytest.raises(Exception):  # jsonschema.ValidationError
            TemplateRegistry.validate('tension_build_with_texturize', recipe)

        print("✓ Invalid recipe (missing required) correctly rejected")

    def test_recipe_with_invalid_sr(self):
        """Test that invalid sample rate is rejected."""
        recipe = {
            'sr': 96000,  # Not in [44100, 48000]
            'a_ramp': {'enabled': False},
            'a_tension': {
                'bars': 24,
                'cut_src_s': 356.0,
                'texturize': {
                    'lpf_start_hz': 22000.0,
                    'lpf_end_hz': 1500.0,
                    'reverb_wet_curve': [0.0, 0.25],
                },
            },
            'b_breakdown': {'start_in_src_s': 0.0},
            'master': {'limiter_threshold_db': -1.0},
        }

        with pytest.raises(Exception):
            TemplateRegistry.validate('tension_build_with_texturize', recipe)

        print("✓ Invalid sr correctly rejected")


if __name__ == '__main__':
    # Run tests manually
    test = TestSchemaLoading()
    test.test_core_schema_loads()
    test.test_all_template_schemas_load()
    test.test_template_registry_initialized()

    test2 = TestMixConfigParsing()
    test2.test_mixconfig_from_dict_basic()
    test2.test_mixconfig_roundtrip()

    test3 = TestSchemaValidation()
    test3.test_tension_build_valid_recipe()

    print("\n✓ All basic tests passed!")
