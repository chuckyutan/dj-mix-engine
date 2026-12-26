"""Template registry and dispatcher for mix recipes."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict

try:
    import jsonschema
    HAS_JSONSCHEMA = True
except ImportError:
    HAS_JSONSCHEMA = False

from .mix_config import MixConfig
from .processors.adapter_processors import (
    process_bass_swap_crossfade,
    process_free_tempo_bass_swap,
    process_free_tempo_eq_handoff,
    process_free_tempo_eq_swap,
    process_free_tempo_hpf_handoff,
    process_overlay_blend,
)
from .processors.bell_loop_transition_processor import process_bell_loop_transition
from .processors.curve_transition_processor import process_curve_transition
from .processors.cut_slam_processor import process_cut_slam
from .processors.echo_out_transition_processor import process_echo_out_transition
from .processors.eq_trade_processor import process_eq_trade
from .processors.freeform_transition_processor import process_freeform_transition
from .processors.grid_chop_transition_processor import process_grid_chop_transition
from .processors.kick_overlay_processor import process_kick_overlay
from .processors.kick_to_full_overlay_processor import process_kick_to_full_overlay
from .processors.loop_roll_drop_processor import process_loop_roll_drop
from .processors.phrase_transition_processor import process_phrase_transition
from .processors.reverb_wash_processor import process_reverb_wash

# Import processors
from .processors.simple_crossfade_processor import process_simple_crossfade
from .processors.tension_build_with_texturize_processor import process_tension_build_with_texturize
from .processors.three_track_curve_transition_processor import (
    process_three_track_curve_transition,
)
from .processors.vocal_texture_approach_processor import process_vocal_texture_approach


class TemplateRegistry:
    """Maps template names to their processor functions and schemas."""

    # Template metadata: processor function
    TEMPLATES: Dict[str, Dict[str, Any]] = {
        'curve_transition': {
            'processor': process_curve_transition,
            'schema_file': 'schemas/templates/curve_transition.schema.json',
            'description': 'Generic JSON-driven curve transition with configurable filter/gain envelopes.',
        },
        'tension_build_with_texturize': {
            'processor': process_tension_build_with_texturize,
            'schema_file': 'schemas/templates/tension_build_with_texturize.schema.json',
            'description': 'A texture build + fade → silence → B HPF breakdown. '
                           'Best for: tension climax patterns',
        },
        'simple_crossfade': {
            'processor': process_simple_crossfade,
            'schema_file': 'schemas/templates/simple_crossfade.schema.json',
            'description': 'Straight N-bar crossfade, no effects. Best for: straightforward track blends',
        },
        'bass_swap_crossfade': {
            'processor': process_bass_swap_crossfade,
            'schema_file': 'schemas/templates/bass_swap_crossfade.schema.json',
            'description': 'Staged bass handoff (A bass drops, B bass rises). '
                           'Best for: energy shifts where bass needs deliberate transition',
        },
        'overlay_blend': {
            'processor': process_overlay_blend,
            'schema_file': 'schemas/templates/overlay_blend.schema.json',
            'description': 'Overlay B on top of A with gradual level change. '
                           'Best for: texture layering, ambient overlays',
        },
        'phrase_transition': {
            'processor': process_phrase_transition,
            'schema_file': 'schemas/templates/phrase_transition.schema.json',
            'description': 'Phrase-boundary aligned transition. '
                           'Best for: musical phrase-aware transitions',
        },
        'free_tempo_eq_swap': {
            'processor': process_free_tempo_eq_swap,
            'schema_file': 'schemas/templates/curve_transition.schema.json',
            'description': 'Free-tempo EQ handoff with opposing filter sweeps.',
        },
        'free_tempo_eq_handoff': {
            'processor': process_free_tempo_eq_handoff,
            'schema_file': 'schemas/templates/curve_transition.schema.json',
            'description': 'Free-tempo handoff driven by explicit EQ curves.',
        },
        'free_tempo_hpf_handoff': {
            'processor': process_free_tempo_hpf_handoff,
            'schema_file': 'schemas/templates/curve_transition.schema.json',
            'description': 'Free-tempo high-pass handoff.',
        },
        'free_tempo_bass_swap': {
            'processor': process_free_tempo_bass_swap,
            'schema_file': 'schemas/templates/curve_transition.schema.json',
            'description': 'Free-tempo staged bass handoff.',
        },
        'custom_free_tempo_intro_under_build': {
            'processor': process_curve_transition,
            'schema_file': 'schemas/templates/curve_transition.schema.json',
            'description': 'JSON curve transition with B intro under A build.',
        },
        'custom_free_tempo_bass_handoff': {
            'processor': process_curve_transition,
            'schema_file': 'schemas/templates/curve_transition.schema.json',
            'description': 'JSON curve transition with a late bass handoff.',
        },
        'custom_free_tempo_texture_handoff': {
            'processor': process_curve_transition,
            'schema_file': 'schemas/templates/curve_transition.schema.json',
            'description': 'JSON curve transition for texture-led handoffs.',
        },
        'kick_to_full_overlay': {
            'processor': process_kick_to_full_overlay,
            'schema_file': 'schemas/templates/kick_to_full_overlay.schema.json',
            'description': 'Filtered kick loop that resolves into the full incoming track.',
        },
        'punisher_kick_overlay': {
            'processor': process_kick_overlay,
            'schema_file': 'schemas/templates/kick_to_full_overlay.schema.json',
            'description': 'Historical filtered-kick overlay transition.',
        },
        'vocal_texture_approach': {
            'processor': process_vocal_texture_approach,
            'schema_file': 'schemas/templates/vocal_texture_approach.schema.json',
            'description': 'Vocal/acoustic A transforms into drone texture approaching noisy B. '
                           'Reverb + optional saturation layer fades in as A dries out.',
        },
        'cut_slam': {
            'processor': process_cut_slam,
            'schema_file': 'schemas/templates/cut_slam.schema.json',
            'description': 'Hard cut from A to B with optional beat gap and click-suppression fades. '
                           'Best for: energetic drops, genre switches, shock edits.',
        },
        'eq_trade': {
            'processor': process_eq_trade,
            'schema_file': 'schemas/templates/eq_trade.schema.json',
            'description': 'Independent per-band (low/mid/high) crossfade between A and B with '
                           'configurable curve shape and handoff timing per band. '
                           'Best for: classic DJ EQ trades, bass swaps.',
        },
        'reverb_wash': {
            'processor': process_reverb_wash,
            'schema_file': 'schemas/templates/reverb_wash.schema.json',
            'description': 'A dry signal fades out into a large reverb wash; tail rings for N bars; '
                           'then B enters. Best for: atmospheric endings, ambient transitions.',
        },
        'echo_out_transition': {
            'processor': process_echo_out_transition,
            'schema_file': 'schemas/templates/echo_out_transition.schema.json',
            'description': 'Feedback delay throw from A rings out over tail bars while B fades in. '
                           'Best for: rhythmic echo exits, dub-style throws.',
        },
        'loop_roll_drop': {
            'processor': process_loop_roll_drop,
            'schema_file': 'schemas/templates/loop_roll_drop.schema.json',
            'description': 'Loop-roll stutter (loop halves on each step) resolving into B downbeat. '
                           'Best for: high-energy drops, peak-time DJ rolls.',
        },
        'freeform_transition': {
            'processor': process_freeform_transition,
            'schema_file': 'schemas/templates/freeform_transition.schema.json',
            'description': 'Filter/gain-curve crossfade with optional texturize (reverb wash) on A. '
                           'No limiter — optional fixed peak ceiling only. '
                           'Best for: long ambient handoffs, no-dynamics renders.',
        },
        'custom_freeform': {
            'processor': process_freeform_transition,
            'schema_file': 'schemas/templates/freeform_transition.schema.json',
            'description': 'Alias of freeform_transition used by frozen final recipes.',
        },
        'three_track_curve_transition': {
            'processor': process_three_track_curve_transition,
            'schema_file': 'schemas/templates/three_track_curve_transition.schema.json',
            'description': 'A→B→C chained crossfades (tracks a/b/c, recipe.a_to_b + recipe.b_to_c) '
                           'rendered as one continuous stream. Supports per-pair filter/gain curves, '
                           'optional tempo ramp on A and splice smoothing.',
        },
        'custom_three_track_curve_transition': {
            'processor': process_three_track_curve_transition,
            'schema_file': 'schemas/templates/three_track_curve_transition.schema.json',
            'description': 'Alias of three_track_curve_transition used by frozen final recipes.',
        },
        'three_track_phrase_bass_handoff': {
            'processor': process_three_track_curve_transition,
            'schema_file': 'schemas/templates/three_track_curve_transition.schema.json',
            'description': 'Alias of three_track_curve_transition (historical configs).',
        },
        'three_track_texture_bridge': {
            'processor': process_three_track_curve_transition,
            'schema_file': 'schemas/templates/three_track_curve_transition.schema.json',
            'description': 'Alias of three_track_curve_transition used by frozen final recipes.',
        },
        'grid_chop_transition': {
            'processor': process_grid_chop_transition,
            'schema_file': 'schemas/templates/grid_chop_transition.schema.json',
            'description': 'Beat-grid chopped snippets of B with phase-by-phase density escalation '
                           'over an A→B filter/gain handoff. '
                           'Best for: rhythmic stutter intros, halftime grid builds.',
        },
        'custom_halftime_grid_chop': {
            'processor': process_grid_chop_transition,
            'schema_file': 'schemas/templates/grid_chop_transition.schema.json',
            'description': 'Alias of grid_chop_transition used by frozen final recipes.',
        },
        'bell_loop_transition': {
            'processor': process_bell_loop_transition,
            'schema_file': 'schemas/templates/bell_loop_transition.schema.json',
            'description': 'A loops a one-bar slice fading out, B enters mid-loop, HP-filtered bell '
                           'excerpt of A drops on a B bar boundary. '
                           'Best for: percussion-led handoffs with a signature accent.',
        },
        'custom_bell_loop': {
            'processor': process_bell_loop_transition,
            'schema_file': 'schemas/templates/bell_loop_transition.schema.json',
            'description': 'Alias of bell_loop_transition used by frozen final recipes.',
        },
    }

    _schemas_cache: Dict[str, dict] = {}
    _project_root: Path = Path(__file__).parent.parent

    @classmethod
    def get_schema(cls, template_name: str) -> dict:
        """Load and cache schema for a template."""
        if template_name not in cls.TEMPLATES:
            raise ValueError(f"Unknown template: {template_name}")

        if template_name in cls._schemas_cache:
            return cls._schemas_cache[template_name]

        schema_file = cls._project_root / cls.TEMPLATES[template_name]['schema_file']
        if not schema_file.exists():
            raise FileNotFoundError(f"Schema not found: {schema_file}")

        with open(schema_file) as f:
            schema = json.load(f)
        cls._schemas_cache[template_name] = schema
        return schema

    @classmethod
    def validate(cls, template_name: str, recipe_dict: dict) -> None:
        """Validate a recipe dict against its template schema.

        Raises jsonschema.ValidationError if invalid (if jsonschema is available).
        """
        if not HAS_JSONSCHEMA:
            print("⚠ jsonschema not installed, skipping validation")
            return

        schema = cls.get_schema(template_name)
        jsonschema.validate(recipe_dict, schema)
        print(f"✓ {template_name} recipe validated")

    @classmethod
    def set_processor(cls, template_name: str, processor_func: Callable) -> None:
        """Register a processor function for a template (called during initialization)."""
        if template_name not in cls.TEMPLATES:
            raise ValueError(f"Unknown template: {template_name}")
        cls.TEMPLATES[template_name]['processor'] = processor_func

    @classmethod
    def instantiate(cls, config: MixConfig) -> Any:
        """Dispatch to the template processor and execute the mix.

        Returns: MixResult object with output_path, duration_sec, params
        """
        template_name = config.metadata.template
        if template_name not in cls.TEMPLATES:
            raise ValueError(f"Unknown template: {template_name}")

        processor = cls.TEMPLATES[template_name]['processor']
        if processor is None:
            raise RuntimeError(f"Processor for '{template_name}' not yet registered")

        return processor(config)

    @classmethod
    def list_templates(cls) -> Dict[str, str]:
        """Return available templates and their descriptions."""
        return {
            name: tmpl['description']
            for name, tmpl in cls.TEMPLATES.items()
        }


class MixResult:
    """Result of executing a mix recipe."""

    def __init__(self, output_path: str | Path, duration_sec: float, params: dict):
        self.output_path = Path(output_path)
        self.duration_sec = duration_sec
        self.params = params

    def __repr__(self) -> str:
        return (
            f"MixResult(output_path={self.output_path}, "
            f"duration_sec={self.duration_sec:.1f}s)"
        )
