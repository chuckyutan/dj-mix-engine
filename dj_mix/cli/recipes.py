"""Recipe commands: analyze, generate, execute, assemble, master, finalize, and the feedback log.

A recipe is a JSON file: a template name, source tracks and parameters. Iterations
are stored as deltas against a parent version, so every render can be rebuilt from
source tracks + recipe.

  dj-mix analyze  --project my-mix --missing
  dj-mix generate --project my-mix --template curve_transition --config-id a_to_b \\
      --version v01 --track-a A.flac --track-b B.flac --param recipe.xfade_s=16
  dj-mix update-delta --project my-mix --config-id a_to_b --from-version v01 \\
      --to-version v02 --param recipe.xfade_s=24 --notes "longer blend"
  dj-mix list-templates
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

from dj_mix.engine.mix_config import Metadata, MixConfig, TrackConfig
from dj_mix.engine.template_registry import TemplateRegistry
from dj_mix.rendering.defaults import (
    ARC_TARGET_DB,
    HEADROOM_DB,
    MASTER_PEAK_CEILING_DB,
    MASTER_TARGET_LUFS,
)
from dj_mix.runtime.delta_manager import DeltaManager
from dj_mix.runtime.finalizer import MixFinalizer
from dj_mix.runtime.learning import LearningStore, RecallResult
from dj_mix.runtime.project_layout import ProjectLayout


def _print_recall(result: "RecallResult", header: str = "Related past feedback") -> None:
    """Render a RecallResult for the terminal. Concise and read-only."""
    if result.is_empty:
        print(f"{header}: (none)")
        return
    print(header)
    for r in result.responses:
        ts = (r.get("ts") or "")[:10]
        tag = r.get("type", "?")
        ref = f"  ←{r.get('ref_output')}" if r.get("ref_output") else ""
        print(f"  [{tag}] {ts} {r.get('task_id')}{ref}")
        text = (r.get("text") or "").strip()
        if text:
            print(f"      {text}")
    if result.finalized:
        print("  Finalized recipes:")
        for f in result.finalized:
            print(f"    - {f.get('task_id')} {f.get('version', '')}: {f.get('recipe_path')}")
    if result.preference_lines:
        print("  Matching preferences.md lines:")
        for line in result.preference_lines:
            print(f"    {line}")


def _parse_param_args(param_strs: list[str]) -> Dict[str, Any]:
    """Parse ``key=value`` CLI params, coercing ints/floats and leaving the
    rest as strings (e.g. ``recipe.silence.bars=0.75`` -> float)."""
    params: Dict[str, Any] = {}
    for param_str in param_strs:
        key, value = param_str.split('=', 1)
        try:
            params[key] = float(value) if '.' in value else int(value)
        except ValueError:
            params[key] = value  # keep as string (e.g. curve names)
    return params


class RecipeGenerator:
    """Generate and manage DJ mix recipes via CLI."""

    def __init__(self, recipe_root: str | Path | None, project: str):
        self.layout = ProjectLayout.named(project)
        self.delta_manager = DeltaManager(recipe_root, project)
        if recipe_root is None:
            self.recipe_root = self.layout.recipe_configs
        else:
            self.recipe_root = Path(recipe_root)

    def generate_full_config(
        self,
        template: str,
        config_id: str,
        version: str,
        track_a_path: str,
        track_b_path: str,
        params: Dict[str, Any],
        notes: str = None,
    ) -> bool:
        """Generate a full recipe configuration.

        Args:
            template: Template type
            config_id: Mix task ID
            version: Version string
            track_a_path: Path to track A audio
            track_b_path: Path to track B audio
            params: Recipe parameters (flat dict or nested)
            notes: Human-readable notes
        """
        # Validate template
        if template not in TemplateRegistry.TEMPLATES:
            print(f"✗ Unknown template: {template}")
            print(f"  Available: {', '.join(TemplateRegistry.list_templates().keys())}")
            sys.exit(1)

        # Build full recipe dict from params
        recipe = self._build_recipe_dict(params)
        recipe.setdefault(
            'output_path',
            str(self.layout.candidates / f'{config_id}_{version}.flac'),
        )

        # Create MixConfig
        config = MixConfig(
            metadata=Metadata(
                id=config_id,
                version=version,
                template=template,
                created_ts=datetime.now().isoformat(),
                parent_version=None,
                notes=notes,
            ),
            tracks={
                'a': TrackConfig(path=track_a_path),
                'b': TrackConfig(path=track_b_path),
            },
            recipe=recipe,
        )

        # Validate against schema
        try:
            TemplateRegistry.validate(template, config.recipe)
        except Exception as e:
            print(f"✗ Validation failed: {e}")
            sys.exit(1)

        # Save
        config.save_json(self.recipe_root / config_id / f'{version}.json')
        print(f"✓ Full config saved: {config_id}/{version}")

        # Auto-execute if processor is available
        try:
            result = TemplateRegistry.instantiate(config)
            print(f"✓ Mix executed: {result.output_path} ({result.duration_sec:.1f}s)")
        except Exception as e:
            print(f"✗ Render failed ({template}): {e}\n  The recipe is saved; fix it and run `dj-mix execute`.",
                  file=sys.stderr)
            return False
        return True

    def update_with_delta(
        self,
        config_id: str,
        from_version: str,
        to_version: str,
        params: Dict[str, Any],
        notes: str = None,
    ) -> bool:
        """Update a recipe by creating a delta from a parent version.

        Args:
            config_id: Mix task ID
            from_version: Parent version to diff against
            to_version: New version string
            params: Parameter changes (values only, not full config)
            notes: Human-readable notes about changes
        """
        # Load parent config
        try:
            parent_config = self.delta_manager.load_full_config(config_id, from_version)
        except FileNotFoundError as e:
            print(f"✗ Parent version not found: {e}")
            sys.exit(1)

        # Apply params to parent config
        new_config = json.loads(json.dumps(parent_config))  # Deep copy
        self._apply_params_to_config(new_config, params)

        # Validate
        template = new_config['metadata']['template']
        try:
            TemplateRegistry.validate(template, new_config['recipe'])
        except Exception as e:
            print(f"✗ Validation failed: {e}")
            sys.exit(1)

        # Compute delta
        delta = DeltaManager.compute_delta(parent_config, new_config)

        if not delta:
            print("⊘ No changes detected. Delta is empty.")
            return True

        # Save delta
        self.delta_manager.save_delta(
            config_id,
            to_version,
            from_version,
            delta,
            notes,
        )

        # Print summary
        self.delta_manager.print_delta_summary(config_id, to_version)
        print(f"✓ Delta saved: {config_id}/{to_version}")

        # Auto-execute if processor is available
        try:
            full_config = self.delta_manager.load_full_config(config_id, to_version)
            config = MixConfig.from_dict(full_config)
            result = TemplateRegistry.instantiate(config)
            print(f"✓ Mix executed: {result.output_path} ({result.duration_sec:.1f}s)")
        except Exception as e:
            print(f"✗ Render failed: {e}\n  The delta is saved; fix it and run `dj-mix execute`.",
                  file=sys.stderr)
            return False
        return True

    @staticmethod
    def list_available_templates() -> None:
        """List all available templates and their descriptions."""
        templates = TemplateRegistry.list_templates()
        print("\n📋 Available Templates:\n")
        for name, desc in sorted(templates.items()):
            print(f"  • {name}")
            print(f"    {desc}\n")

    def execute_recipe(self, recipe_path: str | Path | None, config_id=None, version=None) -> None:
        """Execute a full recipe JSON using its configured processor."""
        if recipe_path:
            config = MixConfig.from_json_file(recipe_path)
        else:
            if not config_id or not version:
                raise ValueError("Provide --recipe or both --config-id and --version")
            config = MixConfig.from_dict(
                self.delta_manager.load_full_config(config_id, version),
            )
        result = TemplateRegistry.instantiate(config)

        print(f"✓ Mix executed: {result.output_path} ({result.duration_sec:.1f}s)")

    def check_analysis_exists(self, track_paths: list[str], skip: bool = False) -> None:
        """Require cached analysis JSON for every source track before recipe work.

        AGENTS.md mandates analyzing every source track before designing
        transitions. This gate makes that mandatory at the CLI level instead
        of relying on agent discipline.
        """
        if skip:
            print("  [analysis check skipped]")
            return
        analysis_dir = self.layout.root / "analysis"
        missing = [
            p for p in track_paths
            if not (analysis_dir / f"{Path(p).stem}.json").exists()
        ]
        if missing:
            print("✗ Analysis gate: no cached analysis for:", file=sys.stderr)
            for p in missing:
                print(f"  • {p}", file=sys.stderr)
            print(
                "\n  Run first:\n"
                + "\n".join(
                    f"    dj-mix analyze --project '{self.layout.root.name}' --track '{p}'"
                    for p in missing
                )
                + "\n  (escape hatch: --skip-analysis-check)",
                file=sys.stderr,
            )
            sys.exit(1)

    @staticmethod
    def _build_recipe_dict(params: Dict[str, Any]) -> Dict[str, Any]:
        """Convert flat param dict to nested recipe structure.

        Input example:
          {'recipe.silence.bars': 0.75, 'recipe.sr': 44100}

        Output example:
          {'silence': {'bars': 0.75}, 'sr': 44100}
        """
        recipe = {}
        for key, value in params.items():
            if key.startswith('recipe.'):
                # Remove 'recipe.' prefix and rebuild nested structure
                subkey = key[7:]  # Remove 'recipe.'
                parts = subkey.split('.')
                obj = recipe
                for part in parts[:-1]:
                    if part not in obj:
                        obj[part] = {}
                    obj = obj[part]
                obj[parts[-1]] = value
            else:
                recipe[key] = value

        return recipe

    @staticmethod
    def _apply_params_to_config(config: dict, params: Dict[str, Any]) -> None:
        """Apply parameter changes to a config dict in-place.

        Handles both flat and nested param keys.
        """
        for key, value in params.items():
            if key.startswith('recipe.'):
                subkey = key[7:]
                parts = subkey.split('.')
                obj = config['recipe']
                for part in parts[:-1]:
                    if part not in obj:
                        obj[part] = {}
                    obj = obj[part]
                obj[parts[-1]] = value
            else:
                config[key] = value


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog='dj-mix', description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    subparsers = parser.add_subparsers(dest='command', help='Subcommand')
    parser.add_argument('--project', help='Project under projects/ (may also follow the subcommand)')

    # generate: Create a new full config
    gen = subparsers.add_parser('generate', help='Generate a new recipe')
    gen.add_argument('--template', required=True, help='Template type')
    gen.add_argument('--config-id', required=True, help='Mix task ID')
    gen.add_argument('--version', required=True, help='Version string (e.g., v15)')
    gen.add_argument('--track-a', required=True, help='Path to track A')
    gen.add_argument('--track-b', required=True, help='Path to track B')
    gen.add_argument(
        '--param',
        action='append',
        default=[],
        help='Parameter (format: recipe.key.subkey=value)',
    )
    gen.add_argument('--notes', help='Human-readable notes')
    gen.add_argument('--output-dir', help='Override project recipe directory')
    gen.add_argument(
        '--skip-analysis-check', action='store_true',
        help='Bypass the analysis gate (unsafe — transitions must be designed from analysis data)',
    )

    # update-delta: Create a delta from a parent version
    update = subparsers.add_parser('update-delta', help='Create a delta update')
    update.add_argument('--config-id', required=True, help='Mix task ID')
    update.add_argument('--from-version', required=True, help='Parent version')
    update.add_argument('--to-version', required=True, help='New version')
    update.add_argument(
        '--param',
        action='append',
        default=[],
        help='Parameter change (format: recipe.key.subkey=value)',
    )
    update.add_argument('--notes', help='Human-readable notes')
    update.add_argument('--output-dir', help='Override project recipe directory')

    # list-templates: Show available templates
    templates = subparsers.add_parser('list-templates', help='List available templates')
    templates.add_argument('--output-dir', help='Override project recipe directory')

    # execute: Render an existing full recipe
    execute = subparsers.add_parser('execute', help='Execute a recipe JSON')
    execute.add_argument('--recipe', help='Full recipe JSON path')
    execute.add_argument('--config-id', help='Recipe config ID')
    execute.add_argument('--version', help='Version to reconstruct and execute')
    execute.add_argument(
        '--skip-analysis-check', action='store_true',
        help='Bypass the analysis gate (unsafe)',
    )

    # log-response: Record user feedback into the learning log
    log_resp = subparsers.add_parser(
        'log-response',
        help='Append a user-feedback "response" event to data/mix_choices.jsonl',
    )
    log_resp.add_argument('--task-id', required=True, help='Mix task/config ID the feedback refers to')
    log_resp.add_argument('--type', required=True,
                          choices=['refine', 'accept', 'reject', 'filter', 'refine_addendum'],
                          help='Feedback type')
    log_resp.add_argument('--text', required=True, help="User's feedback, verbatim or faithfully summarized")
    log_resp.add_argument('--ref-output', help='Audio path the feedback refers to')

    # recall: Surface past feedback relevant to a (planned) mix
    recall_p = subparsers.add_parser(
        'recall',
        help='Show past feedback relevant to a mix (by config-id, tracks, template, or query)',
    )
    recall_p.add_argument('--config-id', help='Mix config/task ID (version-agnostic match)')
    recall_p.add_argument('--track', action='append', default=[],
                          help='Source track path; repeatable. Links via logged output sources.')
    recall_p.add_argument('--template', help='Template name to match in feedback/preferences')
    recall_p.add_argument('--query', help='Free-text keywords (space/comma separated)')
    recall_p.add_argument('--limit', type=int, default=8, help='Max responses to show (default 8)')

    # suggest-preferences: List feedback not yet distilled into preferences.md
    suggest_p = subparsers.add_parser(
        'suggest-preferences',
        help='List response events not yet distilled into preferences.md, with recurring keywords',
    )
    suggest_p.add_argument('--mark-distilled', action='store_true',
                           help='After listing, mark the listed pending responses as distilled')
    suggest_p.add_argument('--limit', type=int, default=20, help='Max pending responses to show')

    # assemble: Build a full mix from ordered recipes
    assemble_p = subparsers.add_parser(
        'assemble',
        help='Assemble a full mix from ordered recipe JSONs or a manifest file',
    )
    assemble_src = assemble_p.add_mutually_exclusive_group(required=True)
    assemble_src.add_argument(
        '--recipe', action='append', dest='recipes',
        metavar='PATH',
        help='Recipe JSON path (repeat in playback order)',
    )
    assemble_src.add_argument(
        '--manifest',
        metavar='PATH',
        help='Project manifest JSON defining the full track chain',
    )
    assemble_p.add_argument(
        '--project-root',
        metavar='DIR',
        help='Project root for resolving manifest-relative paths (default: manifest directory)',
    )
    assemble_p.add_argument('--output', required=True, help='Output FLAC path')
    assemble_p.add_argument('--sr', type=int, default=44100, help='Output sample rate')
    assemble_p.add_argument(
        '--arc-target-db', type=float, default=ARC_TARGET_DB,
        help=f'Energy arc target bar RMS in dB (default: {ARC_TARGET_DB:g})',
    )
    assemble_p.add_argument(
        '--headroom', type=float, default=HEADROOM_DB,
        help=f'Headroom gain in dB applied to the full mix (default: {HEADROOM_DB:g}). '
             'Pure gain multiplication — no limiting or compression.',
    )
    assemble_p.add_argument(
        '--analysis-dir',
        help='Directory with analysis JSON files (default: auto-detect)',
    )
    assemble_p.add_argument(
        '--skip-fingerprint-check', action='store_true',
        help='Bypass source-file fingerprint validation (unsafe — use only for ad-hoc builds)',
    )

    # master: Loudness-normalise a finished mix for release
    master_p = subparsers.add_parser(
        'master',
        help='Loudness-normalise a finished mix (LUFS targeting + peak ceiling)',
    )
    master_p.add_argument('--input', required=True, help='Assembled mix FLAC path')
    master_p.add_argument('--output', required=True, help='Output FLAC path')
    master_p.add_argument(
        '--target-lufs', type=float, default=MASTER_TARGET_LUFS,
        help=f'Integrated loudness target in LUFS (default: {MASTER_TARGET_LUFS:g} for streaming)',
    )
    master_p.add_argument(
        '--peak-ceiling', type=float, default=MASTER_PEAK_CEILING_DB,
        help=f'Hard peak ceiling in dBFS (default: {MASTER_PEAK_CEILING_DB:g})',
    )
    master_p.add_argument(
        '--bits', type=int, default=24, choices=[16, 24],
        help='Output bit depth (default: 24)',
    )

    # stamp: Write duration_s and sha256_prefix into a recipe's track entries
    stamp_p = subparsers.add_parser(
        'stamp',
        help='Embed audio fingerprints (duration_s, sha256_prefix) into a recipe JSON',
    )
    stamp_p.add_argument('--recipe', required=True, help='Recipe JSON path to stamp in-place')

    # analyze: Run full analysis pipeline on a track
    analyze_p = subparsers.add_parser('analyze', help='Analyze a track (BPM, key, phrases, envelope)')
    analyze_p.add_argument('--track', help='Path to audio file')
    analyze_p.add_argument('--missing', action='store_true',
                            help="Analyze every track under the project that has no cached "
                                 "analysis JSON yet, instead of one --track. Scans tracks/used "
                                 "and tracks/considering recursively.")
    analyze_p.add_argument('--out-dir', help='Output directory for JSON/NPZ (default: projects/<project>/analysis)')
    analyze_p.add_argument('--force', action='store_true', help='Re-analyze even if cached JSON exists')

    # finalize: Promote an approved candidate to Parts and freeze its recipe
    finalize = subparsers.add_parser('finalize', help='Finalize an approved mix')
    finalize.add_argument('--audio', required=True, help='Candidate audio path')
    finalize.add_argument('--recipe', required=True, nargs='+',
                          help='Recipe JSON path(s). Pass multiple --recipe args for a multi-track chain.')
    finalize.add_argument('--final-name', help='Filename to use in the project final directory')
    finalize.add_argument('--build-script', help='Optional reproducible build script')
    finalize.add_argument('--notes', help='Approval notes')
    finalize.add_argument('--splice-a-out', type=float, default=None,
                          help='Seconds into the output file at which A is fully gone (auto-derived when possible)')
    finalize.add_argument('--splice-b-src', type=float, default=None,
                          help="B's source position (seconds) at the a-out point (auto-derived when possible)")
    finalize.add_argument('--verify-render', action='store_true',
                          help='Re-render the frozen recipe via the template registry and require it to '
                               'match the approved audio before freezing (single-recipe finalize only)')
    finalize.add_argument('--promote-tracks', action='store_true',
                          help='Copy source tracks living outside tracks/used/ into tracks/used/ and '
                               'rewrite the frozen recipe to point at the copies')
    finalize.add_argument('--allow-unregistered-template', action='store_true',
                          help='Unsafe: freeze a recipe whose template has no registered processor')
    finalize.add_argument('--skip-track-location-check', action='store_true',
                          help='Unsafe: allow finalized recipes to reference tracks outside tracks/used/')

    for sub in subparsers.choices.values():
        sub.add_argument('--project', default=argparse.SUPPRESS, help='Project under projects/')

    args = parser.parse_args(argv)

    if not args.command:
        parser.print_help()
        sys.exit(1)

    if args.command in ('execute', 'assemble', 'master', 'analyze', 'finalize'):
        from dj_mix import gate
        gate.enter(heavy=args.command != 'analyze')

    # A mistyped name must not quietly become a new project.
    needs_project = args.command in ('generate', 'update-delta', 'finalize') or (
        args.command == 'execute' and not args.recipe) or (
        args.command == 'analyze' and (args.missing or not args.out_dir))
    if args.command == 'execute' and args.recipe and not args.project:
        parts = Path(args.recipe).resolve().parts
        if 'projects' in parts[:-1]:
            args.project = parts[parts.index('projects') + 1]
        needs_project = not args.skip_analysis_check
    if needs_project and not args.project:
        parser.error(f'{args.command} needs --project <name>')
    if needs_project and not ProjectLayout.named(args.project).root.is_dir():
        parser.error(f"no project {args.project!r} under {ProjectLayout.named(args.project).root.parent} "
                     f"(create it with: dj-mix new '{args.project}')")
    gen = None
    if args.command in ('generate', 'update-delta', 'execute'):
        gen = RecipeGenerator(getattr(args, 'output_dir', None), project=args.project or '_scratch')

    if args.command == 'generate':
        params = _parse_param_args(args.param)
        gen.check_analysis_exists(
            [args.track_a, args.track_b],
            skip=args.skip_analysis_check,
        )
        ok = gen.generate_full_config(
            args.template,
            args.config_id,
            args.version,
            args.track_a,
            args.track_b,
            params,
            args.notes,
        )
        # Surface relevant history so generation is never blind to past feedback.
        try:
            store = LearningStore()
            result = store.recall(
                config_id=args.config_id,
                tracks=[args.track_a, args.track_b],
                template=args.template,
            )
            _print_recall(result)
        except Exception as exc:  # recall is advisory; never block generation
            print(f"(recall skipped: {exc})")
        return 0 if ok else 1

    elif args.command == 'update-delta':
        params = _parse_param_args(args.param)
        ok = gen.update_with_delta(
            args.config_id,
            args.from_version,
            args.to_version,
            params,
            args.notes,
        )
        return 0 if ok else 1

    elif args.command == 'list-templates':
        RecipeGenerator.list_available_templates()

    elif args.command == 'execute':
        if args.recipe:
            _cfg = MixConfig.from_json_file(args.recipe)
            gen.check_analysis_exists(
                [t.path for t in _cfg.tracks.values()],
                skip=args.skip_analysis_check,
            )
        gen.execute_recipe(args.recipe, args.config_id, args.version)

    elif args.command == 'log-response':
        event = {
            'event': 'response',
            'task_id': args.task_id,
            'type': args.type,
            'text': args.text,
            'ts': datetime.now().astimezone().isoformat(timespec='seconds'),
        }
        if args.ref_output:
            event['ref_output'] = args.ref_output
        store = LearningStore()
        store.ensure_seeded()  # baseline existing feedback before adding the new one
        store.append_event(event)
        print(f"✓ response logged: [{args.type}] {args.task_id}")
        pending = len(store.pending_responses())
        print(f"  → {pending} feedback item(s) not yet distilled. Review them with "
              f"`dj-mix suggest-preferences` and write what generalises into data/preferences.md")

    elif args.command == 'recall':
        store = LearningStore()
        result = store.recall(
            config_id=args.config_id,
            tracks=args.track,
            template=args.template,
            query=args.query,
            limit=args.limit,
        )
        _print_recall(result)

    elif args.command == 'suggest-preferences':
        store = LearningStore()
        store.ensure_seeded()
        pending = store.pending_responses()
        if not pending:
            print("✓ No undistilled feedback: preferences.md is up to date.")
        else:
            shown = pending[:args.limit]
            print(f"{len(pending)} undistilled feedback item(s), showing {len(shown)}, oldest first:")
            for r in shown:
                ts = (r.get("ts") or "")[:10]
                print(f"  [{r.get('type')}] {ts} {r.get('task_id')}")
                text = (r.get("text") or "").strip()
                if text:
                    print(f"      {text}")
            freqs = store.keyword_frequencies(pending)
            recurring = [f"{k}×{n}" for k, n in freqs if n >= 2]
            if recurring:
                print("  Recurring keywords: " + ", ".join(recurring))
            print("  → Add what generalises to data/preferences.md, then run with --mark-distilled")
            if args.mark_distilled:
                n = store.mark_distilled(r.get("ts") for r in pending)
                print(f"✓ Marked {n} item(s) as distilled.")

    elif args.command == 'assemble':
        import json as _json
        from pathlib import Path as _Path

        common_kwargs = dict(
            output_path=args.output,
            sr=args.sr,
            energy_arc_target_db=args.arc_target_db,
            headroom_db=args.headroom,
            analysis_dir=_Path(args.analysis_dir) if args.analysis_dir else None,
            skip_fingerprint_check=args.skip_fingerprint_check,
        )

        if args.manifest:
            from dj_mix.rendering.assembler import assemble_from_manifest
            result = assemble_from_manifest(
                manifest_path=args.manifest,
                project_root=args.project_root,
                **common_kwargs,
            )
        else:
            from dj_mix.rendering.assembler import assemble
            recipes = [_json.loads(_Path(p).read_text()) for p in args.recipes]
            result = assemble(recipes=recipes, **common_kwargs)

        print(f"\n  Duration:  {result.duration_s:.1f}s")
        print(f"  Peak:      {result.peak_dbfs:.2f} dBFS")
        print(f"  LUFS:      {result.lufs_db:.1f}")

    elif args.command == 'master':
        from dj_mix.rendering.gain import master as _master
        info = _master(
            input_path=args.input,
            output_path=args.output,
            target_lufs=args.target_lufs,
            peak_ceiling_db=args.peak_ceiling,
            bits=args.bits,
        )
        print(f"\n  Input LUFS:   {info['input_lufs']:+.1f}  (True Peak {info['input_tp_dbfs']:+.1f} dBTP)")
        print(f"  Output LUFS:  {info['output_lufs']:+.1f}  (True Peak {info['output_tp_dbfs']:+.1f} dBTP)  target {info['target_lufs']:+.1f}")
        print(f"  Gain applied: {info['gain_applied_db']:+.1f} dB")
        print(f"  Output:       {info['output_path']}")

    elif args.command == 'analyze':
        from pathlib import Path as _Path

        from dj_mix.analysis.analyze import analyze_track, load_analysis

        out_dir = _Path(args.out_dir) if args.out_dir else (
            ProjectLayout.named(args.project).root / 'analysis'
        )

        if args.missing:
            proj_dir = ProjectLayout.named(args.project).root
            audio_ext = {'.flac', '.wav', '.aiff', '.aif', '.mp3', '.m4a'}
            found = sorted(
                f for sub in ('tracks/used', 'tracks/considering')
                for f in (proj_dir / sub).rglob('*')
                if f.is_file() and f.suffix.lower() in audio_ext
            )
            todo = [f for f in found if not (out_dir / f"{f.stem}.json").exists()]
            print(f"{len(found)} track(s) under {proj_dir}/tracks, "
                  f"{len(todo)} without cached analysis")
            if not todo:
                print("  nothing to do")
                return 0
            for i, f in enumerate(todo, 1):
                print(f"\n[{i}/{len(todo)}] {f.name}")
                r = analyze_track(str(f), str(out_dir))
                bpm = f"{r.tempo_bpm:.1f}" if r.tempo_bpm is not None else "suppressed"
                print(f"  BPM {bpm}   Key {r.key} (conf {r.key_confidence:.2f})   "
                      f"{r.duration_s:.1f}s   {len(r.beats_s)} beats")
            print(f"\n✓ analysed {len(todo)} track(s) -> {out_dir}")
            return 0

        if not args.track:
            print("analyze: pass --track <path>, or --missing to do every un-analysed "
                  "track in the project", file=sys.stderr)
            return 2
        track_path = _Path(args.track)
        json_path = out_dir / f"{track_path.stem}.json"

        if json_path.exists() and not args.force:
            result = load_analysis(json_path)
            print(f"✓ Loaded cached analysis: {json_path}")
        else:
            result = analyze_track(str(track_path), str(out_dir))
            print(f"✓ Analysis saved: {json_path}")

        if result.tempo_bpm is not None:
            print(f"\n  BPM: {result.tempo_bpm:.1f}")
        else:
            print(f"\n  BPM: suppressed (tempo_stability {result.tempo_stability_percent:.1f}% - "
                  f"beatless/unstable, not registered)")
        print(f"  Key: {result.key} (conf {result.key_confidence:.2f})")
        print(f"  Duration: {result.duration_s:.1f}s")
        print(f"  Beats: {len(result.beats_s)}")
        print(f"  Downbeats: {len(result.downbeats_s)}")
        if result.phrases:
            ph = result.phrases
            print(f"  Phrases: {len(ph.boundaries)} boundaries, dominant={ph.dominant_phrase_len_bars} bars")
            print("  First 5 boundaries (bar, time_s, novelty):")
            for b in ph.boundaries[:5]:
                print(f"    bar {b.bar_number:3d}  {b.time_s:7.2f}s  novelty={b.novelty:.2f}  len={b.phrase_len_bars}bars")
        if result.envelope_npz:
            print(f"  Envelope NPZ: {result.envelope_npz}")

    elif args.command == 'stamp':
        import json as _json
        from pathlib import Path as _Path

        from dj_mix.engine.track_fingerprint import stamp_track

        recipe_path = _Path(args.recipe)
        data = _json.loads(recipe_path.read_text())
        tracks = data.get("tracks", {})
        changed = False
        for role, track in tracks.items():
            stamped = stamp_track(track)
            if stamped != track:
                old_d = track.get("duration_s")
                old_h = track.get("sha256_prefix")
                new_d = stamped["duration_s"]
                new_h = stamped["sha256_prefix"]
                tracks[role] = stamped
                changed = True
                if old_h and old_h != new_h:
                    print(
                        f"  ⚠  [{role}] hash changed: {old_h} → {new_h} "
                        f"(was {old_d}s, now {new_d}s) — verify timing params"
                    )
                else:
                    print(f"  ✓  [{role}] stamped: duration={new_d}s hash={new_h}")
            else:
                path_str = track.get("path", "")
                if path_str and _Path(path_str).exists():
                    print(f"  ✓  [{role}] already stamped (no change)")
                else:
                    print(f"  ⚠  [{role}] file not found: {_Path(path_str).name if path_str else '(no path)'}")

        if changed:
            recipe_path.write_text(_json.dumps(data, indent=2, ensure_ascii=False))
            print(f"✓ Saved: {recipe_path}")
        else:
            print("No changes written.")

    elif args.command == 'finalize':
        finalizer = MixFinalizer(project=args.project)
        if len(args.recipe) == 1:
            result = finalizer.finalize(
                audio_path=args.audio,
                recipe_path=args.recipe[0],
                final_name=args.final_name,
                build_script=args.build_script,
                notes=args.notes,
                splice_a_out=args.splice_a_out,
                splice_b_src=args.splice_b_src,
                promote_tracks=args.promote_tracks,
                verify_render=args.verify_render,
                allow_unregistered_template=args.allow_unregistered_template,
                skip_track_location_check=args.skip_track_location_check,
            )
            print(f"✓ Final audio:   {result['audio_path']}")
            print(f"✓ Frozen recipe: {result['recipe_path']}")
        else:
            result = finalizer.finalize_multi(
                audio_path=args.audio,
                recipe_paths=args.recipe,
                final_name=args.final_name,
                build_script=args.build_script,
                notes=args.notes,
                promote_tracks=args.promote_tracks,
                verify_render=args.verify_render,
                allow_unregistered_template=args.allow_unregistered_template,
                skip_track_location_check=args.skip_track_location_check,
            )
            print(f"✓ Final audio: {result['audio_path']}")
            for rp in result['recipe_paths']:
                print(f"✓ Frozen recipe: {rp}")

    return 0


if __name__ == '__main__':
    sys.exit(main())
