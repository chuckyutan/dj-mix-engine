"""Promote an approved mix candidate to a durable final artifact."""
from __future__ import annotations

import hashlib
import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Optional

from dj_mix.paths import ROOT

from .project_layout import ProjectLayout


def _is_3track_recipe(recipe: dict) -> bool:
    """True if the recipe uses a_to_b/b_to_c structure (3-track format)."""
    r = recipe.get("recipe", {})
    return "a_to_b" in r and "b_to_c" in r


_B_TO_C_KEY_MAP = {
    "b_transition_start_s": "a_transition_start_s",
    "c_start_src_s": "b_start_src_s",
    "b_hpf_curve_hz": "a_hpf_curve_hz",
    "b_lpf_curve_hz": "a_lpf_curve_hz",
    "b_gain_curve": "a_gain_curve",
    "b_gain_db": "a_gain_db",
    "c_hpf_curve_hz": "b_hpf_curve_hz",
    "c_lpf_curve_hz": "b_lpf_curve_hz",
    "c_gain_curve": "b_gain_curve",
    "c_gain_db": "b_gain_db",
}

_3TRACK_RECIPE_INTERNAL_KEYS = frozenset({
    "a_to_b", "b_to_c", "output_path", "check_a_to_b", "check_b_to_c",
    "build_script", "post_gain_db", "limiter_release_ms",
})


def _split_3track_recipe(recipe: dict) -> tuple[dict, dict]:
    """Split a 3-track (a_to_b/b_to_c) recipe into two standard 2-track recipe dicts.

    Returns (a_to_b_recipe, b_to_c_recipe). The b_to_c recipe remaps b_*/c_*
    keys to a_*/b_* to match the standard 2-track schema. Both carry a
    `split_from` metadata field pointing to the original config_id.
    """
    import copy

    meta = recipe.get("metadata", {})
    tracks = recipe.get("tracks", {})
    r = recipe.get("recipe", {})

    original_id = meta.get("id", "unknown")
    base_meta = {k: v for k, v in meta.items()
                 if k not in ("status", "finalized_ts", "final_audio_path",
                              "final_audio_sha256")}
    top_keys = {k: v for k, v in r.items() if k not in _3TRACK_RECIPE_INTERNAL_KEYS}

    a_to_b_recipe = {
        "metadata": {
            **base_meta,
            "id": f"{original_id}_a_to_b",
            "template": None,
            "split_from": original_id,
        },
        "tracks": {"a": copy.deepcopy(tracks["a"]), "b": copy.deepcopy(tracks["b"])},
        "recipe": {**top_keys, **copy.deepcopy(r["a_to_b"])},
    }

    b_to_c_remapped = {_B_TO_C_KEY_MAP.get(k, k): v
                       for k, v in copy.deepcopy(r["b_to_c"]).items()}
    b_to_c_recipe = {
        "metadata": {
            **base_meta,
            "id": f"{original_id}_b_to_c",
            "template": None,
            "split_from": original_id,
        },
        "tracks": {"a": copy.deepcopy(tracks["b"]), "b": copy.deepcopy(tracks["c"])},
        "recipe": {**top_keys, **b_to_c_remapped},
    }

    return a_to_b_recipe, b_to_c_recipe


def _extract_splice(recipe: dict) -> dict | None:
    """
    Derive splice handoff parameters from a recipe dict, if possible.

    Returns {"a_out_s": float, "b_src_at_a_out_s": float} or None.

    These two numbers are all an assembly script needs to stitch consecutive
    transition files without xcorr:
      - a_out_s            : time in the output file at which A is fully gone
      - b_src_at_a_out_s   : B's source position (seconds) at that same moment
    """
    r = recipe.get("recipe", {})

    a_trans = r.get("a_transition_start_s")
    xfade   = r.get("xfade_s")
    b_start = r.get("b_start_src_s", r.get("b_start_s", 0.0))

    if a_trans is not None and xfade is not None:
        return {
            "a_out_s": round(float(a_trans) + float(xfade), 6),
            "b_src_at_a_out_s": round(float(b_start) + float(xfade), 6),
        }

    # Bar-based simple crossfade (a_end_src_s + xfade_bars)
    a_end   = r.get("a_end_src_s")
    xbars   = r.get("xfade_bars")
    if a_end is not None and xbars is not None:
        # We can't resolve bars→seconds without BPM, so leave a_out_s as the
        # a_end point and note that b_src_at_a_out_s requires BPM.
        return {
            "a_out_s": round(float(a_end), 6),
            "b_src_at_a_out_s": None,
            "_note": f"xfade_bars={xbars}; b_src_at_a_out_s requires BPM to resolve",
        }

    return None


class MixFinalizer:
    """Move final audio to Parts and preserve its exact recipe."""

    def __init__(
        self,
        system_root: str | Path | None = None,
        *,
        project: str,
    ):
        self.system_root = (
            Path(system_root).resolve()
            if system_root
            else ROOT
        )
        layout = ProjectLayout.named(project, self.system_root)
        self.layout = layout
        self.parts_dir = layout.final
        self.final_recipe_root = layout.recipe_final
        self.recipe_archive_root = layout.recipe_archive
        self.tracks_used_dir = layout.tracks / "used"
        self.data_dir = self.system_root / "data"

    # ── Finalization gates ──────────────────────────────────────────────
    #
    # The long-term reproduction contract is: source tracks + JSON recipe +
    # versioned processors. These gates make the contract enforceable at the
    # moment a mix is frozen instead of relying on agent discipline.

    VERIFY_RENDER_TOLERANCE = 1e-6  # comfortably above 24-bit quantization (~6e-8)

    @staticmethod
    def _check_template_registered(template: str | None, allow: bool = False) -> None:
        """A frozen recipe must execute through the template registry alone."""
        from dj_mix.engine.template_registry import TemplateRegistry

        if template and template in TemplateRegistry.TEMPLATES \
                and TemplateRegistry.TEMPLATES[template].get("processor"):
            return
        if allow:
            print(f"  ⚠  template '{template}' is not registered — finalizing anyway "
                  "(--allow-unregistered-template)")
            return
        raise ValueError(
            f"Template '{template}' has no registered processor — this recipe "
            "cannot be rebuilt without its build script.\n"
            "  Port the script's audible operations first:\n"
            "    1. If an existing template covers them, rewrite the recipe "
            "against that template.\n"
            "    2. Otherwise add a processor under engine/processors/, a schema "
            "under schemas/templates/, and register it in "
            "engine/template_registry.py (see grid_chop_transition for a model).\n"
            "  Escape hatch (unsafe): --allow-unregistered-template."
        )

    def _prepare_tracks(
        self,
        snapshot: dict,
        *,
        promote_tracks: bool = False,
        skip_location_check: bool = False,
    ) -> None:
        """Pin every source track to tracks/used/ and a verified fingerprint.

        Mutates *snapshot* in place: promoted tracks get their path rewritten
        to the tracks/used/ copy, and missing fingerprints are stamped.
        """
        from dj_mix.engine.track_fingerprint import stamp_track, validate_fingerprint

        used_dir = self.tracks_used_dir.resolve()
        for role, track in snapshot.get("tracks", {}).items():
            path_str = track.get("path")
            if not path_str:
                continue
            path = Path(path_str).resolve()
            if not path.is_file():
                raise FileNotFoundError(f"[{role}] source track not found: {path}")

            if not path.is_relative_to(used_dir):
                if skip_location_check:
                    print(f"  ⚠  [{role}] outside tracks/used/: {path} "
                          "(--skip-track-location-check)")
                elif promote_tracks:
                    used_dir.mkdir(parents=True, exist_ok=True)
                    dest = used_dir / path.name
                    if dest.exists():
                        if self._sha256(dest) != self._sha256(path):
                            raise FileExistsError(
                                f"[{role}] cannot promote {path.name}: a different "
                                f"file with that name already exists in tracks/used/"
                            )
                    else:
                        shutil.copy2(path, dest)
                    print(f"  ✓  [{role}] promoted to tracks/used/: {path.name}")
                    track["path"] = str(dest)
                    path = dest
                else:
                    raise ValueError(
                        f"[{role}] source track lives outside tracks/used/: {path}\n"
                        "  Finalized recipes may only reference tracks/used/ so "
                        "that approved mixes stay reproducible after cleanup of "
                        "volatile areas (tracks/considering/ etc.).\n"
                        "  Fix: pass --promote-tracks to copy it into tracks/used/ "
                        "and rewrite the frozen recipe.\n"
                        "  Escape hatch (unsafe): --skip-track-location-check."
                    )

            if track.get("sha256_prefix") or track.get("duration_s") is not None:
                ok, msg = validate_fingerprint(
                    path=str(path),
                    expected_duration_s=track.get("duration_s"),
                    expected_sha256_prefix=track.get("sha256_prefix"),
                )
                if not ok:
                    raise ValueError(
                        f"[{role}] fingerprint mismatch: {msg}\n"
                        "  The source file changed after the recipe's timing "
                        "parameters were written. Re-verify the timings, re-run "
                        "`dj-mix stamp`, and re-render before finalizing."
                    )
            else:
                stamped = stamp_track(dict(track))
                track.update(stamped)
                print(f"  ✓  [{role}] fingerprint stamped at freeze: "
                      f"{stamped.get('sha256_prefix')}")

    def _verify_render(self, snapshot: dict, approved_audio: Path) -> None:
        """Re-render the frozen recipe via the registry and compare with the
        approved candidate audio. Raises on any audible difference."""
        import tempfile

        import numpy as np
        import soundfile as sf

        from dj_mix.engine.mix_config import MixConfig
        from dj_mix.engine.template_registry import TemplateRegistry

        data = json.loads(json.dumps(snapshot))
        with tempfile.TemporaryDirectory(prefix="mixin_verify_") as tmp:
            recipe = data.setdefault("recipe", {})
            recipe["output_path"] = str(Path(tmp) / "verify.flac")
            for key in ("check_a_to_b", "check_b_to_c", "check_excerpt"):
                if recipe.get(key):
                    recipe[key] = str(Path(tmp) / f"{key}.flac")
            print("  verify-render: rebuilding from the frozen recipe …")
            result = TemplateRegistry.instantiate(MixConfig.from_dict(data))

            rendered, _ = sf.read(str(result.output_path), dtype="float32")
            approved, _ = sf.read(str(approved_audio), dtype="float32")
            if rendered.shape != approved.shape:
                raise RuntimeError(
                    f"verify-render failed: length mismatch — approved "
                    f"{approved.shape} vs rebuilt {rendered.shape}. The recipe "
                    "does not describe the approved audio."
                )
            max_diff = float(np.max(np.abs(rendered - approved)))
            if max_diff > self.VERIFY_RENDER_TOLERANCE:
                raise RuntimeError(
                    f"verify-render failed: max sample difference {max_diff:.3e} "
                    f"exceeds tolerance {self.VERIFY_RENDER_TOLERANCE:.0e}. The "
                    "approved audio was not produced by this recipe — find the "
                    "missing parameters before freezing."
                )
            print(f"  ✓  verify-render passed (max diff {max_diff:.1e})")

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as source:
            for chunk in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    @staticmethod
    def _load_json(path: Path) -> dict:
        with path.open(encoding="utf-8") as source:
            return json.load(source)

    def finalize_multi(
        self,
        audio_path: str | Path,
        recipe_paths: list[str | Path],
        final_name: Optional[str] = None,
        build_script: str | Path | None = None,
        notes: str | None = None,
        promote_tracks: bool = False,
        verify_render: bool = False,
        allow_unregistered_template: bool = False,
        skip_track_location_check: bool = False,
    ) -> dict:
        """Finalize a multi-recipe chain (e.g. A→B→C) as a single audio artifact.

        Each recipe is frozen independently under its own config_id directory.
        The build script is archived under the first recipe's config_id.
        One event is appended to the logs with a `recipe_paths` array.
        """
        if not recipe_paths:
            raise ValueError("At least one recipe path is required")
        if len(recipe_paths) == 1:
            return self.finalize(
                audio_path=audio_path,
                recipe_path=recipe_paths[0],
                final_name=final_name,
                build_script=build_script,
                notes=notes,
                promote_tracks=promote_tracks,
                verify_render=verify_render,
                allow_unregistered_template=allow_unregistered_template,
                skip_track_location_check=skip_track_location_check,
            )
        if verify_render:
            print(
                "  ⚠  --verify-render compares one recipe's render with the "
                "approved audio; a multi-recipe chain has no single recipe to "
                "compare, so the check is skipped. Verify the chain manually."
            )

        audio_path = Path(audio_path).resolve()
        if not audio_path.is_file():
            raise FileNotFoundError(f"Audio candidate not found: {audio_path}")

        resolved_recipes = []
        for rp in recipe_paths:
            p = Path(rp).resolve()
            if not p.is_file():
                raise FileNotFoundError(f"Recipe not found: {p}")
            resolved_recipes.append(p)

        build_script_path = Path(build_script).resolve() if build_script else None
        if build_script_path and not build_script_path.is_file():
            raise FileNotFoundError(f"Build script not found: {build_script_path}")

        # Gates run on every recipe before anything is moved or written.
        prepared: list[tuple[Path, dict, str, str]] = []
        first_config_id = None
        for recipe_path in resolved_recipes:
            recipe = self._load_json(recipe_path)
            metadata = recipe.get("metadata", {})
            config_id = metadata.get("id")
            version = metadata.get("version")
            if not config_id or not version:
                raise ValueError(f"Recipe metadata must include id and version: {recipe_path}")
            if first_config_id is None:
                first_config_id = config_id
            snapshot = json.loads(json.dumps(recipe))
            self._check_template_registered(
                metadata.get("template"), allow=allow_unregistered_template,
            )
            self._prepare_tracks(
                snapshot,
                promote_tracks=promote_tracks,
                skip_location_check=skip_track_location_check,
            )
            prepared.append((recipe_path, snapshot, config_id, version))

        self.parts_dir.mkdir(parents=True, exist_ok=True)
        self.data_dir.mkdir(parents=True, exist_ok=True)

        # Move audio once.
        destination = self.parts_dir / (final_name or audio_path.name)
        source_hash = self._sha256(audio_path)
        if destination.exists() and destination.resolve() != audio_path:
            if self._sha256(destination) != source_hash:
                raise FileExistsError(f"Different final audio already exists: {destination}")
            audio_path.unlink()
        elif destination.resolve() != audio_path:
            shutil.move(str(audio_path), str(destination))

        finalized_ts = datetime.now().astimezone().isoformat(timespec="seconds")

        frozen_paths: list[str] = []
        for recipe_path, snapshot, config_id, version in prepared:
            final_recipe_dir = self.final_recipe_root / config_id
            final_recipe_dir.mkdir(parents=True, exist_ok=True)
            recipe_snapshot = final_recipe_dir / f"{version}.json"
            auto_splice = _extract_splice(snapshot)
            if auto_splice:
                snapshot["splice"] = auto_splice
            snapshot.setdefault("metadata", {})
            snapshot["metadata"].update(
                {
                    "status": "final",
                    "finalized_ts": finalized_ts,
                    "final_audio_path": str(destination),
                    "final_audio_sha256": source_hash,
                }
            )
            with recipe_snapshot.open("w", encoding="utf-8") as target:
                json.dump(snapshot, target, ensure_ascii=False, indent=2)
                target.write("\n")
            frozen_paths.append(str(recipe_snapshot))

        # Archive build script under the first recipe's config_id.
        saved_script = None
        if build_script_path:
            script_dir = self.recipe_archive_root / first_config_id / "build_scripts"
            script_dir.mkdir(parents=True, exist_ok=True)
            saved_script = script_dir / build_script_path.name
            if saved_script.resolve() != build_script_path:
                shutil.copy2(build_script_path, saved_script)

        event = {
            "event": "finalized",
            "task_id": first_config_id,
            "audio_path": str(destination),
            "audio_sha256": source_hash,
            "recipe_paths": frozen_paths,
            "build_script": str(saved_script) if saved_script else None,
            "notes": notes,
            "ts": finalized_ts,
        }
        for log_name in ("finalized_mixes.jsonl", "mix_choices.jsonl"):
            with (self.data_dir / log_name).open("a", encoding="utf-8") as log:
                log.write(json.dumps(event, ensure_ascii=False) + "\n")

        return event

    def _finalize_3track_split(
        self,
        audio_path: Path,
        recipe: dict,
        final_name: str | None,
        build_script: str | Path | None,
        notes: str | None,
        promote_tracks: bool,
        skip_track_location_check: bool,
    ) -> dict:
        """Freeze a 3-track recipe as two separate 2-track recipe files."""
        a_to_b, b_to_c = _split_3track_recipe(recipe)
        original_id = recipe.get("metadata", {}).get("id", "unknown")
        print(f"  3-track recipe detected ({original_id}): splitting into "
              f"_a_to_b and _b_to_c")

        build_script_path = Path(build_script).resolve() if build_script else None
        if build_script_path and not build_script_path.is_file():
            raise FileNotFoundError(f"Build script not found: {build_script_path}")

        # Gates: validate both halves before touching any files.
        prepared = []
        for sub in (a_to_b, b_to_c):
            snapshot = sub  # already a deep copy from _split_3track_recipe
            self._prepare_tracks(
                snapshot,
                promote_tracks=promote_tracks,
                skip_location_check=skip_track_location_check,
            )
            config_id = snapshot["metadata"]["id"]
            version = snapshot["metadata"].get("version", "v01")
            prepared.append((snapshot, config_id, version))

        self.parts_dir.mkdir(parents=True, exist_ok=True)
        self.data_dir.mkdir(parents=True, exist_ok=True)

        destination = self.parts_dir / (final_name or audio_path.name)
        source_hash = self._sha256(audio_path)
        if destination.exists() and destination.resolve() != audio_path:
            if self._sha256(destination) != source_hash:
                raise FileExistsError(f"Different final audio already exists: {destination}")
            audio_path.unlink()
        elif destination.resolve() != audio_path:
            shutil.move(str(audio_path), str(destination))

        finalized_ts = datetime.now().astimezone().isoformat(timespec="seconds")
        frozen_paths: list[str] = []

        for snapshot, config_id, version in prepared:
            final_recipe_dir = self.final_recipe_root / config_id
            final_recipe_dir.mkdir(parents=True, exist_ok=True)
            auto_splice = _extract_splice(snapshot)
            if auto_splice:
                snapshot["splice"] = auto_splice
            snapshot["metadata"].update({
                "status": "final",
                "finalized_ts": finalized_ts,
                "final_audio_path": str(destination),
                "final_audio_sha256": source_hash,
            })
            recipe_snapshot = final_recipe_dir / f"{version}.json"
            with recipe_snapshot.open("w", encoding="utf-8") as target:
                json.dump(snapshot, target, ensure_ascii=False, indent=2)
                target.write("\n")
            frozen_paths.append(str(recipe_snapshot))
            print(f"  ✓  frozen: {recipe_snapshot}")

        saved_script = None
        if build_script_path:
            script_dir = self.recipe_archive_root / prepared[0][1] / "build_scripts"
            script_dir.mkdir(parents=True, exist_ok=True)
            saved_script = script_dir / build_script_path.name
            if saved_script.resolve() != build_script_path:
                shutil.copy2(build_script_path, saved_script)

        event = {
            "event": "finalized",
            "task_id": original_id,
            "audio_path": str(destination),
            "audio_sha256": source_hash,
            "recipe_paths": frozen_paths,
            "split_from_3track": original_id,
            "build_script": str(saved_script) if saved_script else None,
            "notes": notes,
            "ts": finalized_ts,
        }
        for log_name in ("finalized_mixes.jsonl", "mix_choices.jsonl"):
            with (self.data_dir / log_name).open("a", encoding="utf-8") as log:
                log.write(json.dumps(event, ensure_ascii=False) + "\n")

        return event

    def finalize(
        self,
        audio_path: str | Path,
        recipe_path: str | Path,
        final_name: Optional[str] = None,
        build_script: str | Path | None = None,
        notes: str | None = None,
        splice_a_out: float | None = None,
        splice_b_src: float | None = None,
        promote_tracks: bool = False,
        verify_render: bool = False,
        allow_unregistered_template: bool = False,
        skip_track_location_check: bool = False,
    ) -> dict:
        audio_path = Path(audio_path).resolve()
        recipe_path = Path(recipe_path).resolve()
        if not audio_path.is_file():
            raise FileNotFoundError(f"Audio candidate not found: {audio_path}")
        if not recipe_path.is_file():
            raise FileNotFoundError(f"Recipe not found: {recipe_path}")

        recipe = self._load_json(recipe_path)

        # 3-track recipes are split into two 2-track recipes automatically.
        if _is_3track_recipe(recipe):
            if verify_render:
                raise ValueError(
                    "--verify-render is not supported for 3-track recipes "
                    "(no single-recipe render to compare against)"
                )
            return self._finalize_3track_split(
                audio_path=audio_path,
                recipe=recipe,
                final_name=final_name,
                build_script=build_script,
                notes=notes,
                promote_tracks=promote_tracks,
                skip_track_location_check=skip_track_location_check,
            )

        metadata = recipe.get("metadata", {})
        config_id = metadata.get("id")
        version = metadata.get("version")
        if not config_id or not version:
            raise ValueError("Recipe metadata must include id and version")

        build_script_path = Path(build_script).resolve() if build_script else None
        if build_script_path and not build_script_path.is_file():
            raise FileNotFoundError(f"Build script not found: {build_script_path}")

        # Gates run before anything is moved or written.
        snapshot = json.loads(json.dumps(recipe))
        self._check_template_registered(
            metadata.get("template"), allow=allow_unregistered_template,
        )
        self._prepare_tracks(
            snapshot,
            promote_tracks=promote_tracks,
            skip_location_check=skip_track_location_check,
        )
        if verify_render:
            self._verify_render(snapshot, audio_path)

        self.parts_dir.mkdir(parents=True, exist_ok=True)
        final_recipe_dir = self.final_recipe_root / config_id
        final_recipe_dir.mkdir(parents=True, exist_ok=True)
        self.data_dir.mkdir(parents=True, exist_ok=True)

        destination = self.parts_dir / (final_name or audio_path.name)
        source_hash = self._sha256(audio_path)
        if destination.exists() and destination.resolve() != audio_path:
            if self._sha256(destination) != source_hash:
                raise FileExistsError(f"Different final audio already exists: {destination}")
            audio_path.unlink()
        elif destination.resolve() != audio_path:
            shutil.move(str(audio_path), str(destination))

        recipe_snapshot = final_recipe_dir / f"{version}.json"
        finalized_ts = datetime.now().astimezone().isoformat(timespec="seconds")

        # Derive or accept splice handoff parameters.
        auto_splice = _extract_splice(snapshot)
        if splice_a_out is not None or splice_b_src is not None:
            # Manual override wins; merge over auto values.
            splice_info = auto_splice or {}
            if splice_a_out is not None:
                splice_info["a_out_s"] = round(float(splice_a_out), 6)
            if splice_b_src is not None:
                splice_info["b_src_at_a_out_s"] = round(float(splice_b_src), 6)
            splice_info.pop("_note", None)
        else:
            splice_info = auto_splice
        if splice_info:
            snapshot["splice"] = splice_info

        snapshot.setdefault("metadata", {})
        snapshot["metadata"].update(
            {
                "status": "final",
                "finalized_ts": finalized_ts,
                "final_audio_path": str(destination),
                "final_audio_sha256": source_hash,
            }
        )
        with recipe_snapshot.open("w", encoding="utf-8") as target:
            json.dump(snapshot, target, ensure_ascii=False, indent=2)
            target.write("\n")

        saved_script = None
        if build_script_path:
            script_dir = self.recipe_archive_root / config_id / "build_scripts"
            script_dir.mkdir(parents=True, exist_ok=True)
            saved_script = script_dir / build_script_path.name
            if saved_script.resolve() != build_script_path:
                shutil.copy2(build_script_path, saved_script)

        event = {
            "event": "finalized",
            "task_id": config_id,
            "version": version,
            "audio_path": str(destination),
            "audio_sha256": source_hash,
            "recipe_path": str(recipe_snapshot),
            "build_script": str(saved_script) if saved_script else None,
            "notes": notes,
            "ts": finalized_ts,
        }
        for log_name in ("finalized_mixes.jsonl", "mix_choices.jsonl"):
            with (self.data_dir / log_name).open("a", encoding="utf-8") as log:
                log.write(json.dumps(event, ensure_ascii=False) + "\n")

        return event
