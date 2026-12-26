"""Manage version deltas and config reconstruction."""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

from .project_layout import ProjectLayout


class DeltaManager:
    """Store and apply parameter deltas for efficient version tracking."""

    def __init__(self, recipe_root: str | Path | None = None, project: str | None = None):
        """Initialize with recipe storage root directory.

        Args:
            recipe_root: Base directory for storing recipe JSONs.
                        Defaults to the selected project's recipe configs.
        """
        if recipe_root is None:
            if project is None:
                raise ValueError("DeltaManager needs a recipe_root or a project")
            recipe_root = ProjectLayout.named(project).recipe_configs
        self.recipe_root = Path(recipe_root)
        self.recipe_root.mkdir(parents=True, exist_ok=True)

    def save_full_config(self, config_id: str, version: str, config_dict: dict) -> Path:
        """Save a full configuration as a versioned JSON file.

        Args:
            config_id: Task ID (e.g., 'track_a_to_track_b')
            version: Version string (e.g., 'v14')
            config_dict: Full config dict with metadata, tracks, recipe

        Returns:
            Path to saved file
        """
        config_dir = self.recipe_root / config_id
        config_dir.mkdir(parents=True, exist_ok=True)
        out_path = config_dir / f'{version}.json'
        with open(out_path, 'w') as f:
            json.dump(config_dict, f, indent=2)
        print(f"✓ Saved full config: {out_path}")
        return out_path

    def save_delta(
        self,
        config_id: str,
        version: str,
        parent_version: str,
        delta_dict: Dict[str, Dict[str, Any]],
        notes: str = None,
    ) -> Path:
        """Save a delta (only changes from parent version).

        Args:
            config_id: Task ID
            version: Current version
            parent_version: Parent version to diff against
            delta_dict: Dict of {dot.path.key: {'from': old, 'to': new}, ...}
            notes: Human-readable notes about the changes

        Returns:
            Path to saved delta file
        """
        config_dir = self.recipe_root / config_id
        config_dir.mkdir(parents=True, exist_ok=True)
        out_path = config_dir / f'{version}.delta.json'

        delta_obj = {
            'metadata': {
                'id': config_id,
                'version': version,
                'parent_version': parent_version,
                'created_ts': datetime.now().isoformat(),
                'notes': notes,
            },
            'delta': delta_dict,
        }

        with open(out_path, 'w') as f:
            json.dump(delta_obj, f, indent=2)
        print(f"✓ Saved delta: {out_path} ({len(delta_dict)} changes)")
        return out_path

    def load_full_config(self, config_id: str, version: str) -> dict:
        """Reconstruct a full config by walking the delta chain backwards.

        Args:
            config_id: Task ID
            version: Version to load

        Returns:
            Full config dict
        """
        config_dir = self._find_config_dir(config_id, version)

        # First try to load as a full config
        full_path = config_dir / f'{version}.json'
        if full_path.exists():
            with open(full_path) as f:
                return json.load(f)

        # Otherwise, walk the delta chain
        deltas = []
        current_ver = version
        visited = set()

        while current_ver:
            if current_ver in visited:
                raise RuntimeError(f"Circular delta chain detected at {current_ver}")
            visited.add(current_ver)

            full_path = config_dir / f'{current_ver}.json'
            if full_path.exists():
                with open(full_path) as f:
                    result = json.load(f)
                break

            legacy_base_path = config_dir / 'config.json'
            if legacy_base_path.exists():
                with open(legacy_base_path) as f:
                    legacy_base = json.load(f)
                legacy_version = legacy_base.get('metadata', {}).get('version', 'v01')
                if legacy_version == current_ver:
                    result = legacy_base
                    break

            delta_path = config_dir / f'{current_ver}.delta.json'
            if not delta_path.exists():
                raise FileNotFoundError(
                    f"No version {current_ver} found for {config_id}. "
                    f"Searched for both .json and .delta.json files."
                )

            with open(delta_path) as f:
                delta_obj = json.load(f)
            deltas.append(delta_obj)

            current_ver = delta_obj['metadata'].get('parent_version')

        if not deltas:
            return result

        # Apply from the oldest delta above the full base to the requested version.
        deltas.reverse()
        for i, delta_obj in enumerate(deltas, 1):
            result = self._apply_delta(result, self._normalize_delta(delta_obj))
            delta_metadata = delta_obj['metadata']
            ver = delta_metadata['version']
            result.setdefault('metadata', {})
            result['metadata'].update(
                {
                    'version': ver,
                    'parent_version': delta_metadata.get('parent_version'),
                    'created_ts': delta_metadata.get('created_ts'),
                    'notes': delta_metadata.get('notes'),
                }
            )
            print(f"  Applied delta {i}: {ver}")

        return result

    def _find_config_dir(self, config_id: str, version: str) -> Path:
        """Find a version across active, archived, and finalized recipes."""
        roots = [self.recipe_root]
        recipes_dir = self.recipe_root.parent
        if self.recipe_root.name in {"active", "archive", "final"}:
            roots.extend(
                recipes_dir / name
                for name in ("active", "archive", "final")
                if recipes_dir / name != self.recipe_root
            )

        fallback = self.recipe_root / config_id
        for root in roots:
            config_dir = root / config_id
            if any(
                (config_dir / filename).exists()
                for filename in (
                    f"{version}.json",
                    f"{version}.delta.json",
                    "config.json",
                )
            ):
                return config_dir
        return fallback

    @staticmethod
    def _apply_delta(config: dict, delta: Dict[str, Dict[str, Any]]) -> dict:
        """Apply a delta object to a config.

        Modifies config in-place and returns it.

        Args:
            config: Base configuration dict
            delta: Dict of {dot.path.key: {'from': old, 'to': new}, ...}

        Returns:
            Modified config
        """
        for dot_path, change in delta.items():
            parts = dot_path.split('.')
            obj = config

            # Navigate to the parent of the target
            for part in parts[:-1]:
                if part not in obj:
                    obj[part] = {}
                obj = obj[part]

            # Apply the change
            if change['to'] is None:
                # Delete the key
                if parts[-1] in obj:
                    del obj[parts[-1]]
            else:
                # Set or update
                obj[parts[-1]] = change['to']

        return config

    @staticmethod
    def compute_delta(
        old_config: dict,
        new_config: dict,
    ) -> Dict[str, Dict[str, Any]]:
        """Compute the delta between two configs.

        Only includes fields that changed (not the entire config).

        Args:
            old_config: Previous configuration
            new_config: New configuration

        Returns:
            Dict of {dot.path.key: {'from': old_value, 'to': new_value}, ...}
        """
        delta = {}

        def walk_diff(old: Any, new: Any, prefix: str = '') -> None:
            if isinstance(old, dict) and isinstance(new, dict):
                all_keys = set(old.keys()) | set(new.keys())
                for key in all_keys:
                    path = f'{prefix}.{key}' if prefix else key
                    if key not in old:
                        delta[path] = {'from': None, 'to': new[key]}
                    elif key not in new:
                        delta[path] = {'from': old[key], 'to': None}
                    elif old[key] != new[key]:
                        walk_diff(old[key], new[key], path)
            elif old != new:
                delta[prefix] = {'from': old, 'to': new}

        walk_diff(old_config, new_config)
        return delta

    @staticmethod
    def _normalize_delta(delta_obj: dict) -> dict:
        """Return the flat {path: {from, to}} delta mapping.

        Accepts both the canonical format ({"delta": {path: {from, to}}})
        and an older ad-hoc list format
        ({"changes": [{"path": ..., "from": ..., "to": ...}, ...]}).
        """
        if 'delta' in delta_obj:
            return delta_obj['delta']
        if 'changes' in delta_obj:
            return {
                ch['path']: {'from': ch.get('from'), 'to': ch.get('to')}
                for ch in delta_obj['changes']
            }
        raise KeyError("delta file has neither 'delta' nor 'changes'")

    def print_delta_summary(self, config_id: str, version: str) -> None:
        """Print a human-readable summary of a delta."""
        config_dir = self.recipe_root / config_id
        delta_path = config_dir / f'{version}.delta.json'

        if not delta_path.exists():
            print(f"No delta found: {delta_path}")
            return

        with open(delta_path) as f:
            delta_obj = json.load(f)

        meta = delta_obj['metadata']
        delta = self._normalize_delta(delta_obj)

        print(f"\n{config_id} {version}:")
        print(f"  Parent: {meta.get('parent_version', 'base')}")
        print(f"  Created: {meta['created_ts']}")
        if meta.get('notes'):
            print(f"  Notes: {meta['notes']}")
        print("  Changes:")
        for path, change in sorted(delta.items()):
            old_val = change['from']
            new_val = change['to']
            if new_val is None:
                print(f"    - {path}: {old_val} → (deleted)")
            elif old_val is None:
                print(f"    + {path}: (new) → {new_val}")
            else:
                print(f"    ~ {path}: {old_val} → {new_val}")
