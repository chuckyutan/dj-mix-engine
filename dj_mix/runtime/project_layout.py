"""Canonical paths for a DJ mix project."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from dj_mix.paths import ROOT


@dataclass(frozen=True)
class ProjectLayout:
    root: Path

    @classmethod
    def named(
        cls,
        name: str,
        system_root: str | Path | None = None,
    ) -> "ProjectLayout":
        base = (
            Path(system_root).resolve()
            if system_root
            else ROOT
        )
        return cls(base / "projects" / name)

    @property
    def tracks(self) -> Path:
        return self.root / "tracks"

    @property
    def recipe_configs(self) -> Path:
        return self.recipe_active

    @property
    def recipe_active(self) -> Path:
        return self.root / "recipes" / "active"

    @property
    def recipe_final(self) -> Path:
        return self.root / "recipes" / "final"

    @property
    def recipe_archive(self) -> Path:
        return self.root / "recipes" / "archive"

    @property
    def recipe_scripts(self) -> Path:
        return self.root / "recipes" / "scripts"

    @property
    def candidates(self) -> Path:
        return self.root / "renders" / "candidates" / "active"

    @property
    def candidate_checks(self) -> Path:
        return self.root / "renders" / "candidates" / "checks"

    @property
    def candidate_archive(self) -> Path:
        return self.root / "renders" / "candidates" / "archive"

    @property
    def final(self) -> Path:
        return self.root / "renders" / "final"
