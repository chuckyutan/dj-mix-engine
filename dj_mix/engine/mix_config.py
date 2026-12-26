"""Data structures for mix configuration."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional


@dataclass
class TrackConfig:
    """Configuration for a single audio track."""
    path: str
    role: Optional[str] = None
    start_src_s: Optional[float] = None
    end_src_s: Optional[float] = None
    # Fingerprint fields — set by `dj-mix stamp` and validated at assembly time.
    duration_s: Optional[float] = None
    sha256_prefix: Optional[str] = None


@dataclass
class Metadata:
    """Metadata about a mix recipe."""
    id: str
    version: str
    template: str
    created_ts: str
    parent_version: Optional[str] = None
    notes: Optional[str] = None

    @classmethod
    def from_dict(cls, data: dict) -> Metadata:
        """Create from dict, filling in created_ts if missing."""
        if 'created_ts' not in data:
            data['created_ts'] = datetime.now().isoformat()
        return cls(**{k: data.get(k) for k in ['id', 'version', 'template', 'created_ts', 'parent_version', 'notes']})


@dataclass
class MixConfig:
    """Complete mix configuration."""
    metadata: Metadata
    tracks: Dict[str, TrackConfig]
    recipe: Dict[str, Any]

    @classmethod
    def from_dict(cls, data: dict) -> MixConfig:
        """Create from dictionary (parsed JSON)."""
        return cls(
            metadata=Metadata.from_dict(data['metadata']),
            tracks={
                k: TrackConfig(
                    path=v['path'],
                    role=v.get('role'),
                    start_src_s=v.get('start_src_s'),
                    end_src_s=v.get('end_src_s'),
                    duration_s=v.get('duration_s'),
                    sha256_prefix=v.get('sha256_prefix'),
                )
                for k, v in data['tracks'].items()
            },
            recipe=data['recipe'],
        )

    @classmethod
    def from_json_file(cls, path: str | Path) -> MixConfig:
        """Load from JSON file."""
        with open(path) as f:
            data = json.load(f)
        return cls.from_dict(data)

    def to_dict(self) -> dict:
        """Convert to dictionary for JSON serialization."""
        return {
            'metadata': asdict(self.metadata),
            'tracks': {
                k: {
                    'path': v.path,
                    **(({'role': v.role} if v.role else {})),
                    **(({'start_src_s': v.start_src_s} if v.start_src_s is not None else {})),
                    **(({'end_src_s': v.end_src_s} if v.end_src_s is not None else {})),
                    **(({'duration_s': v.duration_s} if v.duration_s is not None else {})),
                    **(({'sha256_prefix': v.sha256_prefix} if v.sha256_prefix is not None else {})),
                }
                for k, v in self.tracks.items()
            },
            'recipe': self.recipe,
        }

    def save_json(self, path: str | Path) -> None:
        """Save to JSON file."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
        print(f"Saved: {path}")
