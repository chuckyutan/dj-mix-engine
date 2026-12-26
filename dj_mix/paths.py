"""Where a workspace lives on disk.

A workspace is the folder that holds ``projects/`` (your mixes) and ``data/``
(logs, taste notes, caches). It is, in order:

1. ``$DJ_MIX_HOME`` when set;
2. the source checkout, when ``dj_mix`` runs from one;
3. the current directory, when ``dj_mix`` is installed as a package.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

PACKAGE = Path(__file__).resolve().parent
SCHEMAS = PACKAGE / "schemas"


def workspace_root() -> Path:
    home = os.environ.get("DJ_MIX_HOME")
    if home:
        return Path(home).expanduser().resolve()
    checkout = PACKAGE.parent
    if (checkout / "pyproject.toml").exists():
        return checkout
    return Path.cwd()


ROOT = workspace_root()
DATA = ROOT / "data"
CHOICES_LOG = DATA / "mix_choices.jsonl"


def log_choice(event: dict) -> None:
    """Append one event to the append-only mix log (``data/mix_choices.jsonl``)."""
    CHOICES_LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(CHOICES_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(event, ensure_ascii=False) + "\n")


def default_candidate(filename: str) -> Path:
    """Output path for a transition recipe that names none."""
    return ROOT / "renders" / filename
