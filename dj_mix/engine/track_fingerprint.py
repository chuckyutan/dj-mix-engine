"""Audio file fingerprinting for recipe validation.

Stores a duration and SHA-256 prefix alongside each track path so that
assembly-time validation can detect when a source file has been replaced
or regenerated after timing parameters were computed.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Optional, Tuple

import soundfile as sf

# Number of bytes to hash (first 1 MB — fast and sufficient for change detection).
_HASH_BYTES = 1024 * 1024
_PREFIX_LEN = 16


def compute_fingerprint(path: str | Path) -> Tuple[float, str]:
    """Return (duration_s, sha256_prefix) for an audio file.

    Only reads the file header for duration and the first 1 MB for the hash,
    so it runs quickly even on large FLACs.
    """
    path = Path(path)
    info = sf.info(str(path))
    duration_s: float = info.duration

    sha = hashlib.sha256()
    with open(path, "rb") as fh:
        sha.update(fh.read(_HASH_BYTES))
    sha256_prefix = sha.hexdigest()[:_PREFIX_LEN]

    return duration_s, sha256_prefix


def validate_fingerprint(
    path: str | Path,
    expected_duration_s: Optional[float],
    expected_sha256_prefix: Optional[str],
    tolerance_s: float = 0.1,
) -> Tuple[bool, str]:
    """Check that *path* matches the fingerprint stored in a recipe.

    Returns (ok, human-readable message).

    Rules:
    - If both expected values are None, there is nothing to check; returns ok
      with a note so callers can log the gap.
    - Duration mismatch within *tolerance_s* is acceptable (resampling /
      minor trimming).
    - Hash mismatch means the file was replaced or regenerated — this is the
      key signal that timing parameters computed against the old file are stale.
    """
    path = Path(path)
    if not path.exists():
        return False, f"source file not found: {path}"

    if expected_duration_s is None and expected_sha256_prefix is None:
        return True, "no fingerprint stored — consider running `dj-mix stamp`"

    duration_s, sha256_prefix = compute_fingerprint(path)
    issues: list[str] = []

    if expected_duration_s is not None:
        delta = duration_s - expected_duration_s
        if abs(delta) > tolerance_s:
            issues.append(
                f"duration mismatch: recipe={expected_duration_s:.3f}s, "
                f"file={duration_s:.3f}s (Δ={delta:+.3f}s)"
            )

    if expected_sha256_prefix is not None:
        if sha256_prefix != expected_sha256_prefix:
            issues.append(
                f"hash mismatch: recipe={expected_sha256_prefix}, "
                f"file={sha256_prefix} — file changed since recipe was written"
            )

    if issues:
        return False, "; ".join(issues)
    return True, f"ok (duration={duration_s:.3f}s, hash={sha256_prefix})"


def stamp_track(track_dict: dict) -> dict:
    """Return a copy of *track_dict* with duration_s and sha256_prefix filled in.

    Skips stamping if the path key is absent or the file does not exist.
    """
    path_str = track_dict.get("path")
    if not path_str or not Path(path_str).exists():
        return track_dict
    duration_s, sha256_prefix = compute_fingerprint(path_str)
    return {
        **track_dict,
        "duration_s": round(duration_s, 3),
        "sha256_prefix": sha256_prefix,
    }
