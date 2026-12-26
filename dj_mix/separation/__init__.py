"""Separation layer — Demucs stems (vocals / drums / bass / other).

Stems should be cached under projects/<name>/stems/<track_stem>/.
"""

from .separate import load_cached_stems, separate_stems
from .vocal_detect import find_first_vocal_phrase, vocals_active_envelope

__all__ = [
    "separate_stems", "load_cached_stems",
    "find_first_vocal_phrase", "vocals_active_envelope",
]
