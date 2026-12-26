"""Track analysis: tempo, key, beat grid, sections, phrases and per-bar envelopes.

``analyze_track`` runs the whole pipeline and caches its result as JSON + NPZ.
"""

from .analyze import AnalysisResult, analyze_track, load_analysis

__all__ = ["AnalysisResult", "analyze_track", "load_analysis"]
