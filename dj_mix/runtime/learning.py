"""Preference-learning helpers for the mix recipe system.

This module turns the append-only learning log (``data/mix_choices.jsonl``)
and the distilled preference profile (``data/preferences.md``) into two
half-automated workflows:

1. **recall** — surface the past feedback relevant to a new mix (by config id,
   source tracks, template, or free-text query) so a generation step is never
   blind to history.
2. **distillation tracking** — keep a watermark of which ``response`` events
   have already been folded into ``preferences.md`` so the agent only re-reads
   the *new* feedback, and ``suggest-preferences`` can list what still needs
   distilling.

The actual judgement (writing a good preference line) stays with the agent;
these helpers only marshal the raw material and track what has been processed.

All paths are injectable so the logic is unit-testable against a temp dir.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

from dj_mix.paths import ROOT

REPO_ROOT = ROOT
DEFAULT_DATA_DIR = REPO_ROOT / "data"

# Higher = stronger signal. Used only for display ordering, not filtering.
RESPONSE_RANK = {
    "accept": 4,
    "reject": 4,
    "filter": 3,
    "refine": 2,
    "refine_addendum": 1,
}

_VERSION_SUFFIX = re.compile(r"_v\d+$", re.IGNORECASE)
# Technical tokens worth clustering when suggesting preference lines.
_TOKEN_RE = re.compile(
    r"[A-Za-z][A-Za-z0-9]{2,}"  # HPF, LPF, xfade, BPM, bass...
    r"|\d+(?:\.\d+)?\s*(?:Hz|kHz|dB|s|秒|小節|bars?|BPM)",  # 1500Hz, -3dB, 56 bars (Japanese units too)
    re.IGNORECASE,
)
_STOPWORDS = {
    "the", "and", "for", "with", "from", "into", "version", "track", "tracks",
    "final", "flac", "mix", "user", "approved", "complete",
}


def _strip_version(task_id: str | None) -> str:
    return _VERSION_SUFFIX.sub("", task_id or "")


def _id_match(a: str | None, b: str | None) -> bool:
    """True when two task/config ids refer to the same mix (version-agnostic)."""
    if not a or not b:
        return False
    a2, b2 = _strip_version(a), _strip_version(b)
    return a2 == b2 or a2 in b2 or b2 in a2


def _track_tokens(path: str | None) -> set[str]:
    """Lowercased alphanumeric tokens from a track file name, minus track-number
    prefixes and the extension, for fuzzy matching against feedback text."""
    if not path:
        return set()
    stem = Path(path).stem.lower()
    return {t for t in re.split(r"[^a-z0-9]+", stem) if len(t) >= 3 and not t.isdigit()}


@dataclass
class RecallResult:
    responses: list[dict] = field(default_factory=list)
    preference_lines: list[str] = field(default_factory=list)
    finalized: list[dict] = field(default_factory=list)

    @property
    def is_empty(self) -> bool:
        return not (self.responses or self.preference_lines or self.finalized)


class LearningStore:
    """Read/query the learning log + preference profile, and track distillation."""

    def __init__(self, data_dir: str | Path = DEFAULT_DATA_DIR):
        self.data_dir = Path(data_dir)
        self.choices_path = self.data_dir / "mix_choices.jsonl"
        self.preferences_path = self.data_dir / "preferences.md"
        self.distilled_path = self.data_dir / "distilled.json"

    # ---- raw log access ----------------------------------------------------

    def events(self) -> list[dict]:
        if not self.choices_path.exists():
            return []
        out: list[dict] = []
        for line in self.choices_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return out

    def responses(self, events: list[dict] | None = None) -> list[dict]:
        events = self.events() if events is None else events
        return [e for e in events if e.get("event") == "response"]

    def append_event(self, event: dict) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        with self.choices_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")

    # ---- recall -------------------------------------------------------------

    def _task_ids_for_tracks(self, events: list[dict], tracks: Iterable[str]) -> set[str]:
        """Task ids of any output event whose source paths overlap ``tracks``."""
        wanted = {Path(t).name.lower() for t in tracks if t}
        if not wanted:
            return set()
        ids: set[str] = set()
        for e in events:
            if e.get("event") != "output":
                continue
            sources = (e.get("context") or {}).get("sources") or []
            names = {Path(s.get("path", "")).name.lower() for s in sources if s.get("path")}
            if names & wanted:
                ids.add(e.get("task_id"))
        return {i for i in ids if i}

    def recall(
        self,
        *,
        config_id: str | None = None,
        tracks: Iterable[str] | None = None,
        template: str | None = None,
        query: str | None = None,
        limit: int = 8,
    ) -> RecallResult:
        """Find the feedback most relevant to a (planned) mix.

        Scoring: id match (5) > track-link match (4) > each keyword hit (1).
        With no filter at all, returns the most recent ``limit`` responses.
        """
        tracks = list(tracks or [])
        events = self.events()
        responses = self.responses(events)

        keywords: set[str] = set()
        for t in tracks:
            keywords |= _track_tokens(t)
        if template:
            keywords.add(template.lower())
        if query:
            keywords |= {w.lower() for w in re.split(r"[\s,]+", query) if len(w) >= 3}

        linked_ids = self._task_ids_for_tracks(events, tracks)
        has_filter = bool(config_id or tracks or template or query)

        scored: list[tuple[int, str, dict]] = []
        for r in responses:
            score = 0
            if config_id and _id_match(r.get("task_id"), config_id):
                score += 5
            if r.get("task_id") in linked_ids:
                score += 4
            text = (r.get("text") or "").lower()
            for kw in keywords:
                if kw in text:
                    score += 1
            if has_filter and score == 0:
                continue
            scored.append((score, r.get("ts", ""), r))

        # Sort by score, then recency (ts ISO strings sort chronologically).
        scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
        if not has_filter:
            scored = scored[:limit]
        chosen = [r for _, _, r in scored[:limit]]

        pref_lines = self._matching_preference_lines(keywords) if keywords else []

        # Related finalized records (same mix) give the frozen recipe/notes.
        finalized = []
        if config_id or linked_ids:
            for e in events:
                if e.get("event") != "finalized":
                    continue
                tid = e.get("task_id")
                if (config_id and _id_match(tid, config_id)) or tid in linked_ids:
                    finalized.append(e)

        return RecallResult(
            responses=chosen,
            preference_lines=pref_lines,
            finalized=finalized,
        )

    def preference_bullets(self) -> list[str]:
        if not self.preferences_path.exists():
            return []
        bullets = []
        for raw in self.preferences_path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if line.startswith(("- ", "* ")):
                bullets.append(line)
        return bullets

    def _matching_preference_lines(self, keywords: set[str]) -> list[str]:
        out = []
        for line in self.preference_bullets():
            low = line.lower()
            if any(kw in low for kw in keywords):
                out.append(line)
        return out

    # ---- distillation tracking ---------------------------------------------

    def _load_distilled(self) -> set[str]:
        if not self.distilled_path.exists():
            return set()
        try:
            data = json.loads(self.distilled_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return set()
        return set(data.get("distilled_ts", []))

    def _save_distilled(self, ts_set: set[str]) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        payload = {"distilled_ts": sorted(ts_set)}
        self.distilled_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    def ensure_seeded(self) -> bool:
        """On first use, treat every existing response as already distilled
        (``preferences.md`` is assumed current). Returns True if it seeded."""
        if self.distilled_path.exists():
            return False
        existing = {r.get("ts") for r in self.responses() if r.get("ts")}
        self._save_distilled(existing)
        return True

    def pending_responses(self) -> list[dict]:
        """Responses logged since the last distillation, oldest first."""
        done = self._load_distilled()
        pending = [r for r in self.responses() if r.get("ts") and r["ts"] not in done]
        pending.sort(key=lambda r: r.get("ts", ""))
        return pending

    def mark_distilled(self, ts_values: Iterable[str]) -> int:
        done = self._load_distilled()
        before = len(done)
        done |= {ts for ts in ts_values if ts}
        self._save_distilled(done)
        return len(done) - before

    @staticmethod
    def keyword_frequencies(responses: list[dict]) -> list[tuple[str, int]]:
        """Cluster technical tokens across responses to hint at recurring themes."""
        from collections import Counter

        counter: Counter[str] = Counter()
        for r in responses:
            seen = set()
            for m in _TOKEN_RE.findall(r.get("text") or ""):
                tok = re.sub(r"\s+", "", m).lower()
                if tok in _STOPWORDS or len(tok) < 3:
                    continue
                seen.add(tok)
            counter.update(seen)
        return counter.most_common()
