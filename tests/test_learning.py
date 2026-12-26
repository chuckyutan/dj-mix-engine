"""Tests for the preference-learning helpers (recall + distillation tracking)."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from dj_mix.runtime.learning import LearningStore, _id_match, _track_tokens


def _write_log(data_dir: Path, events: list[dict]) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    with (data_dir / "mix_choices.jsonl").open("w", encoding="utf-8") as f:
        for e in events:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")


def _sample_events() -> list[dict]:
    return [
        {
            "event": "output",
            "task_id": "alpha_to_beta_20260601",
            "context": {"sources": [
                {"path": "/x/tracks/used/Alpha.flac", "role": "a"},
                {"path": "/x/tracks/used/Beta.flac", "role": "b"},
            ]},
            "ts": "2026-06-01T10:00:00+07:00",
        },
        {
            "event": "response", "task_id": "alpha_to_beta_20260601", "type": "accept",
            "text": "Done. Enters thin with HPF 1500Hz→40Hz, 48s xfade.",
            "ts": "2026-06-01T12:00:00+07:00",
            "ref_output": "/x/renders/final/alpha_beta.flac",
        },
        {
            "event": "response", "task_id": "gamma_to_delta_20260605_v02", "type": "reject",
            "text": "Rejected. The double kick is distracting.",
            "ts": "2026-06-05T09:00:00+07:00",
        },
        {
            "event": "finalized", "task_id": "alpha_to_beta_20260601", "version": "v03",
            "recipe_path": "/x/recipes/final/alpha_to_beta_20260601/v03.json",
            "ts": "2026-06-01T13:00:00+07:00",
        },
    ]


class TestMatchHelpers:
    def test_id_match_version_agnostic(self):
        assert _id_match("gamma_to_delta_20260605_v02", "gamma_to_delta_20260605")
        assert _id_match("gamma_to_delta_20260605", "gamma_to_delta_20260605_v07")
        assert not _id_match("alpha_to_beta_20260601", "gamma_to_delta_20260605")
        print("✓ id match is version-agnostic")

    def test_track_tokens_strip_numbers_and_ext(self):
        toks = _track_tokens("/x/used/10. Artist - TITLE400F10.flac")
        assert "title400f10" in toks
        assert "10" not in toks  # bare track number dropped
        print("✓ track tokens drop numbers/extension")


class TestRecall:
    def test_recall_by_config_id(self, tmp_path):
        _write_log(tmp_path, _sample_events())
        store = LearningStore(tmp_path)
        res = store.recall(config_id="alpha_to_beta_20260601")
        assert len(res.responses) == 1
        assert res.responses[0]["type"] == "accept"
        assert any(f["version"] == "v03" for f in res.finalized)
        print("✓ recall by config-id returns response + finalized")

    def test_recall_by_track_links_via_output(self, tmp_path):
        _write_log(tmp_path, _sample_events())
        store = LearningStore(tmp_path)
        # Alpha.flac only appears in an output event, not in any response text;
        # the link must come through context.sources.
        res = store.recall(tracks=["/somewhere/else/Alpha.flac"])
        assert [r["task_id"] for r in res.responses] == ["alpha_to_beta_20260601"]
        print("✓ recall links tracks to responses via logged output sources")

    def test_recall_query_keyword(self, tmp_path):
        _write_log(tmp_path, _sample_events())
        store = LearningStore(tmp_path)
        res = store.recall(query="HPF")
        assert len(res.responses) == 1
        assert "HPF" in res.responses[0]["text"]
        print("✓ recall by free-text query matches feedback text")

    def test_recall_no_filter_returns_recent(self, tmp_path):
        _write_log(tmp_path, _sample_events())
        store = LearningStore(tmp_path)
        res = store.recall(limit=1)
        # Most recent response first.
        assert res.responses[0]["task_id"] == "gamma_to_delta_20260605_v02"
        print("✓ recall with no filter returns most recent feedback")

    def test_recall_preference_lines(self, tmp_path):
        _write_log(tmp_path, _sample_events())
        (tmp_path / "preferences.md").write_text(
            "# prof\n- **B often enters thin through an HPF, then opens up**\n"
            "- unrelated line\n",
            encoding="utf-8",
        )
        store = LearningStore(tmp_path)
        res = store.recall(query="HPF")
        assert any("HPF" in line for line in res.preference_lines)
        assert all("unrelated" not in line for line in res.preference_lines)
        print("✓ recall surfaces matching preferences.md bullets")


class TestDistillation:
    def test_seed_marks_existing_as_distilled(self, tmp_path):
        _write_log(tmp_path, _sample_events())
        store = LearningStore(tmp_path)
        assert store.ensure_seeded() is True
        assert store.pending_responses() == []  # existing feedback baselined
        assert store.ensure_seeded() is False  # idempotent
        print("✓ seeding baselines existing feedback, idempotent")

    def test_new_response_becomes_pending(self, tmp_path):
        _write_log(tmp_path, _sample_events())
        store = LearningStore(tmp_path)
        store.ensure_seeded()
        store.append_event({
            "event": "response", "task_id": "new_mix_20260614", "type": "refine",
            "text": "Fade it out more slowly.", "ts": "2026-06-14T08:00:00+07:00",
        })
        pending = store.pending_responses()
        assert [r["task_id"] for r in pending] == ["new_mix_20260614"]
        print("✓ feedback logged after seeding is pending")

    def test_mark_distilled_clears_pending(self, tmp_path):
        _write_log(tmp_path, _sample_events())
        store = LearningStore(tmp_path)
        store.ensure_seeded()
        store.append_event({
            "event": "response", "task_id": "new_mix_20260614", "type": "refine",
            "text": "HPF a little lower.", "ts": "2026-06-14T08:00:00+07:00",
        })
        added = store.mark_distilled(r["ts"] for r in store.pending_responses())
        assert added == 1
        assert store.pending_responses() == []
        print("✓ mark_distilled clears pending")

    def test_keyword_frequencies(self, tmp_path):
        store = LearningStore(tmp_path)
        responses = [
            {"text": "HPF 1500Hz で薄く"},
            {"text": "HPF を低く、48s xfade"},
        ]
        freqs = dict(store.keyword_frequencies(responses))
        assert freqs.get("hpf") == 2
        print("✓ keyword frequencies cluster recurring tokens")
