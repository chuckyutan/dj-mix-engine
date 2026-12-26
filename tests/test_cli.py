"""The dj-mix command itself: no audio is rendered here."""
import importlib
import json

import pytest

from dj_mix import paths
from dj_mix.cli import main as cli


def test_every_command_module_imports():
    for module in {module for module, _ in cli.COMMANDS.values()}:
        importlib.import_module(module)


def test_help_lists_the_commands(capsys):
    assert cli.main(["--help"]) in (0, None)
    out = capsys.readouterr().out
    for name in ("analyze", "beatmatch", "liveset", "demo", "doctor"):
        assert name in out


def test_unknown_command_fails():
    assert cli.main(["no-such-command"]) not in (0, None)


def test_analyze_refuses_a_missing_project():
    with pytest.raises(SystemExit) as e:
        cli.main(["analyze", "--project", "no such project"])
    assert e.value.code not in (0, None)


def test_home_override(tmp_path, monkeypatch):
    monkeypatch.setenv("DJ_MIX_HOME", str(tmp_path))
    assert paths.workspace_root() == tmp_path.resolve()


def test_choices_log_appends(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "CHOICES_LOG", tmp_path / "data" / "choices.jsonl")
    paths.log_choice({"a": 1})
    paths.log_choice({"a": 2})
    assert [json.loads(x)["a"] for x in paths.CHOICES_LOG.read_text().splitlines()] == [1, 2]
