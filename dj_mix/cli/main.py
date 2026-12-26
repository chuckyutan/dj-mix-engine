"""The ``dj-mix`` command: one entry point for every tool in the package."""
from __future__ import annotations

import importlib
import json
import os
import sys

# command -> (module, one-line help). Modules are imported only when used, so
# `dj-mix --help` stays instant and a missing optional dependency breaks one
# command instead of all of them.
GROUPS: list[tuple[str, dict[str, tuple[str, str]]]] = [
    ("Start here", {
        "doctor": ("dj_mix.cli.doctor", "check that Python packages and command-line tools work"),
        "demo": ("dj_mix.demo", "make synthetic tracks and mix them, start to finish"),
        "new": ("dj_mix.cli.main", "create an empty project under projects/"),
    }),
    ("Tracks", {
        "analyze": ("dj_mix.cli.recipes", "tempo, key, beat grid, phrases, per-bar energy"),
        "grid-refit": ("dj_mix.mix.grid_refit", "refit beat grids to the kicks (before beatmatching)"),
        "screen-texture": ("dj_mix.mix.screen_texture", "measure wetness, brightness, attack of files"),
        "clash": ("dj_mix.mix.harmonic_clash", "measure whether an overlap clashes harmonically"),
    }),
    ("Whole mixes from an arc-spec", {
        "beatmatch": ("dj_mix.mix.assemble_beatmatch", "render with every 4/4 track on one beat grid"),
        "gen-recipes": ("dj_mix.mix.gen_recipes", "arc-spec -> recipes + manifest, for `ambient`"),
        "ambient": ("dj_mix.mix.assemble_mix", "render at native tempo, for beatless music"),
        "overlays": ("dj_mix.mix.render_overlays", "add beds, textures and accents to a mix"),
        "master": ("dj_mix.cli.recipes", "set final loudness and true peak"),
    }),
    ("Design and check joins", {
        "arc-review": ("dj_mix.mix.arc_review", "read the whole spec: energy, tempo, repetition"),
        "entry-energy": ("dj_mix.mix.check_entry_energy", "does B have energy where the join hands over?"),
        "candidates": ("dj_mix.mix.critic_candidates", "propose and measure versions of one join"),
        "render-join": ("dj_mix.mix.render_join", "render one join instead of the whole mix"),
        "join-bench": ("dj_mix.mix.join_bench", "audition versions of a join, lock the chosen one"),
        "development": ("dj_mix.mix.development", "where a track peaks, and where it can loop"),
        "verify": ("dj_mix.mix.verify_mix", "holes, handoffs, kick phase, tempo of a render"),
        "ear-check": ("dj_mix.mix.ear_check", "flag joins likely to sound abrupt or cluttered"),
        "cue-sheet": ("dj_mix.mix.cue_sheet", "write a cue sheet"),
        "tracklist": ("dj_mix.mix.tracklist", "write a tracklist"),
    }),
    ("Liveset mixes", {
        "liveset": ("dj_mix.liveset.cli", "rebuild tracks from parts as one long piece"),
    }),
    ("Single transitions from a template", {
        "list-templates": ("dj_mix.cli.recipes", "list the transition templates"),
        "generate": ("dj_mix.cli.recipes", "write a recipe and render it"),
        "update-delta": ("dj_mix.cli.recipes", "change parameters as a new version"),
        "execute": ("dj_mix.cli.recipes", "render a recipe"),
        "assemble": ("dj_mix.cli.recipes", "render a chain of recipes in one pass"),
        "stamp": ("dj_mix.cli.recipes", "record source-file fingerprints in a recipe"),
        "finalize": ("dj_mix.cli.recipes", "freeze an approved render and its recipe"),
    }),
    ("Feedback log", {
        "log-response": ("dj_mix.cli.recipes", "record what a listener said about a render"),
        "recall": ("dj_mix.cli.recipes", "show past feedback for tracks or templates"),
        "suggest-preferences": ("dj_mix.cli.recipes", "list feedback not yet summarised"),
    }),
    ("Other", {
        "queue": ("dj_mix.gate", "show which heavy jobs are running or waiting"),
    }),
]
COMMANDS = {name: spec for _, group in GROUPS for name, spec in group.items()}

PROJECT_DIRS = (
    "tracks/used", "tracks/considering", "analysis", "stems",
    "recipes/configs", "recipes/active", "recipes/final", "recipes/archive",
    "renders/candidates/active", "renders/candidates/checks", "renders/final",
)


def _explain(e: Exception) -> str:
    if isinstance(e, ValueError) or type(e).__name__ == "LibsndfileError":
        return str(e)
    if isinstance(e, ModuleNotFoundError):
        if e.name in ("torch", "torchaudio", "demucs"):
            return "stem separation needs PyTorch and Demucs: pip install -e '.[stems]'"
        return f"missing Python package {e.name!r} (run `dj-mix doctor`)"
    if e.filename in ("ffmpeg", "rubberband"):
        return f"{e.filename} is not installed (run `dj-mix doctor`)"
    return f"file not found: {e.filename or e}"


def usage() -> str:
    out = ["usage: dj-mix <command> [options]      (dj-mix <command> --help for details)"]
    for title, group in GROUPS:
        out += ["", f"{title}:"] + [f"  {name:<20} {text}" for name, (_, text) in group.items()]
    return "\n".join(out)


def create_project(name: str) -> None:
    from dj_mix.paths import ROOT
    if not name or name.startswith((".", "-")) or "/" in name or "\\" in name:
        sys.exit("usage: dj-mix new <name>   (a plain folder name)")
    root = ROOT / "projects" / name
    if root.exists():
        sys.exit(f"{root} already exists")
    for d in PROJECT_DIRS:
        (root / d).mkdir(parents=True)
    (root / "project.json").write_text(
        json.dumps({"name": name, "status": "active"}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"✓ {root}\n  1. put your tracks in {root / 'tracks/used'}\n"
          f"  2. dj-mix analyze --project '{name}' --missing")


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help", "help"):
        print(usage())
        return 0
    if argv[0] == "--version":
        from dj_mix import __version__
        print(__version__)
        return 0
    name, rest = argv[0], argv[1:]
    if name not in COMMANDS:
        print(f"dj-mix: no command {name!r}\n\n{usage()}", file=sys.stderr)
        return 2
    if name == "new":
        create_project(" ".join(rest))
        return 0
    try:
        module = importlib.import_module(COMMANDS[name][0])
        if COMMANDS[name][0] == "dj_mix.cli.recipes":
            return module.main([name, *rest]) or 0
        sys.argv = [f"dj-mix {name}", *rest]
        return module.main() or 0
    except Exception as e:
        known = isinstance(e, (FileNotFoundError, ModuleNotFoundError)) or type(e) is ValueError \
            or type(e).__name__ == "LibsndfileError"
        if os.environ.get("DJ_MIX_DEBUG") or not known:
            raise
        print(f"dj-mix {name}: {_explain(e)}\n  (DJ_MIX_DEBUG=1 shows the traceback)", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
