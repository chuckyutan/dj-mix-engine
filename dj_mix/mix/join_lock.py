"""Joins the listener picked by ear (projects/<P>/recipes/configs/locked_joins.json).

Keyed by the pair of file names, so a lock survives reordering and a build script regenerating the spec.
assemble_beatmatch.py stops when asked to render a spec that differs from the picked form.
"""
import json
from pathlib import Path

from dj_mix.paths import ROOT

NOT_SOUND = {"note", "ear_ok", "valley"}            # fields that do not affect the sound


def path(spec) -> Path:
    return ROOT / "projects" / spec["project"] / "recipes/configs/locked_joins.json"


def load(spec) -> list:
    p = path(spec)
    return json.loads(p.read_text()) if p.exists() else []


def knobs(t) -> dict:
    return {k: v for k, v in t.items() if k not in NOT_SOUND}


def current(spec, k) -> dict:
    """What decides how join k sounds: its settings, and how both tracks are tempo-matched."""
    return dict(transition=knobs(spec["transitions"][k]),
                warp=[spec["tracks"][i].get("warp", "") for i in (k, k + 1)])


def find(spec, k, locks=None):
    a, b = (spec["tracks"][i]["file"] for i in (k, k + 1))
    return next((x for x in (load(spec) if locks is None else locks) if (x["a"], x["b"]) == (a, b)), None)


def broken(spec) -> list:
    """[(join index, lock, names of the settings that differ)]"""
    locks, out = load(spec), []
    for k in range(len(spec["transitions"])):
        x = find(spec, k, locks)
        if x:
            now = current(spec, k)
            t, u = now["transition"], x["transition"]
            d = sorted(q for q in t.keys() | u.keys() if t.get(q) != u.get(q))
            if now["warp"] != x["warp"]:
                d.append("warp")
            if d:
                out.append((k, x, d))
    return out
