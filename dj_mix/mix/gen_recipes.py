#!/usr/bin/env python3
"""Generate curve_transition recipes + a project manifest from an arc-spec JSON.

The arc-spec is the human-designed part of a mix: the ordered tracklist and a
per-transition treatment. This script turns it into the canonical artifacts the
assembler consumes — one curve_transition recipe per join (with fingerprints) and
a manifest.json chaining them.

Run from the repo root with the project venv:

    dj-mix gen-recipes \
        --spec 'projects/<Project>/recipes/configs/_arc_spec.json'

Arc-spec schema (JSON):
{
  "project": "My Mix",                    # project folder under projects/
  "mix_name": "my_mix_v02",               # manifest mix_name
  "version": "v02",                       # recipe metadata.version
  "id_prefix": "my_mix",                  # config-id prefix (default: mix_name)
  "tracks_dir": "tracks/used",            # relative to the project dir
  "tracks": [                             # playback order
    {"file": "01. Foo - Bar.flac", "key": "C", "slug": "bar", "use_dur": 400.0},
    ...                                    # "file": EXACT original filename in tracks/used/
  ],                                       # NEVER rename files to match the slug.
                                           # "slug" is only for recipe/config IDs.
                                           # use_dur (optional): trim a long track
                                           #   to its first N seconds before xfade
                                           # start_s (optional): skip the first N s
                                           #   of the source (a silent/near-silent
                                           #   intro); use_dur then counts from here
  "transitions": [                        # len == len(tracks) - 1
    {"xfade_s": 28, "a_lpf": false, "b_hpf": false, "note": "..."},
    # optional "feather": {"floor_db": -40} -> B rises from floor_db to 0 dB
    #   linearly in dB across the xfade (rise rate = -floor_db / xfade_s dB/s);
    #   A is its power complement, sqrt(1 - B^2), so the sum holds level.
    #   Without it the join is the plain equal-power crossfade.
    ...
  ]
}

Conventions baked in:
- `metadata.template` is "curve_transition"; the template key is NOT written
  inside the `recipe` block, so the assembler uses its built-in crossfade path.
- A plays from source 0; the next track overlaps starting at
  a_transition_start_s = use_dur - xfade_s (use_dur defaults to full duration).
- a_lpf rolls A's highs off to 350 Hz across the fade (A leaving); b_hpf brings
  B in high-passed at 320 Hz opening to full (B entering thin). Use only on
  harmonically distant joins — most ambient joins need neither.
"""
from __future__ import annotations

import argparse
import datetime
import json
import sys
from pathlib import Path

from dj_mix.engine.track_fingerprint import compute_fingerprint
from dj_mix.paths import ROOT

HPF = [[0.0, 320.0], [1.0, 20.0]]
LPF = [[0.0, 20000.0], [1.0, 350.0]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True, help="Arc-spec JSON path")
    args = ap.parse_args()

    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    proj = ROOT / "projects" / spec["project"]
    used = proj / spec.get("tracks_dir", "tracks/used")
    cfg = proj / "recipes" / "configs"
    cfg.mkdir(parents=True, exist_ok=True)
    ts = datetime.datetime.now().astimezone().isoformat()
    version = spec.get("version", "v01")
    id_prefix = spec.get("id_prefix", spec["mix_name"])

    tracks = spec["tracks"]
    trans = spec["transitions"]
    if len(trans) != len(tracks) - 1:
        sys.exit(f"transitions ({len(trans)}) must equal tracks-1 ({len(tracks)-1})")

    fp: dict[str, tuple[float, str]] = {}
    def block(fname: str) -> dict:
        p = used / fname
        if not p.exists():
            sys.exit(f"track not found: {p}")
        if fname not in fp:
            fp[fname] = compute_fingerprint(p)
        dur, sha = fp[fname]
        return {"path": str(p), "duration_s": round(dur, 3), "sha256_prefix": sha}

    manifest_transitions = []
    for i, t in enumerate(trans):
        a, b = tracks[i], tracks[i + 1]
        a_blk, b_blk = block(a["file"]), block(b["file"])
        xfade = float(t["xfade_s"])
        a_start = float(a.get("start_s", 0.0))
        used_dur = float(a.get("use_dur", a_blk["duration_s"] - a_start))
        a_trans = round(max(0.0, used_dur - xfade), 3)

        recipe = {
            "sr": 44100, "output_bits": 24,
            "a_transition_start_s": a_trans, "xfade_s": xfade,
            "a_start_src_s": a_start, "b_start_src_s": float(b.get("start_s", 0.0)),
        }
        if t.get("feather"):
            recipe["b_feather_floor_db"] = float(t["feather"].get("floor_db", -40.0))
        if t.get("a_lpf"):
            recipe["a_lpf_curve_hz"] = LPF
        if t.get("b_hpf"):
            recipe["b_hpf_curve_hz"] = HPF

        config_id = f"{id_prefix}_{i+1:02d}_{a['slug']}_to_{b['slug']}"
        trim = f" (first {used_dur:.0f}s only)" if "use_dur" in a else ""
        if a_start:
            trim += f" (skips the first {a_start:.0f}s)"
        doc = {
            "metadata": {
                "id": config_id, "version": version, "template": "curve_transition",
                "created_ts": ts, "parent_version": None,
                "notes": f"{a.get('key','?')}→{b.get('key','?')}. {t.get('note','')}{trim}.",
            },
            "tracks": {"a": a_blk, "b": b_blk},
            "recipe": recipe,
        }
        (cfg / f"{config_id}.json").write_text(
            json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  {config_id:46s} A_trans={a_trans:7.1f}s xfade={xfade:.0f}s")
        manifest_transitions.append({
            "from_track": Path(a["file"]).stem, "to_track": Path(b["file"]).stem,
            "recipe": f"recipes/configs/{config_id}.json",
        })

    manifest = {
        "schema_version": 1, "project": spec["project"], "mix_name": spec["mix_name"],
        "tracks": [Path(t["file"]).stem for t in tracks],
        "transitions": manifest_transitions,
    }
    (proj / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n✓ {len(manifest_transitions)} recipes + manifest.json written to {proj}")


if __name__ == "__main__":
    main()
