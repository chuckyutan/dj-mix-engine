# Instructions for coding agents

This repository turns audio files into finished DJ mixes. Mixes are JSON specs under
`projects/<name>/`; `dj-mix <command>` does the work. Run `dj-mix --help` for the list.

## Before working on a mix

1. **Find the project.** There is no default. Edits go to the project the user names. A
   new mix gets its own: `dj-mix new <name>`. If it is unclear, ask.
2. **Read** the project's `README.md` if it has one, its specs in `recipes/configs/`, and
   `data/preferences.md` if it exists.
3. **Analyze every track** (`dj-mix analyze --project X --missing`), and run
   `dj-mix grid-refit --project X` before any beatmatched or liveset work. Never estimate
   tempo or key from memory.

Then follow the skill that fits:

- `.claude/skills/build-mix/SKILL.md` for mixes made of joined tracks
- `.claude/skills/build-liveset-mix/SKILL.md` for one continuous piece rebuilt from parts

## Rules

- **Measure, then claim.** Do not say a join works because the spec looks right. Cite what
  `verify`, `ear-check` or a level measurement said. You cannot hear: never write that you
  listened.
- **The listener's word wins** over every metric and every rule in the docs.
- **No compressor or limiter** on tracks or on an assembled mix. If peaks are too high,
  lower the headroom.
- **Say what changed** after every edit: old value, new value, and why.
- **Keep the last approved master** until its replacement is approved.
- **Never touch the user's source files.** Processed copies get a new name.
- Joins locked with `join-bench pick` change only when the user asks.
- Heavy commands queue. `[queued ...]` in the output means waiting, not hung: do not start
  a second copy. Run long jobs in the background.

## Where things go

| Path in a project | Contents |
|---|---|
| `tracks/used/` | tracks in the mix, original filenames |
| `tracks/considering/` | candidates |
| `analysis/` | cached analysis |
| `recipes/configs/` | `_arc_spec.json`, `liveset.json` |
| `renders/candidates/` | work in progress |
| `renders/final/` | approved audio |

## Feedback

Record what the user says about a render, in their own words:

```bash
dj-mix log-response --task-id <mix> --type refine --text '...' --ref-output <file>
```

When a remark is about taste rather than one spot, add a line to `data/preferences.md`.
Use `dj-mix recall --track <file>` before designing a join with a track used before.

## Changing the code

Read `CONTRIBUTING.md`. A change to a renderer has to pass `scripts/render_regression.py`.
