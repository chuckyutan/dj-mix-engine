# Liveset mixes

A liveset mix sounds like one long track. Instead of joining tracks end to end, you place
parts of them on a single timeline: one track owns the bass at a time, and pieces of the
others come and go above it.

It suits repetitive four-to-the-floor music with similar tempos. Each source can be sped
up or slowed down by 4 % at most, because pitch moves with speed. Beatless music, drifting tempos, and tracks
that should be heard whole belong in the other two styles.

## Steps

```bash
S=projects/<name>/recipes/configs/liveset.json

dj-mix analyze    --project <name> --missing
dj-mix grid-refit --project <name>
dj-mix liveset init   --spec $S --tracks a=path/to/a.flac b=path/to/b.flac c=path/to/c.flac
dj-mix liveset survey --spec $S                   # where each track has bass, and has none
dj-mix liveset draft  --spec $S --order a b c     # a safe but plain skeleton
#   ... edit `layers` by hand; `ideas --at BAR` lists material that fits ...
dj-mix liveset check  --spec $S
dj-mix liveset render --spec $S --out preview.flac --bars 120 200
dj-mix liveset render --spec $S --out mix.flac
dj-mix liveset review --spec $S --audio mix.flac
```

`init` also finds each track's real first bar. Detected bar lines are often one to three
beats off, which is hard to hear in a single track and obvious in a layered one. Check the
tracks it asks you to check. `draft` needs tracks with about 100 bars of bass; for shorter
ones pass a smaller `--span`. Run `dj-mix liveset separate` first if you want to use stems. Rendering includes mastering; do not run `dj-mix master` afterwards.

## The spec

All times are bars of the mix. Inside a clip, `env`, `lp` and `hp` count from its start.

| Key | Meaning |
|---|---|
| `tempo` | a number, or `[[bar, bpm], ...]` |
| `tracks.<key>` | `file`, `head_beats` (shift of the bar line), `nudge_ms` (positive = earlier) |
| `low[]` | bass owners in order: `src`, `gain`, `segments` = `[[source bar, mix bar, length], ...]` |
| `swaps[]` | handover from `low[i]` to `low[i+1]`: `at`, `span` (default 40), `each` (default 16) |
| `low_out[]` | take the bass away: `at`, `len`, optional `out` and `in` in bars |
| `layers[]` | `name src part bar at len gain env lp hp pan loop fade echo verb play intent` |
| `fade_out` | `[[bar, dB], ...]` |
| `target_lufs` | loudness of the result |

`part` is `full`, `low` or `high` (split at 150 Hz), or with stems `drums`, `bass`,
`other`, `vocals`, and `nodrums`, `nobass`, `noother`, `novocals`. `play` reverses, chops, gates, freezes or
half-speeds a clip on the grid; see `dj_mix/liveset/play.py`.

## What tends to work

- Change the bass owner at most every few minutes and let it take about 40 bars. A one-bar
  swap sounds like an edit.
- Keep the midrange still while the bass moves. Bring the next track's midrange in quietly
  before its bass, as a bridge.
- For movement, take the bass out for 8 or 16 bars and bring the *same* bass back, rather than
  switching to another.
- Align phrases: `(at - bar) mod 8` should match across clips that sound together.
- Keep highlights away from bass handovers, and let each be heard faintly before it steps forward.
- Bring something from the opening back near the end.

The reasoning behind these is in [listening_principles.md](listening_principles.md).
