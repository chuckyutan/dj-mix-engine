# dj-mix-engine

Build full-length DJ mixes from your own audio files, described in JSON and rendered in one pass.

[日本語](README.ja.md)

You write down which tracks play in what order and how each one hands over to the
next. The engine analyzes the tracks, locks them to a shared beat grid, renders
the whole mix to one FLAC, and then measures the result: holes, doubled kicks,
drifting tempo, bass that arrives too fast. Change a number, render again.

It works from the command line, and it is also set up to be driven by a coding
agent such as Claude Code or Codex: you say what you hear, the agent edits the spec.

- **Real audio only.** It cuts, filters, stretches and layers recordings. It generates nothing.
- **Repeatable.** A mix is source tracks + JSON. No session file, no hidden state.
- **It reports, you decide.** The checks measure defects. None of them claims to know what sounds good.

## Try it

Requirements: Python 3.10+, [ffmpeg](https://ffmpeg.org) and [rubberband](https://breakfastquay.com/rubberband/).

```bash
# macOS (Apple Silicon, macOS 15+)
brew install ffmpeg rubberband

# Debian / Ubuntu (x86-64)
sudo apt install ffmpeg rubberband-cli
```

```bash
git clone https://github.com/chuckyutan/dj-mix-engine.git
cd dj-mix-engine
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
dj-mix doctor
dj-mix demo
```

`dj-mix demo` takes about a minute. It synthesises three short techno tracks, so no
music is needed, and mixes them in both of the styles below. Listen to the two files
in `projects/demo/renders/final/`, then edit the specs in
`projects/demo/recipes/configs/` and run `dj-mix demo` again.

Windows is not supported. WSL may work but is untested.

## Mix your own tracks

```bash
dj-mix new night-drive                          # creates projects/night-drive/
cp ~/Music/*.flac projects/night-drive/tracks/used/
dj-mix analyze    --project night-drive --missing
dj-mix grid-refit --project night-drive         # needed before beatmatching
```

Then describe the mix in `projects/night-drive/recipes/configs/_arc_spec.json`:

```json
{
  "project": "night-drive",
  "mix_name": "night_drive",
  "version": "v01",
  "arc_note": "Slow climb from 122 to 126 BPM.",
  "tracks": [
    {"file": "first.flac", "slug": "first"},
    {"file": "second.flac", "slug": "second"}
  ],
  "transitions": [
    {
      "mode": "beatmatch",
      "xfade_bars": 32,
      "band_swap": {
        "low_hz": 120, "high_hz": 2500,
        "low":  {"at_frac": 0.5,  "span_bars": 1},
        "mid":  {"at_frac": 0.55, "span_bars": 16},
        "high": {"at_frac": 0.35, "span_bars": 24}
      },
      "note": "Hats first, bass at the halfway phrase, chords last."
    }
  ],
  "beatmatch": {"tempo_anchors": [{"track": 1, "bpm": 122}, {"track": 2, "bpm": 126}]}
}
```

```bash
SPEC=projects/night-drive/recipes/configs/_arc_spec.json
OUT=projects/night-drive/renders

dj-mix entry-energy --spec $SPEC                 # does B have energy where the join lands?
dj-mix beatmatch    --spec $SPEC --output $OUT/raw.flac --dump-offsets $OUT/offsets_v01.json
dj-mix master       --input $OUT/raw.flac --output $OUT/final/night-drive.flac --target-lufs -14
dj-mix verify       --spec $SPEC --mix $OUT/final/night-drive.flac --offsets $OUT/offsets_v01.json
```

If `entry-energy` flags a join, skip the quiet intro by adding `"b_entry_bar": 16` (or
wherever that track picks up) to the transition. `arc-review`, `cue-sheet`, `ear-check` and the rest
are listed by `dj-mix --help`.

[docs/beatmatch.md](docs/beatmatch.md) explains how to design joins and lists every knob worth knowing.

## Three ways to put a mix together

| | For | Tempo | Command |
|---|---|---|---|
| **Beatmatch** | techno, house, anything on a steady kick | every track follows one master grid | `dj-mix beatmatch` |
| **Ambient** | beatless or loosely timed music | each track keeps its own | `dj-mix gen-recipes`, then `dj-mix ambient` |
| **Liveset** | one long piece with no audible seams | varispeed, like a turntable | `dj-mix liveset` |

A liveset mix does not join whole tracks. It takes them apart into bass, upper layers
and optional stems, then arranges the parts on one timeline, so the bass can belong to
one track while the melody belongs to another. See [docs/liveset.md](docs/liveset.md).

Separating stems needs a larger install: `pip install -e ".[stems]"` (PyTorch and Demucs;
model weights are downloaded on first use).

For a single transition between two tracks there are also ready-made templates:
`dj-mix list-templates`.

## Using it with a coding agent

Open the repository in Claude Code and ask for a mix. `AGENTS.md` holds the working
rules, and two skills under `.claude/skills/` hold the workflows. The agent
handles analysis, specs, rendering and measurement. Choosing the tracks and judging
the result by ear stay with you.

`dj-mix log-response` records what you said about a render, and `dj-mix recall` brings
it back the next time those tracks or that kind of transition come up.

## Loudness and dynamics

Tracks and mixes are only ever multiplied by a fixed gain, never compressed. The final
mastering step does limit true peaks. If you ask for a louder target than the peaks
allow, ffmpeg's `loudnorm` may also switch to dynamic gain, so check the reported
loudness and prefer a lower target.

## Good to know

- Input: FLAC, WAV or AIFF. Output is 44.1 kHz, 24-bit FLAC.
- Rubberband is not deterministic. A stretched track is cached, so re-rendering with the
  cache is bit-exact and re-rendering without it is not. The cache key includes the
  absolute path of the source, so moving a project folder invalidates it.
- Heavy commands queue instead of running at the same time. `dj-mix queue` shows who is waiting.
- Your projects and `data/` are git-ignored. Set `DJ_MIX_HOME` to keep them outside the checkout.
- Only mix and share music you have the rights to use.

## Development

```bash
pip install -e ".[dev]"
ruff check .
pytest
```

Before changing a renderer, read [CONTRIBUTING.md](CONTRIBUTING.md): there is a check
that proves the audio did not change.

## License

[AGPL-3.0](LICENSE). The engine depends on [Essentia](https://essentia.upf.edu)
(AGPL-3.0) and [Pedalboard](https://github.com/spotify/pedalboard) (GPL-3.0).
