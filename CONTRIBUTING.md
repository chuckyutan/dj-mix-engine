# Contributing

This repository is exported from the author's private working repository, where the
engine is used daily. Issues and pull requests are welcome here. An accepted change is
applied there first and comes back with the next release, so your pull request
may be closed rather than merged; you will be credited in the commit.

## Setup

```bash
pip install -e ".[dev]"
dj-mix doctor
ruff check .
pytest
```

## Changing anything that renders audio

A refactor must not change the sound. The regression suite renders synthetic audio and
compares it bit for bit:

```bash
python scripts/render_regression.py setup            # once
python scripts/render_regression.py capture --twice  # before your change
# ... edit ...
python scripts/render_regression.py check --fast     # after each step
```

Capture right before you start: a baseline holds only for one warp cache, because
rubberband is not deterministic. If the first `capture --twice` reports a failed
self-test on a cold cache, run it again.

The suite protects only what a fixture exercises. When you add a knob, add it to a
fixture, and render without it once to prove the fixture notices.

## Rules the code keeps

- No compressor or limiter on tracks or on an assembled mix. Fixed gain, EQ and fades
  only; true-peak limiting belongs to mastering.
- New spec fields are optional, and leaving one out keeps the old sound, so existing
  mixes do not change.
- Do not change how warp-cache keys are computed. It would silently alter every
  existing mix at its next render.
- Heavy jobs take a seat first: `from dj_mix import gate; gate.enter(heavy=True)`.
- Large arrays are freed as soon as they are used up. A two-hour mix has to fit in memory.

## Layout

```
dj_mix/
  cli/         the dj-mix command
  analysis/    tempo, key, beat grid, sections, phrases
  rendering/   DSP, time-stretching, gain, DJ moves
  mix/         whole-mix tools: assemble, design, verify, audition
  liveset/     mixes rebuilt from parts
  engine/      single transitions: templates and their processors
  runtime/     recipe versions, finalizing, the feedback log
  separation/  stem separation (optional)
  schemas/     JSON Schemas for recipes
```
