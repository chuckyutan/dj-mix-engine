---
name: build-mix
description: Build a full-length DJ or ambient mix from the user's audio files, or revise an existing one. Use when the user asks to make a mix, join tracks, fix or swap a transition, reorder tracks, or add atmospheric layers. For one seamless piece rebuilt from parts of tracks, use build-liveset-mix instead.
---

# Build a mix

Read `AGENTS.md` first. Join design is explained in `docs/beatmatch.md`.

## New mix

1. **Set up.** `dj-mix new <name>`, then have the user's chosen files in `tracks/used/`
   under their original names. Settle the target length, the mood, and anything to avoid.
2. **Analyze.** `dj-mix analyze --project X --missing`. For beat-driven music also
   `dj-mix grid-refit --project X`, and read its flags: `NO GRID` tracks can only be blended.
3. **Propose the order and the arc, and wait for a yes.** Taste lives here, and a long
   render is expensive to redo. Give tempo, key and energy per track. Key is a weak hint:
   detection is unreliable on drones and techno. For a real conflict check, measure the
   overlap with `dj-mix clash`.
4. **Write the arc-spec** at `recipes/configs/_arc_spec.json`. Look at both sides of every
   join before choosing its shape. Every transition has a `note` with the reason; the spec
   has an `arc_note` for the whole.
5. **Check before rendering.** `dj-mix arc-review`, and `dj-mix entry-energy` for beatmatched joins.
6. **Audition difficult joins with the user** (`dj-mix join-bench make`): two or three
   different ideas, not one idea with three numbers. Lock the choice with `pick`.
7. **Render** to `renders/candidates/active/`:
   - beat-driven: `dj-mix beatmatch --spec S --output raw.flac --dump-offsets renders/offsets_v01.json`
   - beatless: `dj-mix gen-recipes --spec S`, then `dj-mix ambient --project X --output raw.flac`
8. **Master.** `dj-mix master --input raw.flac --output master.flac --target-lufs N`. Ask for
   the loudness, or start near -16 for ambient and -12 for club music, and compare the reported
   result. Delete the raw file afterwards.
9. **Measure.** For beatmatched mixes run `dj-mix verify` and `dj-mix ear-check`. Fix each
   flag or say why it is intended.
10. **Hand over**: the file, a cue sheet (`dj-mix cue-sheet --project X --spec S --offsets O`), what was measured, and two or three
    places worth hearing first.

## Revising

1. Log the user's words with `dj-mix log-response`.
2. Find the join they mean from the cue sheet and offsets, and measure it before changing it.
3. Change the smallest thing that answers the remark. Try it with `dj-mix render-join --set`
   before touching the spec.
4. Bump `version`, render, verify, and list old and new values. Keep the previous master
   until the new one is approved.

If the user is still listening and sending notes, collect them. Render when they say so.

## Habits that prevent rework

- Longer overlaps by default. Shorten only for a reason.
- Vary the joins. Several of the same shape in a row is a defect no single-join check can see.
- A dip in level is not always a fault. In quiet mixes, fix silence and leave gentle dips.
- When a track is dropped, redesign both joins it touched.
