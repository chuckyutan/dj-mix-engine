---
name: build-liveset-mix
description: Rebuild tracks from their parts (bass, upper layers, stems) as one long continuous piece, where the bass changes owner over dozens of bars and nobody can say where one track ends. Use when the user asks for a mix "like a live set", with no audible seams, or made by taking tracks apart. For ordinary joins or beatless music use build-mix.
---

# Build a liveset mix

Read `AGENTS.md` first. The spec format and the commands are in `docs/liveset.md`; the
reasons behind the rules are in `docs/listening_principles.md`.

1. **Analyze and refit.** `dj-mix analyze`, then always `dj-mix grid-refit`. An error here
   shifts everything built on it.
2. **`dj-mix liveset init`** writes a starter spec and finds each track's first bar. Ask the
   user to confirm tracks it is unsure about.
3. **Separate stems only for tracks whose melody you want alone** (`dj-mix liveset separate --only k`).
   About 400 MB per track.
4. **`dj-mix liveset survey`**, then assign roles. Bass owners need long runs of bass; the
   closer two neighbours' sub pitch, the less the handover shows. Stretches without bass are
   the cleanest material, no separation needed. If a stem is reported unusable, use only `low` and `high`.
5. **Propose the order and the flow, and wait for a yes.** One track can own the bass for
   roughly 100 to 150 bars, so two hours need about 30 tracks.
6. **`dj-mix liveset draft`** writes a skeleton that is safe and flat.
7. **Add layers by hand.** This is the real work. `dj-mix liveset ideas --at BAR` lists
   material that fits; `dj-mix liveset clash` warns about harmony.
8. **`check`, render a part with `--bars`, render it all, `review`.** Fix what review finds.
   For long stretches with no noticeable change, add one highlight or decide that flat is right.
9. **Hand over** the file, the table of bass owners, the times of the highlights, and where to
   listen first. `dj-mix liveset handoff` writes the cue sheet.

Do not run `dj-mix master` on the result: rendering already masters it.

After the bars are laid out, do not change `head_beats`: it renumbers the source bars and changes the
music. When revising, keep layers where they were unless the change is about them.
