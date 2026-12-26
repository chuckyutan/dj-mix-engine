# Designing a beatmatched mix

The file you write is the **arc-spec**, `recipes/configs/_arc_spec.json`. It lists the
tracks in order and one `transitions` entry per join. The docstring of
`dj_mix/mix/assemble_beatmatch.py` documents every field; this page explains how to choose.

## How tracks stay in time

`tempo_anchors` set the master tempo at given tracks (counted from 1), interpolated in between.
Every track in a run of `"mode": "beatmatch"` joins is stretched onto that one grid, bar
by bar, so two overlapping tracks cannot drift apart. `"mode": "blend"` joins are plain
crossfades in seconds, for intros, breakdowns and beatless tracks.

This depends on each track's own grid being right. Beat detectors get close, but an error
of 0.4 % in tempo is a full beat of drift every couple of minutes. `dj-mix grid-refit`
refits the grid to the kicks and reports how steady the track is. Tracks it marks
`NO GRID` should be blended, not beatmatched.

Keep stretches within about 8 %. If stretching costs a track its low end, set
`"warp": "varispeed"` on it: tempo is matched like on a turntable, and pitch moves with it
(1 % is about 17 cents).

## Designing one join

1. **Look at both sides first.** What does A do in its last minute, and what does B do in
   its first? Two tracks with matching key and tempo still leave a hole when A's own
   fade-out lands on B's quiet intro.
2. **Pick the entry.** `b_entry_bar` skips B's intro; `a_trim_bar` leaves A before its
   recorded fade. Put both on phrase boundaries (multiples of 8 bars, usually).
   `dj-mix entry-energy` flags joins that hand over to a part of B that is still building.
3. **Choose one idea for the pair**, then an overlap to suit. 32 to 56 bars is normal
   for beat-driven music. Avoid giving every join the same shape.
4. **Hand the frequency bands over separately** with `band_swap` whenever both tracks have
   a strong kick:
   - **low** changes hands quickly, within a bar or two, so only one kick sounds at a time.
   - **mid** follows soon after. If it takes the whole overlap, the new kick sounds thin.
   - **high** starts first and takes longest. Hats overlap without fighting.
   - Put `low_hz` above both kicks' fundamentals: about 1.5 to 2 times the higher one.
5. **Let B in gradually.** `"feather": {"floor_db": -40, "exp": 1.0}` raises a band evenly
   in decibels. Below 3 dB per second it rarely draws attention.
6. **Write down why** in `note`. If the number changes, change the note.

### Knobs

| Field | What it does |
|---|---|
| `xfade_bars` / `xfade_s` | overlap length (beatmatch / blend) |
| `b_entry_bar`, `a_trim_bar` | where B starts and A ends, in their own bars |
| `band_swap` | separate handover for low, mid, high |
| `b_hpf_open`, `a_lpf_close` | filter sweeps `[start_hz, end_hz]` |
| `a_echo` | tempo-synced echo on A's way out |
| `b_pretease_bars` | let B's highs in early and quietly |
| `a_loop` | loop the end of A to buy time |
| `a_moves`, `b_moves` | tape stop, backspin, reverb throw, stutter, silence, ducking |
| `tracks[].low_out` | take a track's bass away for 8 or 16 bars and bring it back |

One combination to avoid: `b_hpf_open` with `band_swap`. The filter removes the bass that
the swap is about to bring in, and both tracks are left without low end mid-join. End the
filter above `low_hz`, or use only one of the two.

## Working on a join without rendering the mix

Commands count joins from 0: `--join 0` is the first join, between tracks 1 and 2.

```bash
dj-mix render-join --spec $SPEC --join 2 --set xfade_bars=48 --output join2.flac
dj-mix candidates  --spec $SPEC --join 2      # several versions, with measured defects
dj-mix join-bench make --spec $SPEC --join 2 --candidate 'long={"xfade_bars":48}' --candidate 'short={"xfade_bars":16}'
dj-mix join-bench pick --spec $SPEC --join 2 --name long --why "the swap is inaudible"
```

`candidates` ranks nothing: the metrics measure how far a join departs from the two tracks
playing alone, so the "best" score belongs to the most invisible join, not the best one.
`pick` locks the choice, and later renders refuse to change it by accident.

## Checking a render

| Command | Answers |
|---|---|
| `dj-mix arc-review` | does the whole set go anywhere, or repeat itself? (no render needed) |
| `dj-mix verify` | holes, when each band changed hands, rise rates, kick phase, tempo curve |
| `dj-mix ear-check` | which joins are likely to sound abrupt or cluttered |
| `dj-mix cue-sheet` | what plays when |

A flag is a reason to listen there. A clean report does not mean the mix is good.

## Layers on top

`dj-mix overlays` adds drones, textures and accents to a finished mix from a JSON file.
The docstring of `dj_mix/mix/render_overlays.py` describes the format. Match a drone's key to the track
under it, and high-pass it where the mix's own bass is busy.
