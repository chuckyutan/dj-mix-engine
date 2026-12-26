"""Full-mix assembler.

Builds a single continuous audio stream from ordered source tracks + recipes,
in three passes:

  Pass 1 — Load tracks at their original levels (no per-track LUFS normalisation).
  Pass 2 — Crossfade mixing: transitions rendered using recipe timing.
  Pass 3 — Energy-arc rider + headroom applied to the full stream.

Recipe requirements (per transition):
  tracks.a.path, tracks.b.path
  recipe.a_transition_start_s  — seconds into A where the transition begins
                                 (source time; see a_start_src_s below)
  recipe.xfade_s               — crossfade duration in seconds
  recipe.b_start_src_s         — seconds into B where playback starts

Optional start of A:
  recipe.a_start_src_s         — seconds into A where A's playback starts. When this
                                 field is present, a_transition_start_s counts from it
                                 (the gen_recipes.py layout), not from the file start.
                                 It must match the previous recipe's b_start_src_s.

Optional per-transition filter + gain curves (if absent, equal-power xfade is used):
  recipe.a_lpf_curve_hz  — [[frac, hz], ...] LPF sweep on A during xfade
  recipe.b_hpf_curve_hz  — [[frac, hz], ...] HPF sweep on B during xfade
  recipe.a_gain_curve    — [[frac, gain], ...] amplitude envelope for A during xfade
  recipe.b_gain_curve    — [[frac, gain], ...] amplitude envelope for B during xfade

Templates that require richer DSP (e.g. vocal_texture_approach) are handled by
engine.transition.TransitionProcessor. The processor is called for the A-side
outgoing segment; the B-side (b_hpf_curve_hz / b_gain_curve) is still handled
by the standard crossfade logic above.

Optional per-track analysis (used for energy arc):
  analysis/<stem>.json  — produced by `dj-mix analyze`
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import soxr

from dj_mix.engine.track_fingerprint import validate_fingerprint
from dj_mix.engine.transition import TransitionProcessor

from .defaults import (
    ARC_MAX_BOOST_DB,
    ARC_MAX_CUT_DB,
    ARC_TARGET_DB,
    HEADROOM_DB,
)
from .dsp import (
    piecewise_cutoff,
    piecewise_gain_curve,
    time_varying_filter,
)
from .gain import (
    apply_headroom,
    energy_arc_curve,
)

_transition_processor = TransitionProcessor()


@dataclass
class TrackSlot:
    """One source track in the assembly timeline."""
    path: Path
    start_src_s: float           # where in the source file playback begins
    transition_start_s: float    # where (in source time) the outgoing xfade begins
    xfade_out_s: float           # duration of the outgoing crossfade (0 for last track)
    xfade_in_s: float            # duration of the incoming crossfade (0 for first track)
    analysis_json: Path | None = None


@dataclass
class AssemblyResult:
    output_path: str
    duration_s: float
    sample_rate: int
    peak_dbfs: float
    lufs_db: float
    tracks_used: list[str] = field(default_factory=list)


def _load_mono_analysis(json_path: Path) -> dict[str, Any] | None:
    if json_path is None or not json_path.exists():
        return None
    return json.loads(json_path.read_text())


def _equal_power_curves(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Equal-power (cos²/sin²) fade-out / fade-in pair."""
    t = np.linspace(0.0, np.pi / 2, n, dtype=np.float32)
    return np.cos(t) ** 2, np.sin(t) ** 2


def _check_fingerprints(recipes: list[dict], *, skip: bool = False) -> None:
    """Validate source track fingerprints for all recipes.

    Prints warnings for tracks with no stored fingerprint.
    Aborts (sys.exit 1) if a stored fingerprint does not match the file on
    disk, because that means timing parameters were computed against a
    different version of the file.

    Pass skip=True to bypass all checks (escape hatch for ad-hoc builds).
    """
    if skip:
        print("  [fingerprint check skipped]")
        return

    seen: set[str] = set()
    errors: list[str] = []

    for rec in recipes:
        for role, track in rec.get("tracks", {}).items():
            path_str = track.get("path", "")
            if path_str in seen:
                continue
            seen.add(path_str)

            ok, msg = validate_fingerprint(
                path=path_str,
                expected_duration_s=track.get("duration_s"),
                expected_sha256_prefix=track.get("sha256_prefix"),
            )
            label = f"  [{role}] {Path(path_str).name}"
            if ok:
                if "no fingerprint" in msg:
                    print(f"  ⚠  {label}: {msg}")
                else:
                    print(f"  ✓  {label}: {msg}")
            else:
                print(f"  ✗  {label}: {msg}", file=sys.stderr)
                errors.append(f"{Path(path_str).name}: {msg}")

    if errors:
        print(
            "\n✗ Fingerprint validation failed — source files have changed since "
            "recipe parameters were computed.\n"
            "  Fix: re-run `dj-mix stamp --recipe <path>` after regenerating "
            "the source files, then verify timing parameters are still correct.\n"
            "  Skip (unsafe): pass --skip-fingerprint-check to assemble.\n",
            file=sys.stderr,
        )
        for e in errors:
            print(f"  • {e}", file=sys.stderr)
        sys.exit(1)


def _build_slots(recipes: list[dict]) -> list[tuple[Path, float, float, float]]:
    """Timeline slots: (track_path, start_src_s, transition_start_s, xfade_s).

    transition_start_s is measured from start_src_s, i.e. on the trimmed audio.
    """
    slots: list[tuple[Path, float, float, float]] = []
    start, prev_b = 0.0, None
    for i, rec in enumerate(recipes):
        r = rec.get("recipe", {})
        path = Path(rec["tracks"]["a"]["path"])
        trans = float(r.get("a_transition_start_s", 0.0))
        if path != prev_b:   # first track, or the one after a skipped transition
            start = float(r.get("a_start_src_s", 0.0))
        if "a_start_src_s" in r:
            # gen_recipes.py layout: trans already counts from the trimmed start.
            if abs(float(r["a_start_src_s"]) - start) > 1e-3:
                raise ValueError(
                    f"Transition {i + 1}: a_start_src_s={r['a_start_src_s']} for {path.name}, but "
                    f"the previous recipe starts that track at b_start_src_s={start}")
        else:
            trans -= start
        if trans < 0:
            raise ValueError(
                f"Transition {i + 1}: {path.name} starts at {start}s, but its transition begins "
                f"before that (a_transition_start_s={r.get('a_transition_start_s', 0.0)})")
        slots.append((path, start, trans, float(r.get("xfade_s", 0.0))))
        start = float(r.get("b_start_src_s", r.get("b_start_s", 0.0)))
        prev_b = Path(rec["tracks"]["b"]["path"])
    # The last recipe's B is the tail of the mix: no outgoing crossfade.
    slots.append((prev_b, start, 1e9, 0.0))
    return slots


def assemble(
    recipes: list[dict],
    output_path: str | Path,
    *,
    sr: int = 44100,
    energy_arc_target_db: float = ARC_TARGET_DB,
    energy_arc_max_boost_db: float = ARC_MAX_BOOST_DB,
    energy_arc_max_cut_db: float = ARC_MAX_CUT_DB,
    headroom_db: float = HEADROOM_DB,
    analysis_dir: Path | None = None,
    skip_fingerprint_check: bool = False,
) -> AssemblyResult:
    """Assemble a full mix from an ordered list of recipe dicts.

    Source tracks are loaded at their original levels — no per-track LUFS
    normalisation is applied. Run `dj-mix master` on the assembled FLAC to
    apply integrated loudness targeting for the final release.

    Args:
        recipes: Ordered list of recipe dicts (loaded from JSON). Each must
            have tracks.a.path, tracks.b.path, and transition timing fields.
            The assembler uses track A from every recipe; track B of the last
            recipe provides the tail of the mix.
        output_path: Where to write the final FLAC.
        sr: Output sample rate.
        energy_arc_target_db: Target bar-level RMS for the arc rider (Pass 3).
        energy_arc_max_boost_db: Maximum boost in the arc rider.
        energy_arc_max_cut_db: Maximum cut in the arc rider.
        headroom_db: Safety headroom applied to the full mix (pure scalar gain).
        analysis_dir: Directory containing <stem>.json analysis files.
    """
    if not recipes:
        raise ValueError("Need at least one recipe")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # --- Pre-flight: validate track fingerprints -----------------------------
    # Each recipe's tracks.a / tracks.b may carry duration_s and sha256_prefix
    # that were stamped when the recipe was written.  If the source file has
    # been regenerated since then, timing parameters computed against the old
    # file are stale and the assembled mix will be discontinuous.
    _check_fingerprints(recipes, skip=skip_fingerprint_check)

    # --- build slot list from recipes ----------------------------------------
    slots = _build_slots(recipes)

    # --- Pass 1: load tracks at original levels --------------------------------
    print("Pass 1 — loading tracks")
    loaded: list[tuple[np.ndarray, int]] = []  # (audio_stereo, src_sr)
    for track_path, start_src_s, _, _ in slots:
        print(f"  {track_path.name}")
        y, file_sr = sf.read(str(track_path), dtype=np.float32, always_2d=True)
        # Trim to start_src_s.
        start_n = int(start_src_s * file_sr)
        y = y[start_n:]
        # Resample to target sr if needed, keeping the channels separate.
        if file_sr != sr:
            y = soxr.resample(y, file_sr, sr, quality="VHQ").astype(np.float32)
        loaded.append(y)

    # --- Pass 2: mix into a single timeline ----------------------------------
    print("Pass 2 — assembling timeline")

    # Compute total output length.
    # Each track plays until its transition_start_s + xfade_s, then the next
    # track starts at offset = current_output_pos (they overlap during xfade).
    cursors: list[int] = []   # output sample where each track starts
    ends: list[int] = []      # output sample where each track finishes playing
    cur = 0
    for i, (track_path, _, trans_start_s, xfade_s) in enumerate(slots):
        cursors.append(cur)
        track_len_n = len(loaded[i])
        ends.append(cur + track_len_n)
        if i < len(slots) - 1:
            # Next track starts at the transition point.
            trans_n = int(trans_start_s * sr)
            # Clamp to actual track length.
            trans_n = min(trans_n, track_len_n)
            cur = cur + trans_n

    total_n = max(ends)
    out = np.zeros((total_n, 2), dtype=np.float32)

    for i, y in enumerate(loaded):
        offset = cursors[i]
        end = min(offset + len(y), total_n)
        n = end - offset

        if n <= 0:
            continue

        # Incoming crossfade — track i is the B side of recipes[i-1].
        if i > 0:
            prev_xfade_s = slots[i - 1][3]
            xfade_in_n = int(prev_xfade_s * sr)
            xfade_in_n = min(xfade_in_n, n)
            if xfade_in_n > 0:
                seg = y[:xfade_in_n].copy()
                prev_r = recipes[i - 1].get("recipe", {})
                b_hpf = prev_r.get("b_hpf_curve_hz")
                b_gain_bp = prev_r.get("b_gain_curve")
                if b_hpf:
                    seg = time_varying_filter(seg, sr, "highpass", piecewise_cutoff(b_hpf))
                if b_gain_bp:
                    seg = (seg * piecewise_gain_curve(xfade_in_n, b_gain_bp)[:, None]).astype(np.float32)
                else:
                    _, fade_in = _equal_power_curves(xfade_in_n)
                    seg = (seg * fade_in[:, None]).astype(np.float32)
                y[:xfade_in_n] = seg

        # Outgoing crossfade — track i is the A side of recipes[i].
        if i < len(loaded) - 1:
            xfade_out_n = int(slots[i][3] * sr)
            xfade_start = int(slots[i][2] * sr)
            xfade_start = min(xfade_start, len(y) - 1)
            xfade_out_n = min(xfade_out_n, len(y) - xfade_start)
            if xfade_out_n > 0:
                seg = y[xfade_start : xfade_start + xfade_out_n].copy()
                cur_r = recipes[i].get("recipe", {})
                if _transition_processor.needs_processor(cur_r):
                    print(f"    [TransitionProcessor] {cur_r.get('template')} on track {i}")
                    seg = _transition_processor.render_a_overlap(seg, cur_r, sr)
                else:
                    a_lpf = cur_r.get("a_lpf_curve_hz")
                    a_gain_bp = cur_r.get("a_gain_curve")
                    if a_lpf:
                        seg = time_varying_filter(seg, sr, "lowpass", piecewise_cutoff(a_lpf))
                    if a_gain_bp:
                        seg = (seg * piecewise_gain_curve(xfade_out_n, a_gain_bp)[:, None]).astype(np.float32)
                    else:
                        fade_out, _ = _equal_power_curves(xfade_out_n)
                        seg = (seg * fade_out[:, None]).astype(np.float32)
                y[xfade_start : xfade_start + xfade_out_n] = seg
                y[xfade_start + xfade_out_n :] = 0.0

        out[offset:end] += y[:n]

    # --- Pass 3: energy arc + headroom (gain multiplication only) ------------
    print("Pass 3 — energy arc and headroom adjustment")

    # Try to load envelope data from analysis.
    bar_rms_db: list[float] = []
    bar_times_s: list[float] = []
    for i, (track_path, start_src_s, trans_start_s, xfade_s) in enumerate(slots):
        if analysis_dir is None:
            cand = track_path.parent.parent / "analysis" / f"{track_path.stem}.json"
        else:
            cand = Path(analysis_dir) / f"{track_path.stem}.json"
        ana = _load_mono_analysis(cand)
        if ana is None:
            continue
        env_bars = ana.get("rms_bar_db") or ana.get("bar_rms_db")
        env_times = ana.get("bar_times_s")
        if env_bars and env_times:
            # Bar times are source times; skip bars in a trimmed-off head.
            offset_s = cursors[i] / sr - start_src_s
            bars = [(float(t) + offset_s, float(v)) for t, v in zip(env_times, env_bars)
                    if float(t) >= start_src_s]
            bar_times_s.extend(t for t, _ in bars)
            bar_rms_db.extend(v for _, v in bars)

    if bar_rms_db:
        arc = energy_arc_curve(
            bar_rms_db=bar_rms_db,
            bar_times_s=bar_times_s,
            total_samples=total_n,
            sr=sr,
            target_rms_db=energy_arc_target_db,
            max_boost_db=energy_arc_max_boost_db,
            max_cut_db=energy_arc_max_cut_db,
        )
        out = (out * arc[:, None]).astype(np.float32)
        print(f"  arc range: {arc.min():.3f}–{arc.max():.3f} linear")
    else:
        print("  no envelope data found — skipping arc rider")

    # Measure LUFS before headroom.
    lufs_pre = -70.0
    try:
        from .gain import measure_integrated_lufs
        lufs_pre = measure_integrated_lufs(out.mean(axis=1), sr)
        print(f"  LUFS: {lufs_pre:.1f}")
    except Exception:
        pass

    # Headroom: scalar gain only — no dynamics, no compression.
    out = apply_headroom(out, headroom_db=headroom_db)
    peak = float(np.abs(out).max())
    peak_dbfs = float(20 * np.log10(max(peak, 1e-9)))
    print(f"  headroom {headroom_db:+.1f} dB → peak {peak_dbfs:.2f} dBFS")

    # --- Write output ---------------------------------------------------------
    sf.write(str(output_path), out, sr, subtype='PCM_24')
    duration_s = total_n / sr
    print(f"✓ Assembly written: {output_path} ({duration_s:.1f}s)")

    return AssemblyResult(
        output_path=str(output_path),
        duration_s=duration_s,
        sample_rate=sr,
        peak_dbfs=peak_dbfs,
        lufs_db=lufs_pre,
        tracks_used=[str(s[0]) for s in slots],
    )


# ---------------------------------------------------------------------------
# Manifest-driven assembly
# ---------------------------------------------------------------------------

def _extract_recipe_segment(recipe: dict, segment: str) -> dict:
    """Extract one half of a 3-track recipe (a_to_b or b_to_c) as a 2-track dict."""
    from dj_mix.runtime.finalizer import _split_3track_recipe  # noqa: PLC0415

    if segment == "a_to_b":
        return _split_3track_recipe(recipe)[0]
    if segment == "b_to_c":
        return _split_3track_recipe(recipe)[1]
    raise ValueError(f"recipe_segment must be 'a_to_b' or 'b_to_c', got {segment!r}")


def assemble_from_manifest(
    manifest_path: str | Path,
    output_path: str | Path,
    project_root: str | Path | None = None,
    *,
    sr: int = 44100,
    energy_arc_target_db: float = ARC_TARGET_DB,
    headroom_db: float = HEADROOM_DB,
    analysis_dir: Path | None = None,
    skip_fingerprint_check: bool = False,
) -> AssemblyResult:
    """Assemble a full mix from a project manifest JSON.

    The manifest lists transitions in playback order. Each transition must have
    a ``recipe`` field (relative to *project_root*) pointing to a finalized
    recipe JSON. Transitions with ``"recipe": null`` are FLAC-only placeholders
    and are skipped with a warning; the mix ends at the last recipe-based
    transition's track B.

    3-track recipes (a_to_b / b_to_c) are supported via the ``recipe_segment``
    field in the manifest transition entry.
    """
    manifest_path = Path(manifest_path).resolve()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    # Project root defaults to the directory containing the manifest.
    root = Path(project_root).resolve() if project_root else manifest_path.parent

    recipes: list[dict] = []
    skipped: list[str] = []

    for t in manifest.get("transitions", []):
        label = f"{t.get('from_track', '?')} → {t.get('to_track', '?')}"
        recipe_rel = t.get("recipe")
        if recipe_rel is None:
            skipped.append(label)
            print(f"  ⚠  skipping FLAC-only transition: {label}")
            continue

        recipe_path = root / recipe_rel
        if not recipe_path.is_file():
            raise FileNotFoundError(f"Recipe not found: {recipe_path}  (transition: {label})")

        recipe = json.loads(recipe_path.read_text(encoding="utf-8"))

        segment = t.get("recipe_segment")
        if segment:
            recipe = _extract_recipe_segment(recipe, segment)

        recipes.append(recipe)

    if not recipes:
        raise ValueError("Manifest contains no recipe-based transitions")

    if skipped:
        print(f"  ⚠  {len(skipped)} FLAC-only transition(s) not included in assembled output.")
        print(f"     Append manually: {', '.join(skipped)}")

    print(f"Assembling {len(recipes)} recipe(s) from manifest: {manifest_path.name}")

    return assemble(
        recipes,
        output_path,
        sr=sr,

        energy_arc_target_db=energy_arc_target_db,
        headroom_db=headroom_db,
        analysis_dir=analysis_dir,
        skip_fingerprint_check=skip_fingerprint_check,
    )
