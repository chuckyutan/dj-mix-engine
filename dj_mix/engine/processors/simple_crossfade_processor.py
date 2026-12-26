"""Simple crossfade mix recipe processor."""
from __future__ import annotations

import gc

# Avoid circular import: MixResult is defined in template_registry
# Define locally instead
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from dj_mix.paths import default_candidate

from ..mix_config import MixConfig
from ..mixutil import (
    SR_DEFAULT,
    bar_seconds,
    check_and_free_memory,
    db_to_lin,
    load_audio,
    load_features,
    log_mix_output,
    lufs_match_gain_db,
    master_limit,
    save_flac,
    stretch_to_bpm,
)


@dataclass
class MixResult:
    """Result of executing a mix recipe."""
    output_path: Path | str
    duration_sec: float
    params: dict


def __load_actual_sr(path: str | Path):
    """Load audio without sr validation, return (audio, sr)."""
    import soundfile as sf
    a, sr_in = sf.read(str(path), dtype='float32', always_2d=True)
    if a.shape[1] == 1:
        a = np.repeat(a, 2, axis=1)
    return a, sr_in


def resample_audio(audio: np.ndarray, sr_from: int, sr_to: int) -> np.ndarray:
    """Resample audio from sr_from to sr_to."""
    from scipy import signal
    ratio = sr_to / sr_from
    n_samples = int(audio.shape[0] * ratio)
    resampled = signal.resample(audio, n_samples, axis=0)
    return resampled.astype(np.float32)


def process_simple_crossfade(config: MixConfig) -> MixResult:
    """Execute a simple crossfade mix recipe.

    Simple strategy:
    1. Load both tracks
    2. Identify the crossfade region (A's end to B's start)
    3. Apply linear or equal-power fade between them
    4. Concatenate: [A up to crossfade] + [crossfade region] + [B after entry]
    5. Master limit and save

    Recipe params expected:
        xfade_bars: Duration of crossfade in bars
        xfade_curve: "linear" or "equal_power"
        a_end_src_s: Source time where A ends
        b_start_src_s: Source time where B enters
        (optional) a_gain_db, b_gain_db: Level adjustments
    """
    sr = config.recipe.get('sr', SR_DEFAULT)
    output_bits = config.recipe.get('output_bits', 24)

    # Extract recipe params
    xfade_bars = config.recipe.get(
        'xfade_bars',
        config.recipe.get('OVERLAP_BARS', 16),
    )
    xfade_curve = config.recipe.get('xfade_curve', 'equal_power')
    a_end_src_s = config.recipe.get(
        'a_end_src_s',
        config.recipe.get('A_END_TARGET_S'),
    )
    b_start_src_s = config.recipe.get('b_start_src_s', 0.0)
    a_gain_db_override = config.recipe.get('a_gain_db')
    b_gain_db_override = config.recipe.get('b_gain_db')
    skip_tempo_stretch = config.recipe.get('skip_tempo_stretch', False)

    a_path = config.tracks['a'].path
    b_path = config.tracks['b'].path

    print(f"\n🎵 Generating simple crossfade mix: {config.metadata.id} {config.metadata.version}")
    print(f"  A: {Path(a_path).name}")
    print(f"  B: {Path(b_path).name}")
    print(f"  Crossfade: {xfade_bars} bars ({xfade_curve})")

    check_and_free_memory(threshold_gb=4.0, label="simple_crossfade pre")

    # Load features for tempo/loudness
    fa = load_features(a_path)
    fb = load_features(b_path)

    bpm_a = fa['bpm']
    bpm_b = fb['bpm']
    bar_s_a = bar_seconds(bpm_a)

    # Load audio (auto-resample to target sr)
    try:
        a = load_audio(a_path, sr)
    except AssertionError:
        # Mismatch: load at actual sr, then resample
        a, sr_a = __load_actual_sr(a_path)
        if sr_a != sr:
            a = resample_audio(a, sr_a, sr)

    try:
        b = load_audio(b_path, sr)
    except AssertionError:
        b, sr_b = __load_actual_sr(b_path)
        if sr_b != sr:
            b = resample_audio(b, sr_b, sr)

    print(f"  A: {a.shape[0]/sr:.1f}s @ {bpm_a:.1f} BPM")
    print(f"  B: {b.shape[0]/sr:.1f}s @ {bpm_b:.1f} BPM")

    # Tempo stretch B to match A's BPM (unless skipped)
    if not skip_tempo_stretch and abs(bpm_b - bpm_a) > 1.0:  # Only stretch if difference > 1 BPM
        print(f"  Stretching B from {bpm_b:.1f} → {bpm_a:.1f} BPM...")
        b = stretch_to_bpm(b, sr, bpm_from=bpm_b, bpm_to=bpm_a)
        print(f"  B stretched: {b.shape[0]/sr:.1f}s")
    elif skip_tempo_stretch:
        print(f"  ⊘ Tempo stretch skipped (original: {bpm_b:.1f} BPM)")

    # Crossfade duration and region
    xfade_s = xfade_bars * bar_s_a
    xfade_n = int(xfade_s * sr)

    # A's end point
    a_end_n = int(a_end_src_s * sr) if a_end_src_s else a.shape[0]
    a_xfade_start_n = max(0, a_end_n - xfade_n)

    # B's entry point
    b_start_n = int(b_start_src_s * sr)
    b_xfade_n = min(xfade_n, b.shape[0] - b_start_n)

    # Gain adjustments (LUFS-matched by default)
    if a_gain_db_override is not None:
        a_gain_db = a_gain_db_override
    else:
        a_gain_db = 0  # Keep A as-is for crossfade anchor

    if b_gain_db_override is not None:
        b_gain_db = b_gain_db_override
    else:
        # Match B's loudness to A
        b_gain_db = lufs_match_gain_db(
            fa['integrated_loudness_lufs'],
            fb['integrated_loudness_lufs']
        )

    a_gain = db_to_lin(a_gain_db)
    b_gain = db_to_lin(b_gain_db)

    print(f"  A gain: {a_gain_db:+.1f} dB")
    print(f"  B gain: {b_gain_db:+.1f} dB")

    # Build crossfade curve
    if xfade_curve == 'equal_power':
        # Equal power: sqrt fade
        frac = np.linspace(0, 1, xfade_n, dtype=np.float32)
        a_curve = np.sqrt(1 - frac)  # Start at 1, end at 0
        b_curve = np.sqrt(frac)      # Start at 0, end at 1
    else:  # linear
        frac = np.linspace(0, 1, xfade_n, dtype=np.float32)
        a_curve = 1 - frac
        b_curve = frac

    # Extract crossfade regions
    a_xfade = a[a_xfade_start_n:a_end_n] * a_gain
    b_xfade = b[b_start_n:b_start_n + b_xfade_n] * b_gain

    # Pad if lengths don't match (shouldn't happen, but be safe)
    if a_xfade.shape[0] < xfade_n:
        pad = xfade_n - a_xfade.shape[0]
        a_xfade = np.vstack([np.zeros((pad, 2), dtype=np.float32), a_xfade])
    if b_xfade.shape[0] < xfade_n:
        pad = xfade_n - b_xfade.shape[0]
        b_xfade = np.vstack([b_xfade, np.zeros((pad, 2), dtype=np.float32)])

    # Apply fade curves
    a_xfade = a_xfade[:xfade_n] * a_curve[:, None]
    b_xfade = b_xfade[:xfade_n] * b_curve[:, None]

    # Blend in crossfade region
    xfade_region = a_xfade + b_xfade

    # Assemble final mix
    a_prefix = a[:a_xfade_start_n] * a_gain
    b_suffix = b[b_start_n + b_xfade_n:] * b_gain

    mix = np.vstack([a_prefix, xfade_region, b_suffix])

    # Master headroom
    _headroom = float(config.recipe.get("headroom_db", config.recipe.get("limiter_db", -1.0)))
    mix = master_limit(mix, sr=sr, threshold_db=_headroom)

    # Save output
    output_path = Path(config.recipe.get(
        'output_path',
        default_candidate(f"{config.metadata.id}_{config.metadata.version}_crossfade.flac"),
    ))

    save_flac(output_path, mix, sr=sr, bits=output_bits)

    duration_sec = mix.shape[0] / sr

    # release large audio buffers
    del a, b, a_xfade, b_xfade, xfade_region, a_prefix, b_suffix, mix
    gc.collect()

    check_and_free_memory(threshold_gb=4.0, label="simple_crossfade post")

    print(f"  ✓ Mix generated: {duration_sec:.1f}s")
    print(f"  ✓ Saved: {output_path}")

    # Log to learning history
    log_mix_output(
        task_id=config.metadata.id,
        output_path=output_path,
        params=config.recipe,
        context={
            'sources': [
                {'path': config.tracks['a'].path, 'role': 'a'},
                {'path': config.tracks['b'].path, 'role': 'b'},
            ],
            'template': config.metadata.template,
            'version': config.metadata.version,
        },
    )

    return MixResult(
        output_path=output_path,
        duration_sec=duration_sec,
        params=config.recipe,
    )
