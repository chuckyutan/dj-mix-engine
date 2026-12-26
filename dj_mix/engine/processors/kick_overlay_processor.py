"""Kick overlay processor: Keep track A full, overlay B's kick (low freq) on top."""
from __future__ import annotations

import gc

# Local MixResult
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import signal

from dj_mix.paths import default_candidate

from ..mix_config import MixConfig
from ..mixutil import (
    SR_DEFAULT,
    check_and_free_memory,
    db_to_lin,
    load_audio,
    master_limit,
    save_flac,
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


def process_kick_overlay(config: MixConfig) -> MixResult:
    """Keep track A full, overlay B's kick (low freq) on top.

    Recipe params:
        a_full_duration: bool, keep A playing entire duration
        b_kick_lpf_hz: Low-pass filter cutoff for B's kick
        b_kick_fade_start_s: When to start fading in B's kick
        b_kick_fade_duration_s: Fade-in duration
        b_gain_db: Gain for B's kick overlay
    """
    sr = config.recipe.get('sr', SR_DEFAULT)
    output_bits = config.recipe.get('output_bits', 24)

    # Extract recipe params
    b_kick_lpf_hz = config.recipe.get('b_kick_lpf_hz', 200)
    b_kick_fade_start_s = config.recipe.get('b_kick_fade_start_s', 0.0)
    b_kick_fade_duration_s = config.recipe.get('b_kick_fade_duration_s', 10.0)
    b_gain_db_override = config.recipe.get('b_gain_db')

    a_path = config.tracks['a'].path
    b_path = config.tracks['b'].path

    print(f"\n🎵 Generating kick overlay mix: {config.metadata.id} {config.metadata.version}")
    print(f"  A (full): {Path(a_path).name}")
    print(f"  B (kick overlay): {Path(b_path).name}")
    print(f"  Kick LPF: {b_kick_lpf_hz} Hz")
    print(f"  Fade-in at: {b_kick_fade_start_s:.1f}s (duration: {b_kick_fade_duration_s:.1f}s)")

    check_and_free_memory(threshold_gb=4.0, label="kick_overlay pre")

    # Load audio
    try:
        a = load_audio(a_path, sr)
    except AssertionError:
        a, sr_a = __load_actual_sr(a_path)
        if sr_a != sr:
            a = resample_audio(a, sr_a, sr)

    try:
        b = load_audio(b_path, sr)
    except AssertionError:
        b, sr_b = __load_actual_sr(b_path)
        if sr_b != sr:
            b = resample_audio(b, sr_b, sr)

    # Convert to mono if needed for processing
    if len(a.shape) > 1:
        a_mono = a.mean(axis=1)
    else:
        a_mono = a

    if len(b.shape) > 1:
        b_mono = b.mean(axis=1)
    else:
        b_mono = b

    print(f"  A: {a.shape[0]/sr:.1f}s")
    print(f"  B: {b.shape[0]/sr:.1f}s")

    # Extract B's kick (low freq only) via LPF
    sos = signal.butter(4, b_kick_lpf_hz, 'low', fs=sr, output='sos')
    b_kick_mono = signal.sosfilt(sos, b_mono)

    # Convert back to stereo if needed
    if len(b.shape) > 1:
        b_kick = np.stack([b_kick_mono, b_kick_mono], axis=1)
    else:
        b_kick = b_kick_mono

    print(f"  ✓ Extracted B's kick (< {b_kick_lpf_hz} Hz)")

    # Pad A to match longer duration
    output_len = max(a.shape[0], b_kick.shape[0])
    a_padded = np.zeros((output_len, a.shape[1]), dtype=np.float32)
    a_padded[:a.shape[0]] = a

    b_kick_padded = np.zeros((output_len, b_kick.shape[1]), dtype=np.float32)
    b_kick_padded[:b_kick.shape[0]] = b_kick

    # Create fade-in envelope for B's kick
    fade_start_n = int(b_kick_fade_start_s * sr)
    fade_end_n = int((b_kick_fade_start_s + b_kick_fade_duration_s) * sr)

    envelope = np.zeros(output_len, dtype=np.float32)
    # Linear fade from 0 to 1
    if fade_end_n > fade_start_n:
        fade_range = fade_end_n - fade_start_n
        envelope[fade_start_n:fade_end_n] = np.linspace(0, 1, fade_range)
        # Stay at 1 after fade
        envelope[fade_end_n:] = 1.0

    # Apply envelope to B's kick
    if len(b_kick_padded.shape) > 1:
        b_kick_padded = b_kick_padded * envelope[:, np.newaxis]
    else:
        b_kick_padded = b_kick_padded * envelope

    # Apply gain
    if b_gain_db_override is not None:
        b_gain_lin = db_to_lin(b_gain_db_override)
    else:
        b_gain_lin = 1.0

    b_kick_padded = b_kick_padded * b_gain_lin

    # Mix: A + B kick
    mix = a_padded + b_kick_padded

    # Master limit
    mix = master_limit(mix)

    output_path = str(config.recipe.get(
        'output_path',
        default_candidate(f"{config.metadata.id}_{config.metadata.version}_kickoverlay.flac"),
    ))

    save_flac(output_path, mix, sr, output_bits)

    duration_sec = mix.shape[0] / sr

    # release large audio buffers
    del a, b, a_mono, b_mono, b_kick_mono, b_kick, a_padded, b_kick_padded, mix
    gc.collect()

    check_and_free_memory(threshold_gb=4.0, label="kick_overlay post")

    print(f"  ✓ Mix generated: {duration_sec:.1f}s")
    print(f"  ✓ Saved: {output_path}")

    return MixResult(
        output_path=output_path,
        duration_sec=duration_sec,
        params={
            'b_kick_lpf_hz': b_kick_lpf_hz,
            'b_kick_fade_start_s': b_kick_fade_start_s,
            'b_kick_fade_duration_s': b_kick_fade_duration_s,
            'b_gain_db': b_gain_db_override,
        }
    )
