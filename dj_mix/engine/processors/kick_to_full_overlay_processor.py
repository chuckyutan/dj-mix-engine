"""Kick-to-full overlay: Start with B's kick, then switch to B's full frequency."""
from __future__ import annotations

import gc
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


def process_kick_to_full_overlay(config: MixConfig) -> MixResult:
    """Keep A full, overlay B starting with kick only, then fade to full.

    Recipe params:
        b_kick_lpf_hz: Low-pass filter cutoff for B's kick
        b_kick_fade_start_s: When to start fading in B's kick
        b_kick_fade_duration_s: Fade-in duration for kick
        b_full_start_s: When to start adding B's full frequency
        b_full_fade_duration_s: Fade-in duration for full frequency
        b_gain_db: Gain for B overlay
    """
    sr = config.recipe.get('sr', SR_DEFAULT)
    output_bits = config.recipe.get('output_bits', 24)

    # Extract recipe params
    a_groove_end_s = config.recipe.get('a_groove_end_s')
    a_fadeout_start_s = config.recipe.get('a_fadeout_start_s')
    a_fadeout_duration_s = config.recipe.get('a_fadeout_duration_s', 10.0)
    b_kick_lpf_hz = config.recipe.get('b_kick_lpf_hz', 200)
    b_kick_fade_start_s = config.recipe.get('b_kick_fade_start_s', 0.0)
    b_kick_fade_duration_s = config.recipe.get('b_kick_fade_duration_s', 10.0)
    b_full_start_s = config.recipe.get('b_full_start_s', 280.0)
    b_full_fade_duration_s = config.recipe.get('b_full_fade_duration_s', 10.0)
    b_fadein_start_s = config.recipe.get('b_fadein_start_s')
    b_fadein_duration_s = config.recipe.get('b_fadein_duration_s', 10.0)
    b_loop_start_s = config.recipe.get('b_loop_start_s')
    b_loop_end_s = config.recipe.get('b_loop_end_s')
    b_gain_db_override = config.recipe.get('b_gain_db')

    a_path = config.tracks['a'].path
    b_path = config.tracks['b'].path

    print(f"\n🎵 Generating natural crossfade mix: {config.metadata.id} {config.metadata.version}")
    print(f"  A (full→fade): {Path(a_path).name}")
    print(f"  B (kick→full): {Path(b_path).name}")
    if a_groove_end_s:
        print(f"  A groove ends: {a_groove_end_s:.1f}s")
    if a_fadeout_start_s:
        print(f"  A fadeout: {a_fadeout_start_s:.1f}s (duration: {a_fadeout_duration_s:.1f}s)")
    print(f"  B kick LPF: {b_kick_lpf_hz} Hz, fade-in at {b_kick_fade_start_s:.1f}s")
    print(f"  B full freq at {b_full_start_s:.1f}s")
    if b_fadein_start_s:
        print(f"  B main fade-in: {b_fadein_start_s:.1f}s (duration: {b_fadein_duration_s:.1f}s)")
    if b_loop_start_s is not None and b_loop_end_s is not None:
        print(f"  B loop: {b_loop_start_s:.1f}s to {b_loop_end_s:.1f}s")

    check_and_free_memory(threshold_gb=4.0, label="kick_to_full_overlay pre")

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

    # Convert to mono for processing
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

    # Calculate dimensions
    transition_start_n = int(b_kick_fade_start_s * sr)
    a_end_n = a.shape[0]
    loop_end_n = int(b_loop_end_s * sr) if b_loop_end_s is not None else int(30 * sr)

    # Calculate output length: A (full) + (B from loop_end onward)
    # Loop is used in transition (transition_start to A's end), then continue from loop_end
    output_len = a_end_n + (b_mono.shape[0] - loop_end_n)

    # Create version of B with loop for transition period (0 to A_end)
    # [0 to transition_start] = original B (up to where A's groove ends)
    # [transition_start to A_end] = loop section repeated
    b_with_loop = None
    if b_loop_start_s is not None and b_loop_end_s is not None:
        loop_start_n = int(b_loop_start_s * sr)
        loop_end_n = int(b_loop_end_s * sr)
        loop_section = b_mono[loop_start_n:loop_end_n].copy()
        loop_len = loop_end_n - loop_start_n

        # Create version: original B up to transition_start, then loop to fill until A ends
        b_with_loop = b_mono[:transition_start_n].copy()

        # Extend with loop to fill until A ends
        while b_with_loop.shape[0] < a_end_n:
            remaining = a_end_n - b_with_loop.shape[0]
            loop_repeat = min(remaining, loop_len)
            b_with_loop = np.concatenate([b_with_loop, loop_section[:loop_repeat]])
        b_with_loop = b_with_loop[:a_end_n]
    a_padded = np.zeros((output_len, a.shape[1]), dtype=np.float32)
    a_padded[:a.shape[0]] = a

    # Create full B with proper structure:
    # [0 to A_end] = b_with_loop (looped version: 0-transition_start, then filled with the loop)
    # [A_end to output_end] = b_mono from loop_end onwards (everything after the loop)
    b_full_mono_extended = np.zeros(output_len, dtype=np.float32)

    # First part: use b_with_loop (which has loop up to A_end)
    copy_len_early = min(a_end_n, b_with_loop.shape[0])
    b_full_mono_extended[:copy_len_early] = b_with_loop[:copy_len_early]

    # Second part: continue from loop_end in original B (loop's remaining part)
    remaining_len = output_len - a_end_n
    b_remaining = b_mono[loop_end_n:]
    copy_len_late = min(remaining_len, b_remaining.shape[0])
    b_full_mono_extended[a_end_n:a_end_n + copy_len_late] = b_remaining[:copy_len_late]

    b_full_padded = np.stack([b_full_mono_extended, b_full_mono_extended], axis=1)

    # Create b_kick_padded with same structure
    b_kick_mono_extended = np.zeros(output_len, dtype=np.float32)

    # Extract kick from b_with_loop for first part
    sos = signal.butter(4, b_kick_lpf_hz, 'low', fs=sr, output='sos')
    b_kick_from_loop = signal.sosfilt(sos, b_with_loop)

    # First part: kick from loop version
    copy_len_early = min(a_end_n, b_kick_from_loop.shape[0])
    b_kick_mono_extended[:copy_len_early] = b_kick_from_loop[:copy_len_early]

    # Second part: kick from original B starting from loop_end
    b_kick_remaining = signal.sosfilt(sos, b_remaining)
    copy_len_late = min(remaining_len, b_kick_remaining.shape[0])
    b_kick_mono_extended[a_end_n:a_end_n + copy_len_late] = b_kick_remaining[:copy_len_late]

    b_kick_padded = np.stack([b_kick_mono_extended, b_kick_mono_extended], axis=1)

    # Create envelope for kick fade-in
    kick_fade_start_n = int(b_kick_fade_start_s * sr)
    kick_fade_end_n = int((b_kick_fade_start_s + b_kick_fade_duration_s) * sr)

    kick_envelope = np.zeros(output_len, dtype=np.float32)
    if kick_fade_end_n > kick_fade_start_n:
        fade_range = kick_fade_end_n - kick_fade_start_n
        kick_envelope[kick_fade_start_n:kick_fade_end_n] = np.linspace(0, 1, fade_range)
        kick_envelope[kick_fade_end_n:] = 1.0

    # Create envelope for full frequency fade-in
    full_fade_start_n = int(b_full_start_s * sr)
    full_fade_end_n = int((b_full_start_s + b_full_fade_duration_s) * sr)

    full_envelope = np.zeros(output_len, dtype=np.float32)
    if full_fade_end_n > full_fade_start_n:
        fade_range = full_fade_end_n - full_fade_start_n
        full_envelope[full_fade_start_n:full_fade_end_n] = np.linspace(0, 1, fade_range)
        full_envelope[full_fade_end_n:] = 1.0

    # Create envelope for A's fadeout
    a_fadeout_envelope = np.ones(output_len, dtype=np.float32)
    if a_fadeout_start_s is not None:
        a_fadeout_start_n = int(a_fadeout_start_s * sr)
        a_fadeout_end_n = int((a_fadeout_start_s + a_fadeout_duration_s) * sr)
        if a_fadeout_end_n > a_fadeout_start_n:
            fade_range = a_fadeout_end_n - a_fadeout_start_n
            a_fadeout_envelope[a_fadeout_start_n:a_fadeout_end_n] = np.linspace(1, 0, fade_range)
            a_fadeout_envelope[a_fadeout_end_n:] = 0.0

    # Create envelope for B's main fade-in (volume boost as A fades)
    b_main_envelope = np.zeros(output_len, dtype=np.float32)
    if b_fadein_start_s is not None:
        b_fadein_start_n = int(b_fadein_start_s * sr)
        b_fadein_end_n = int((b_fadein_start_s + b_fadein_duration_s) * sr)
        if b_fadein_end_n > b_fadein_start_n:
            fade_range = b_fadein_end_n - b_fadein_start_n
            b_main_envelope[b_fadein_start_n:b_fadein_end_n] = np.linspace(0, 1, fade_range)
            b_main_envelope[b_fadein_end_n:] = 1.0
    else:
        b_main_envelope[:] = 1.0

    # Apply envelopes
    if len(a_padded.shape) > 1:
        a_padded = a_padded * a_fadeout_envelope[:, np.newaxis]
    else:
        a_padded = a_padded * a_fadeout_envelope

    if len(b_kick_padded.shape) > 1:
        b_kick_padded = b_kick_padded * kick_envelope[:, np.newaxis]
        b_full_padded = b_full_padded * (full_envelope[:, np.newaxis] * b_main_envelope[:, np.newaxis])
    else:
        b_kick_padded = b_kick_padded * kick_envelope
        b_full_padded = b_full_padded * (full_envelope * b_main_envelope)

    # Apply gain
    if b_gain_db_override is not None:
        b_gain_lin = db_to_lin(b_gain_db_override)
    else:
        b_gain_lin = 1.0

    b_kick_padded = b_kick_padded * b_gain_lin
    b_full_padded = b_full_padded * b_gain_lin

    # Mix: A + B kick + B full (crossfade between them)
    # Where kick is fading out and full is fading in, both contribute
    mix = a_padded + b_kick_padded + b_full_padded

    # Master limit
    mix = master_limit(mix)

    output_path = str(config.recipe.get(
        'output_path',
        default_candidate(f"{config.metadata.id}_{config.metadata.version}_kicktofull.flac"),
    ))

    save_flac(output_path, mix, sr, output_bits)

    duration_sec = mix.shape[0] / sr

    # release large audio buffers
    del a, b, a_mono, b_mono, b_with_loop, a_padded, b_full_padded, b_kick_padded, mix
    gc.collect()

    check_and_free_memory(threshold_gb=4.0, label="kick_to_full_overlay post")

    print(f"  ✓ Mix generated: {duration_sec:.1f}s")
    print(f"  ✓ Saved: {output_path}")

    return MixResult(
        output_path=output_path,
        duration_sec=duration_sec,
        params={
            'b_kick_lpf_hz': b_kick_lpf_hz,
            'b_kick_fade_start_s': b_kick_fade_start_s,
            'b_kick_fade_duration_s': b_kick_fade_duration_s,
            'b_full_start_s': b_full_start_s,
            'b_full_fade_duration_s': b_full_fade_duration_s,
            'b_gain_db': b_gain_db_override,
        }
    )
