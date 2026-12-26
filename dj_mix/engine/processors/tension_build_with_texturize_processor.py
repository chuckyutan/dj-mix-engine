"""Tension build with texturize recipe processor.

Pattern: tempo ramp A → texturize → fadeout → silence → B with HPF breakdown
Used for dramatic transitions.
"""
from __future__ import annotations

import gc
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from dj_mix.paths import default_candidate

from ..mix_config import MixConfig
from ..mixutil import (
    SR_DEFAULT,
    b_hpf_breakdown,
    bar_seconds,
    check_and_free_memory,
    db_to_lin,
    equal_power_fade,
    load_audio,
    load_features,
    log_mix_output,
    lufs_match_gain_db,
    master_limit,
    save_flac,
    tempo_ramp_resample,
    texturize,
)


@dataclass
class MixResult:
    """Result of executing a mix recipe."""
    output_path: Path | str
    duration_sec: float
    params: dict


def process_tension_build_with_texturize(config: MixConfig) -> MixResult:
    """Execute tension build with texturize mix recipe.

    Pattern:
    1. Load both tracks
    2. Apply optional tempo ramp to A (BPM matching)
    3. Cut A at tension window end
    4. Apply texturize (LPF + reverb) to tension window
    5. Apply optional fadeout to A
    6. Add silence gap
    7. Load B and apply optional HPF breakdown
    8. Concatenate A + silence + B
    9. Master limit and save

    Recipe params expected:
        sr: sample rate (44100 or 48000)
        a_ramp: tempo ramp settings (enabled, start_src_s, end_src_s, bpm_from, bpm_to)
        a_tension: tension window (bars, cut_src_s, texturize {...})
        a_fadeout: optional fadeout (bars, curve, peak_boost_db)
        silence: gap between A and B (bars)
        b_breakdown: B entry with optional HPF (start_in_src_s, hpf_enabled, hpf_hold_hz, etc.)
        master: mastering (limiter_threshold_db)
    """
    sr = config.recipe.get('sr', SR_DEFAULT)
    output_bits = config.recipe.get('output_bits', 24)

    a_path = config.tracks['a'].path
    b_path = config.tracks['b'].path

    print(f"\n🎵 Generating tension_build_with_texturize mix: {config.metadata.id} {config.metadata.version}")
    print(f"  A: {Path(a_path).name}")
    print(f"  B: {Path(b_path).name}")

    # Load features
    fa = load_features(a_path)
    fb = load_features(b_path)

    bpm_a = fa['bpm']
    bpm_b = fb['bpm']
    lufs_a = fa['integrated_loudness_lufs']
    lufs_b = fb['integrated_loudness_lufs']

    print(f"  A: {bpm_a:.1f} BPM, {lufs_a:.1f} LUFS")
    print(f"  B: {bpm_b:.1f} BPM, {lufs_b:.1f} LUFS")

    # Extract recipe sections
    a_ramp_cfg = config.recipe.get('a_ramp', {})
    a_tension_cfg = config.recipe.get('a_tension', {})
    a_fadeout_cfg = config.recipe.get('a_fadeout', {})
    silence_cfg = config.recipe.get('silence', {})
    b_breakdown_cfg = config.recipe.get('b_breakdown', {})
    master_cfg = config.recipe.get('master', {})

    check_and_free_memory(threshold_gb=4.0, label="tension_build_with_texturize pre")

    # ─── LOAD & PROCESS TRACK A ───────────────────────────────────────────
    print("  Loading track A...")
    a = load_audio(a_path, sr=sr)

    # Apply tempo ramp if enabled
    ramp_enabled = a_ramp_cfg.get('enabled', False)
    if ramp_enabled:
        ramp_start_s = a_ramp_cfg['start_src_s']
        ramp_end_s = a_ramp_cfg['end_src_s']
        bpm_from = a_ramp_cfg.get('bpm_from_override') or bpm_a
        bpm_to = a_ramp_cfg.get('bpm_to_override') or bpm_b

        print(f"  Applying tempo ramp: {bpm_from:.1f} → {bpm_to:.1f} BPM ({ramp_start_s:.2f}s → {ramp_end_s:.2f}s)")

        # Ramp the region
        a_pre = a[:int(ramp_start_s * sr)]
        a_ramp_region = a[int(ramp_start_s * sr):int(ramp_end_s * sr)]
        a_post = a[int(ramp_end_s * sr):]

        # Apply tempo_ramp_resample (linear BPM change, pitch follows)
        # Returns (audio_out, src_to_mix_fn)
        a_ramp_region_stretched, _ = tempo_ramp_resample(
            a_ramp_region, sr,
            ramp_start_src_s=0.0,
            ramp_end_src_s=a_ramp_region.shape[0] / sr,
            bpm_from=bpm_from,
            bpm_to=bpm_to,
        )
        a = np.vstack([a_pre, a_ramp_region_stretched, a_post])

    # Cut A at tension end
    tension_cut_s = a_tension_cfg.get('cut_src_s')
    if tension_cut_s is None:
        tension_cut_s = a.shape[0] / sr
    a_tension_n = int(tension_cut_s * sr)
    a_pre_cut = a[:a_tension_n]

    # Extract tension window
    tension_bars = a_tension_cfg['bars']
    tension_dur_s = bar_seconds(bpm_a) * tension_bars  # Use original BPM
    tension_start_n = max(0, a_tension_n - int(tension_dur_s * sr))
    tension_window = a_pre_cut[tension_start_n:a_tension_n]

    # Apply texturize to tension window
    texturize_cfg = a_tension_cfg.get('texturize', {})
    lpf_start = texturize_cfg.get('lpf_start_hz', 22000.0)
    lpf_end = texturize_cfg.get('lpf_end_hz', 2000.0)
    reverb_wet = tuple(texturize_cfg.get('reverb_wet_curve', [0.0, 0.6]))
    reverb_room = texturize_cfg.get('reverb_room_size', 0.85)
    reverb_damp = texturize_cfg.get('reverb_damping', 0.4)

    print(f"  Applying texturize: LPF {lpf_start:.0f} → {lpf_end:.0f} Hz, reverb wet {reverb_wet}")

    tension_textured = texturize(
        tension_window, sr,
        lpf_start_hz=lpf_start,
        lpf_end_hz=lpf_end,
        reverb_wet_curve=reverb_wet,
        room_size=reverb_room,
        damping=reverb_damp,
    )

    # Rebuild A with texturized tension window
    a_pre_tension = a_pre_cut[:tension_start_n]
    a_processed = np.vstack([a_pre_tension, tension_textured])

    # Apply fadeout if enabled
    fadeout_bars = a_fadeout_cfg.get('bars', 0)
    if fadeout_bars > 0:
        fadeout_dur_s = bar_seconds(bpm_a) * fadeout_bars
        fadeout_n = int(fadeout_dur_s * sr)

        if fadeout_n <= a_processed.shape[0]:
            fadeout_region = a_processed[-fadeout_n:]
            curve = a_fadeout_cfg.get('curve', 'equal_power')
            print(f"  Applying {fadeout_bars}-bar fadeout ({curve})")

            # Get fade curve and apply to both channels
            fade_curve = equal_power_fade(fadeout_n, mode='out')
            faded = fadeout_region * fade_curve[:, None]
            a_final = np.vstack([a_processed[:-fadeout_n], faded])
        else:
            print("  Warning: fadeout duration exceeds remaining audio, skipping fadeout")
            a_final = a_processed
    else:
        a_final = a_processed

    # ─── LOAD & PROCESS TRACK B ───────────────────────────────────────────
    print("  Loading track B...")
    b = load_audio(b_path, sr=sr)

    b_start_s = b_breakdown_cfg.get('start_in_src_s', 0.0)
    b = b[int(b_start_s * sr):]

    # Apply HPF breakdown if enabled
    hpf_enabled = b_breakdown_cfg.get('hpf_enabled', False)
    if hpf_enabled:
        hpf_hold = b_breakdown_cfg.get('hpf_hold_hz', 700.0)
        hpf_drop = b_breakdown_cfg.get('hpf_drop_hz', 30.0)
        hpf_drop_s = b_breakdown_cfg.get('hpf_drop_s', 0.5)
        hpf_buffer_s = b_breakdown_cfg.get('hpf_buffer_s', 0.5)

        print(f"  Applying B HPF breakdown: {hpf_hold:.0f} Hz → {hpf_drop:.0f} Hz ({hpf_drop_s:.1f}s)")

        b = b_hpf_breakdown(
            b, sr,
            highs_only_dur_s=b_breakdown_cfg.get('highs_only_dur_s', 1.0),
            drop_open_s=hpf_drop_s,
            hpf_high_hz=hpf_hold,
            hpf_low_hz=hpf_drop,
            buffer_s=hpf_buffer_s,
        )

    # ─── BUILD MIX ─────────────────────────────────────────────────────────
    silence_bars = silence_cfg.get('bars', 0.5)
    silence_dur_s = bar_seconds(bpm_a) * silence_bars
    silence_n = int(silence_dur_s * sr)
    silence_audio = np.zeros((silence_n, 2), dtype=np.float32)

    print(f"  Adding {silence_bars}-bar silence ({silence_dur_s:.3f}s)")

    # Gain matching
    gain_a_db = lufs_match_gain_db(lufs_a, lufs_a)  # A is reference
    gain_b_db = lufs_match_gain_db(lufs_a, lufs_b)  # Match B to A
    a_final = a_final * db_to_lin(gain_a_db)
    b = b * db_to_lin(gain_b_db)

    print(f"  Gain: A {gain_a_db:+.1f} dB, B {gain_b_db:+.1f} dB")

    # Concatenate
    mix = np.vstack([a_final, silence_audio, b])

    # Master headroom / limit (headroom_db preferred; limiter_threshold_db legacy alias)
    limiter_thresh = master_cfg.get(
        'headroom_db',
        master_cfg.get('limiter_threshold_db', -1.0),
    )
    mix = master_limit(mix, sr=sr, threshold_db=limiter_thresh)

    # Save
    out_path = Path(config.recipe.get(
        'output_path',
        default_candidate(f"{config.metadata.id}_{config.metadata.version}_texturize.flac"),
    ))
    save_flac(out_path, mix, sr=sr, bits=output_bits)

    duration_sec = mix.shape[0] / sr

    # release large audio buffers
    del a, b, a_final, a_processed, tension_window, tension_textured, silence_audio, mix
    gc.collect()

    check_and_free_memory(threshold_gb=4.0, label="tension_build_with_texturize post")

    # Log
    log_mix_output(
        task_id=config.metadata.id,
        output_path=out_path,
        params={
            'version': config.metadata.version,
            'template': 'tension_build_with_texturize',
            'duration_sec': duration_sec,
            'bpm_a': bpm_a,
            'bpm_b': bpm_b,
            'gain_a_db': gain_a_db,
            'gain_b_db': gain_b_db,
            'silence_dur_s': silence_dur_s,
        },
        context={
            'sources': [
                {'path': str(a_path), 'role': 'a', 'bpm': bpm_a, 'lufs': lufs_a},
                {'path': str(b_path), 'role': 'b', 'bpm': bpm_b, 'lufs': lufs_b},
            ],
            'template': 'tension_build_with_texturize',
            'notes': config.metadata.notes or "",
        }
    )

    return MixResult(out_path, duration_sec, {
        'bpm_a': bpm_a,
        'bpm_b': bpm_b,
        'gain_a_db': gain_a_db,
        'gain_b_db': gain_b_db,
        'silence_dur_s': silence_dur_s,
        'total_duration_sec': duration_sec,
    })
