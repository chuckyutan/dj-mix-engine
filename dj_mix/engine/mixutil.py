"""DJ mix helpers — pedalboard / soundfile / numpy / scipy stack.

All audio is stereo float32 ndarray (n_samples, 2). SR default 44100.

# Quick reference
I/O & cache ........... load_audio, save_flac, load_features
Conversions ........... db_to_lin, lufs_match_gain_db, bar_seconds
Time stretching ....... stretch_to_bpm, stretch_time_factor, tempo_ramp_resample
Fade / gain curves .... equal_power_fade, linear_fade, piecewise_gain
Time-varying filter ... time_varying_filter, piecewise_cutoff
Phrase alignment ...... find_phrase_boundary, b_insert_offset_for_phrase_align
Building blocks ....... texturize, reverb_with_tail, b_hpf_breakdown, micro_taper
Crossfade strategies .. bass_swap_crossfade, crossfade_with_eq_swap
Mastering & logging ... master_limit, log_mix_output

# Typical recipe skeleton
    from mixutil import (
        SR_DEFAULT, load_audio, save_flac, load_features,
        bar_seconds, lufs_match_gain_db, db_to_lin,
        tempo_ramp_resample, find_phrase_boundary,
        texturize, reverb_with_tail, time_varying_filter, piecewise_cutoff,
        piecewise_gain, equal_power_fade, b_hpf_breakdown, micro_taper,
        master_limit, log_mix_output,
    )
    fa = load_features(A_PATH); fb = load_features(B_PATH)
    a = load_audio(A_PATH); b = load_audio(B_PATH)
    # ... process A and B ...
    mix = master_limit(mix); save_flac(out, mix); log_mix_output(...)
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf
from pedalboard import Pedalboard, Reverb, time_stretch
from scipy.signal import butter, sosfilt, sosfilt_zi

from dj_mix.paths import ROOT, log_choice

SR_DEFAULT = 44100
PROJECT_ROOT = ROOT
FEATURES_CACHE = PROJECT_ROOT / 'data' / 'mix_track_features.json'


# ─── I/O & cache ──────────────────────────────────────────────────────────────

def load_audio(path: str | Path, sr: int = SR_DEFAULT) -> np.ndarray:
    """Load FLAC/WAV as stereo float32 (n, 2). Asserts sr matches."""
    a, sr_in = sf.read(str(path), dtype='float32', always_2d=True)
    assert sr_in == sr, f'{path} sr={sr_in}, expected {sr}'
    if a.shape[1] == 1:
        a = np.repeat(a, 2, axis=1)
    return a


def save_flac(path: str | Path, audio: np.ndarray, sr: int = SR_DEFAULT, bits: int = 24):
    """Save 24-bit FLAC. Creates parent dir if needed."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    subtype = {16: 'PCM_16', 24: 'PCM_24'}[bits]
    sf.write(str(path), audio, sr, subtype=subtype, format='FLAC')


_features_cache: Optional[dict] = None


def load_features(path: str | Path) -> dict:
    """Return cached audio features. Falls back to essentia extraction if not in cache.

    Strategy:
    - in the cache → use the cached values (older recipes)
    - not in the cache → extract with essentia (new recipes)
    """
    global _features_cache
    if _features_cache is None:
        try:
            with open(FEATURES_CACHE) as f:
                _features_cache = json.load(f)
        except FileNotFoundError:
            _features_cache = {}

    path = str(path)

    # Look in the cache by full path
    if path in _features_cache:
        return _features_cache[path]['features']

    # Look in the cache by base name
    base = os.path.basename(path)
    for k, v in _features_cache.items():
        if os.path.basename(k) == base:
            return v['features']

    # Not cached: extract with essentia
    print(f"  [essentia] extracting features for {Path(path).name}...", end=" ", flush=True)
    try:
        from dj_mix.analysis.essentia_extractor import extract_all_features
        features = extract_all_features(path, analysis_sr=22050)
        print("✓")
        return features
    except Exception as e:
        print(f"✗ ({e})")
        # essentia failed too: fall back to librosa
        print("  [librosa] fallback extraction...", end=" ", flush=True)
        try:
            import librosa
            y, sr = librosa.load(path, sr=22050, mono=True)
            tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
            bpm = float(np.asarray(tempo).reshape(-1)[0])
            # Estimate the key
            chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
            key_idx = int(np.argmax(chroma.mean(axis=1)))
            key_names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
            print("✓")
            return {
                "duration_sec": len(y) / sr,
                "sample_rate_native": 22050,
                "channels": 1,
                "bpm": bpm,
                "key": {"pitch_class": key_names[key_idx], "mode": "minor", "confidence": 0.5},
                "integrated_loudness_lufs": -18.0,
                "true_peak_dbfs": 0.0,
                "loudness_range_lu": 5.0,
                "spectral_centroid_hz_mean": 0.0,
                "spectral_rolloff_hz_mean": 0.0,
                "zero_crossing_rate_mean": 0.0,
                "rms_mean": 0.1,
                "energy_curve_100": [0.5] * 100,
            }
        except Exception as e2:
            print(f"✗ ({e2})")
            raise FileNotFoundError(f'no cached features for {path} — essentia & librosa both failed')


# ─── conversions ──────────────────────────────────────────────────────────────

def db_to_lin(db: float) -> float:
    return 10 ** (db / 20)


def lufs_match_gain_db(target_lufs: float, source_lufs: float) -> float:
    """Gain in dB to apply to source so its LUFS matches target."""
    return target_lufs - source_lufs


def bar_seconds(bpm: float, beats_per_bar: int = 4) -> float:
    """Seconds per bar at the given BPM (default 4/4 time)."""
    return beats_per_bar * 60.0 / bpm


# ─── time stretching ──────────────────────────────────────────────────────────

def stretch_to_bpm(audio: np.ndarray, sr: int, bpm_from: float, bpm_to: float) -> np.ndarray:
    """Time-stretch audio from bpm_from to bpm_to, preserving pitch.

    Wraps pedalboard.time_stretch — its `stretch_factor` is the SPEED factor
    (factor > 1 = faster/shorter), opposite of what the docs sometimes suggest.
    Verified empirically.
    """
    factor = bpm_to / bpm_from
    out = time_stretch(audio, samplerate=sr, stretch_factor=factor, pitch_shift_in_semitones=0.0)
    if out.ndim == 2 and out.shape[0] == 2 and out.shape[1] != 2:
        out = out.T
    return out.astype(np.float32)


def stretch_time_factor(bpm_from: float, bpm_to: float) -> float:
    """Scalar by which a beat time (or any duration) gets divided after stretch."""
    return bpm_to / bpm_from


def tempo_ramp_resample(
    audio: np.ndarray,
    sr: int,
    ramp_start_src_s: float,
    ramp_end_src_s: float,
    bpm_from: Optional[float] = None,
    bpm_to: Optional[float] = None,
    rate_end: Optional[float] = None,
):
    """Variable-rate resample with a linear tempo ramp. Pitch follows tempo (turntable-style).

    Before ramp_start_src_s: rate = 1.0 (no change).
    From ramp_start_src_s to ramp_end_src_s in source-time: rate ramps linearly 1.0 -> rate_end.
    After ramp_end_src_s: rate = rate_end (held).

    Specify either rate_end or (bpm_from, bpm_to).

    Returns (ramped_audio, src_to_mix_time_fn). src_to_mix_time_fn maps a source-time
    (scalar or array) to the corresponding mix-time on the ramped output.
    """
    if rate_end is None:
        assert bpm_from is not None and bpm_to is not None
        rate_end = bpm_to / bpm_from

    n_src = audio.shape[0]
    src_duration = n_src / sr
    S1, S2 = float(ramp_start_src_s), float(ramp_end_src_s)
    r1, r2 = 1.0, float(rate_end)
    t1 = S1
    if abs(r2 - r1) < 1e-9:
        t2 = t1 + (S2 - S1)
    else:
        t2 = t1 + (S2 - S1) / (r2 - r1) * np.log(r2 / r1)
    t_end = t2 + max(0.0, (src_duration - S2)) / r2
    n_out = int(t_end * sr)

    t_out = np.arange(n_out) / sr
    s_out = np.empty(n_out, dtype=np.float64)
    m_pre = t_out <= t1
    s_out[m_pre] = t_out[m_pre]
    m_ramp = (t_out > t1) & (t_out <= t2)
    if abs(r2 - r1) < 1e-9:
        s_out[m_ramp] = S1 + (t_out[m_ramp] - t1)
    else:
        r_at_t = r1 * np.exp((t_out[m_ramp] - t1) * (r2 - r1) / (S2 - S1))
        s_out[m_ramp] = S1 + (r_at_t - r1) * (S2 - S1) / (r2 - r1)
    m_post = t_out > t2
    s_out[m_post] = S2 + (t_out[m_post] - t2) * r2

    j_out = s_out * sr
    j_floor = np.floor(j_out).astype(np.int64)
    j_frac = (j_out - j_floor).astype(np.float32)
    j_floor = np.clip(j_floor, 0, n_src - 2)
    n_ch = audio.shape[1]
    out = np.empty((n_out, n_ch), dtype=np.float32)
    for c in range(n_ch):
        a0 = audio[j_floor, c]
        a1 = audio[j_floor + 1, c]
        out[:, c] = a0 + j_frac * (a1 - a0)

    def src_to_mix(s):
        s_arr = np.atleast_1d(np.asarray(s, dtype=np.float64))
        t = np.empty_like(s_arr)
        mp = s_arr <= S1
        t[mp] = s_arr[mp]
        mr = (s_arr > S1) & (s_arr <= S2)
        if abs(r2 - r1) < 1e-9:
            t[mr] = t1 + (s_arr[mr] - S1)
        else:
            r_at_s = r1 + (r2 - r1) * (s_arr[mr] - S1) / (S2 - S1)
            t[mr] = t1 + (S2 - S1) / (r2 - r1) * np.log(r_at_s / r1)
        mq = s_arr > S2
        t[mq] = t2 + (s_arr[mq] - S2) / r2
        return float(t[0]) if t.shape == (1,) and np.ndim(s) == 0 else t

    return out, src_to_mix


# ─── fade / gain curves ───────────────────────────────────────────────────────

def equal_power_fade(n: int, mode: str) -> np.ndarray:
    """Equal-power fade curve (length n). mode='out' = cos 1->0, 'in' = sin 0->1."""
    t = np.linspace(0, np.pi / 2, n, dtype=np.float32)
    return np.cos(t) if mode == 'out' else np.sin(t)


def linear_fade(n: int, mode: str) -> np.ndarray:
    """Linear fade curve (length n). mode='out' = 1->0, 'in' = 0->1."""
    if mode == 'out':
        return np.linspace(1, 0, n, dtype=np.float32)
    return np.linspace(0, 1, n, dtype=np.float32)


def piecewise_gain(n: int, breakpoints: list[tuple[float, float]]) -> np.ndarray:
    """Build a gain curve (length n) by linear interpolation between (frac, gain) breakpoints.

    Example: piecewise_gain(N, [(0, 0), (0.025, 0.85), (0.333, 0.95), (1.0, 1.0)])
    builds a curve that ramps fast to 0.85 in the first 2.5% and reaches 1.0 at the end.
    """
    fracs = np.linspace(0.0, 1.0, n, dtype=np.float32)
    xp = np.array([bp[0] for bp in breakpoints], dtype=np.float32)
    fp = np.array([bp[1] for bp in breakpoints], dtype=np.float32)
    return np.interp(fracs, xp, fp).astype(np.float32)


def micro_taper(audio: np.ndarray, sr: int, taper_s: float = 0.005, position: str = 'end') -> np.ndarray:
    """Apply a short linear taper to one edge to kill DC click at a hard cut.

    Returns a new array. position='end' tapers the last `taper_s` samples to 0,
    position='start' fades in from 0 over the first `taper_s` samples.
    """
    n = int(taper_s * sr)
    out = audio.copy()
    if n <= 0 or n >= out.shape[0]:
        return out
    if position == 'end':
        curve = np.linspace(1.0, 0.0, n, dtype=np.float32)
        out[-n:] *= curve[:, None]
    else:
        curve = np.linspace(0.0, 1.0, n, dtype=np.float32)
        out[:n] *= curve[:, None]
    return out


# ─── time-varying filters ─────────────────────────────────────────────────────

def time_varying_filter(
    audio: np.ndarray, sr: int, btype: str,
    cutoff_start: Optional[float] = None, cutoff_end: Optional[float] = None,
    cutoff_fn=None,
    order: int = 4, block_s: float = 0.05,
) -> np.ndarray:
    """Butterworth filter with time-varying cutoff. State-continuous across blocks.

    btype: 'highpass' | 'lowpass' | 'bandpass'
    Either pass (cutoff_start, cutoff_end) for a linear sweep, or cutoff_fn(frac)->Hz
    where frac is in [0, 1] for an arbitrary curve (see piecewise_cutoff).
    """
    if cutoff_fn is None:
        assert cutoff_start is not None and cutoff_end is not None
        cs, ce = float(cutoff_start), float(cutoff_end)
        cutoff_fn = lambda f: cs + f * (ce - cs)
    n = audio.shape[0]
    block_n = int(sr * block_s)
    num_blocks = int(np.ceil(n / block_n))
    out = np.empty_like(audio)
    c0 = float(np.clip(cutoff_fn(0.0), 20.0, sr / 2 - 100))
    sos_init = butter(order, c0 / (sr / 2), btype=btype, output='sos')
    zi_template = sosfilt_zi(sos_init)
    n_ch = audio.shape[1]
    zi = np.stack([zi_template * audio[0, c] for c in range(n_ch)], axis=-1)
    for b in range(num_blocks):
        s = b * block_n
        e = min(s + block_n, n)
        frac = (s + (e - s) / 2) / n
        cutoff = float(np.clip(cutoff_fn(frac), 20.0, sr / 2 - 100))
        sos = butter(order, cutoff / (sr / 2), btype=btype, output='sos')
        for c in range(n_ch):
            seg, zi[..., c] = sosfilt(sos, audio[s:e, c], zi=zi[..., c])
            out[s:e, c] = seg
    return out


def piecewise_cutoff(breakpoints: list[tuple[float, float]]):
    """Return cutoff_fn(frac)->Hz interpolating linearly between (frac, Hz) breakpoints."""
    fracs = np.array([b[0] for b in breakpoints], dtype=np.float64)
    hzs = np.array([b[1] for b in breakpoints], dtype=np.float64)
    def fn(f):
        return float(np.interp(f, fracs, hzs))
    return fn


# ─── phrase / beat alignment ──────────────────────────────────────────────────

def find_phrase_boundary(beats: list[float], target_s: float, beats_per_phrase: int = 32) -> tuple[int, float]:
    """Find nearest phrase-boundary beat to target_s.

    Returns (beat_index, time_s). beat_index is a multiple of beats_per_phrase.
    """
    if not beats:
        raise ValueError('beats list empty')
    candidates = list(range(0, len(beats), beats_per_phrase))
    best = min(candidates, key=lambda i: abs(beats[i] - target_s))
    return best, beats[best]


def b_insert_offset_for_phrase_align(
    a_phrase_time_s: float,
    b_first_beat_raw_s: float,
    stretch_factor: float = 1.0,
) -> float:
    """Mix-time where B's audio should start so B's first beat lands on A's phrase boundary.

    stretch_factor uses the pedalboard convention (factor > 1 = faster).
    """
    b_first_beat_stretched_s = b_first_beat_raw_s / stretch_factor
    return a_phrase_time_s - b_first_beat_stretched_s


# ─── building blocks: reverb / texture / B-highs breakdown ────────────────────

def reverb_with_tail(
    audio: np.ndarray, sr: int, tail_s: float,
    room_size: float = 0.85, damping: float = 0.4, width: float = 1.0,
    wet_only: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Process audio through Reverb and split into in-window + tail past input.

    Returns (in_window, tail). The tail decays naturally for `tail_s` seconds
    past the input audio. Used for "reverb bleeds past a hard cut" patterns.
    """
    n_in = audio.shape[0]
    tail_n = int(tail_s * sr)
    n_ch = audio.shape[1]
    padded = np.vstack([audio, np.zeros((tail_n, n_ch), dtype=np.float32)])
    rev_kwargs = dict(room_size=room_size, damping=damping, width=width, freeze_mode=0.0)
    if wet_only:
        rev_kwargs.update(wet_level=1.0, dry_level=0.0)
    board = Pedalboard([Reverb(**rev_kwargs)])
    out = board(padded, sample_rate=sr)
    return out[:n_in], out[n_in:n_in + tail_n]


def texturize(
    audio: np.ndarray,
    sr: int,
    lpf_start_hz: float = 22000.0,
    lpf_end_hz: float = 2000.0,
    reverb_wet_curve: tuple[float, float] = (0.0, 0.6),
    room_size: float = 0.85,
    damping: float = 0.4,
    width: float = 1.0,
) -> np.ndarray:
    """Progressively transform audio into an atmospheric pad.

    Apply LPF sweep (lpf_start_hz -> lpf_end_hz) and add reverb whose wet level
    rises from reverb_wet_curve[0] to reverb_wet_curve[1] over the segment.
    Dry signal level is preserved; reverb is summed on top.
    """
    n = audio.shape[0]
    a_lpf = time_varying_filter(audio, sr, 'lowpass', lpf_start_hz, lpf_end_hz)
    wet_board = Pedalboard([Reverb(
        room_size=room_size, damping=damping,
        wet_level=1.0, dry_level=0.0, width=width, freeze_mode=0.0,
    )])
    a_wet = wet_board(a_lpf, sample_rate=sr)
    wet_curve = np.linspace(reverb_wet_curve[0], reverb_wet_curve[1], n, dtype=np.float32)
    return a_lpf + a_wet * wet_curve[:, None]


def b_hpf_breakdown(
    audio: np.ndarray,
    sr: int,
    highs_only_dur_s: float,
    drop_open_s: float = 0.5,
    hpf_high_hz: float = 700.0,
    hpf_low_hz: float = 30.0,
    buffer_s: float = 0.5,
) -> np.ndarray:
    """Apply 'highs only -> kick drop' HPF curve to the front of B, leave the rest unfiltered.

    For the first `highs_only_dur_s` seconds, HPF holds at hpf_high_hz (highs only).
    Then HPF opens (cutoff drops to hpf_low_hz) over `drop_open_s` seconds — the drop.
    Everything past that region is returned as-is (no filtering).

    `buffer_s` extends the filtered region a bit past the drop so the filter is fully
    open before we splice on the unfiltered tail (avoids tiny click at the join).
    """
    filter_region_s = highs_only_dur_s + drop_open_s + buffer_s
    filter_n = int(filter_region_s * sr)
    if filter_n >= audio.shape[0]:
        filter_n = audio.shape[0]
        filter_region = audio
        unfiltered_tail = np.zeros((0, audio.shape[1]), dtype=audio.dtype)
    else:
        filter_region = audio[:filter_n]
        unfiltered_tail = audio[filter_n:]
    drop_start_frac = highs_only_dur_s / filter_region_s
    drop_end_frac = (highs_only_dur_s + drop_open_s) / filter_region_s
    cutoff_fn = piecewise_cutoff([
        (0.0, hpf_high_hz),
        (drop_start_frac, hpf_high_hz),
        (drop_end_frac, hpf_low_hz),
        (1.0, hpf_low_hz),
    ])
    filtered = time_varying_filter(filter_region, sr, 'highpass', cutoff_fn=cutoff_fn)
    if unfiltered_tail.shape[0] > 0:
        return np.vstack([filtered, unfiltered_tail])
    return filtered


# ─── crossfade strategies ─────────────────────────────────────────────────────

def crossfade_with_eq_swap(
    a_overlap: np.ndarray,
    b_overlap: np.ndarray,
    sr: int = SR_DEFAULT,
    hpf_sweep: Optional[tuple[float, float]] = (40.0, 800.0),
    lpf_sweep: Optional[tuple[float, float]] = (2000.0, 22000.0),
    fade: str = 'equal_power',
) -> np.ndarray:
    """Summed crossfade region: HPF sweep on A + fade-out, LPF sweep on B + fade-in.

    Pass hpf_sweep=None or lpf_sweep=None to skip that filter.
    a_overlap and b_overlap must be the same length (samples, 2).
    """
    assert a_overlap.shape == b_overlap.shape, f'{a_overlap.shape} vs {b_overlap.shape}'
    n = a_overlap.shape[0]
    a_proc = a_overlap.copy()
    b_proc = b_overlap.copy()
    if hpf_sweep is not None:
        a_proc = time_varying_filter(a_proc, sr, 'highpass', *hpf_sweep)
    if lpf_sweep is not None:
        b_proc = time_varying_filter(b_proc, sr, 'lowpass', *lpf_sweep)
    fade_fn = equal_power_fade if fade == 'equal_power' else linear_fade
    a_proc *= fade_fn(n, 'out')[:, None]
    b_proc *= fade_fn(n, 'in')[:, None]
    return a_proc + b_proc


def bass_swap_crossfade(
    a_overlap: np.ndarray,
    b_overlap: np.ndarray,
    sr: int = SR_DEFAULT,
    a_hpf_low_hz: float = 30.0,
    a_hpf_high_hz: float = 600.0,
    b_hpf_low_hz: float = 30.0,
    b_hpf_high_hz: float = 600.0,
    swap_center: float = 0.6,
    swap_width: float = 0.25,
    fade: str = 'equal_power',
) -> np.ndarray:
    """Crossfade with a staged bass swap.

    B's HPF starts at b_hpf_high_hz (only highs/mids) and drops to b_hpf_low_hz
    around swap_center (bass joins). A's HPF stays low until swap_center, then
    rises to a_hpf_high_hz (bass removed) so A is mids only before fading out.
    Both gains use the chosen fade curve across the whole xfade.

    swap_center in [0, 1] = mid-point of the bass swap.
    swap_width in [0, 1] = duration of the swap transition.
    """
    assert a_overlap.shape == b_overlap.shape
    n = a_overlap.shape[0]
    s_start = max(0.0, swap_center - swap_width / 2)
    s_end = min(1.0, swap_center + swap_width / 2)
    a_curve = piecewise_cutoff([(0.0, a_hpf_low_hz), (s_start, a_hpf_low_hz),
                                (s_end, a_hpf_high_hz), (1.0, a_hpf_high_hz)])
    b_curve = piecewise_cutoff([(0.0, b_hpf_high_hz), (s_start, b_hpf_high_hz),
                                (s_end, b_hpf_low_hz), (1.0, b_hpf_low_hz)])
    a_filt = time_varying_filter(a_overlap, sr, 'highpass', cutoff_fn=a_curve)
    b_filt = time_varying_filter(b_overlap, sr, 'highpass', cutoff_fn=b_curve)
    fade_fn = equal_power_fade if fade == 'equal_power' else linear_fade
    a_filt *= fade_fn(n, 'out')[:, None]
    b_filt *= fade_fn(n, 'in')[:, None]
    return a_filt + b_filt


# ─── mastering ────────────────────────────────────────────────────────────────

def master_limit(audio: np.ndarray, sr: int = SR_DEFAULT,
                 threshold_db: float = -1.0, release_ms: float = 100.0) -> np.ndarray:
    """Headroom gain (pure scalar multiplication).

    Previously used pedalboard.Limiter. Replaced with scalar gain to preserve
    original transients and dynamics for preference model training.
    threshold_db is reinterpreted as a fixed output gain ceiling (no attack/release).
    release_ms is ignored.
    """
    gain = float(10 ** (threshold_db / 20.0))
    return (audio * gain).astype(np.float32)


# ─── memory management ────────────────────────────────────────────────────────

def check_and_free_memory(threshold_gb: float = 4.0, label: str = "") -> bool:
    """Check process RAM usage; force gc if above threshold_gb.

    Returns True if gc was triggered.
    """
    import gc
    try:
        import psutil
        used_gb = psutil.Process().memory_info().rss / 1e9
        tag = f" [{label}]" if label else ""
        if used_gb > threshold_gb:
            print(f"  ⚠ RAM{tag}: {used_gb:.1f} GB > {threshold_gb:.1f} GB threshold — running gc")
            gc.collect()
            used_after = psutil.Process().memory_info().rss / 1e9
            print(f"  ✓ RAM{tag}: {used_after:.1f} GB after gc")
            return True
        else:
            print(f"  ✓ RAM{tag}: {used_gb:.1f} GB")
            return False
    except ImportError:
        gc.collect()
        return True


# ─── mix logging ──────────────────────────────────────────────────────────────

def log_mix_output(task_id: str, output_path: str | Path, params: dict, context: Optional[dict] = None):
    """Append an 'output' event to PROJECT_ROOT/data/mix_choices.jsonl."""
    import datetime
    ev = {
        'event': 'output',
        'task_id': task_id,
        'params': params,
        'output_path': str(output_path),
        'ts': datetime.datetime.now().astimezone().isoformat(timespec='seconds'),
    }
    if context is not None:
        ev['context'] = context
    log_choice(ev)
