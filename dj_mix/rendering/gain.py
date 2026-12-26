"""Assembly-time gain utilities.

Three concerns, kept separate:

  1. normalize_to_lufs  — bring a source track to a reference integrated LUFS.
  2. energy_arc_curve   — per-bar gain rider so the mix has dynamic shape.
  3. master_limiter     — brickwall true-peak limiter for the final output.

These are called by the assembler, not by per-transition processors.
Per-transition processors handle only crossfade-sum clipping prevention.
"""

from __future__ import annotations

import numpy as np

from .defaults import (
    ARC_MAX_BOOST_DB,
    ARC_MAX_CUT_DB,
    ARC_TARGET_DB,
    HEADROOM_DB,
    MASTER_PEAK_CEILING_DB,
    MASTER_TARGET_LUFS,
)

# ---------------------------------------------------------------------------
# 1. LUFS normalisation
# ---------------------------------------------------------------------------

def measure_integrated_lufs(y: np.ndarray, sr: int) -> float:
    """Measure integrated loudness (ITU-R BS.1770-4) of a mono or stereo signal.

    Uses a simple gating approximation: blocks below -70 LUFS are excluded.
    For production use, pyloudnorm gives exact results; this is fast and good
    enough for gain staging.
    """
    if y.ndim == 2:
        y_mono = y.mean(axis=1)
    else:
        y_mono = y

    block_s = 0.4          # 400ms blocks per BS.1770
    hop_s = 0.1            # 100ms hop
    block_n = int(sr * block_s)
    hop_n = int(sr * hop_s)

    # K-weighting per ITU-R BS.1770-4:
    #   Stage 1 — pre-filter: high-shelf at 1681.97 Hz, +4 dB (head-acoustic effect)
    #   Stage 2 — RLB filter: 2nd-order high-pass at 38.13 Hz

    from scipy.signal import sosfilt

    # Stage 1: shelving pre-filter coefficients (exact BS.1770 values)
    # H(s) = (s^2 + (Vh/Q)*wh*s + Vh*wh^2) / (s^2 + (wh/Q)*s + wh^2)
    # Bilinear-transform approximation via matched analogue prototype
    Vh = 10 ** (3.999843853 / 20.0)
    Vb = 10 ** (3.999843853 / 40.0)
    Q = 0.7071752
    K = np.tan(np.pi * 1681.97 / sr)
    a0 = 1 + K / Q + K * K
    b0 = (Vh + Vb * K / Q + K * K) / a0
    b1 = 2 * (K * K - Vh) / a0
    b2 = (Vh - Vb * K / Q + K * K) / a0
    a1 = 2 * (K * K - 1) / a0
    a2 = (1 - K / Q + K * K) / a0
    sos_shelf = np.array([[b0, b1, b2, 1.0, a1, a2]])

    # Stage 2: RLB 2nd-order high-pass at 38.13 Hz
    K2 = np.tan(np.pi * 38.13 / sr)
    a0_hp = 1 + K2 / 0.7071752 + K2 * K2
    sos_hp = np.array([[1.0, -2.0, 1.0,
                        1.0, 2 * (K2 * K2 - 1) / a0_hp,
                        (1 - K2 / 0.7071752 + K2 * K2) / a0_hp]])

    y64 = y_mono.astype(np.float64)
    y_k = sosfilt(sos_shelf, y64)
    y_k = sosfilt(sos_hp, y_k)

    # Compute per-block mean square power.
    powers = []
    for start in range(0, len(y_k) - block_n, hop_n):
        block = y_k[start : start + block_n]
        powers.append(float(np.mean(block ** 2)))

    if not powers:
        return -70.0

    powers = np.array(powers)

    # Absolute gate: exclude blocks below -70 LUFS (~1e-7 linear power).
    gate_thresh = 10 ** ((-70.0 - 0.691) / 10.0)
    gated = powers[powers >= gate_thresh]
    if len(gated) == 0:
        gated = powers

    # Relative gate: exclude blocks more than 10 LU below ungated mean.
    ungated_mean = float(gated.mean())
    rel_thresh = ungated_mean * 10 ** (-10.0 / 10.0)
    gated2 = gated[gated >= rel_thresh]
    if len(gated2) == 0:
        gated2 = gated

    lufs = -0.691 + 10.0 * np.log10(float(gated2.mean()) + 1e-12)
    return float(lufs)


def normalize_gain_db(y: np.ndarray, sr: int, target_lufs: float = MASTER_TARGET_LUFS) -> float:
    """Return the dB gain needed to bring y to target_lufs.

    Does not modify y. Apply via  y * db_to_lin(gain_db).
    """
    measured = measure_integrated_lufs(y, sr)
    return float(target_lufs - measured)


# ---------------------------------------------------------------------------
# 2. Energy-arc gain curve
# ---------------------------------------------------------------------------

def energy_arc_curve(
    bar_rms_db: list[float],
    bar_times_s: list[float],
    total_samples: int,
    sr: int,
    target_rms_db: float = ARC_TARGET_DB,
    max_boost_db: float = ARC_MAX_BOOST_DB,
    max_cut_db: float = ARC_MAX_CUT_DB,
    smoothing_bars: int = 4,
) -> np.ndarray:
    """Build a per-sample gain curve that rides the mix energy toward target_rms_db.

    The curve is bar-resolution and then linearly interpolated to sample
    resolution so it is smooth enough for audio use.

    Args:
        bar_rms_db: RMS level per bar (from EnvelopeResult.rms_bar_db).
        bar_times_s: Start time of each bar in seconds.
        total_samples: Total length of the mix in samples.
        sr: Sample rate.
        target_rms_db: Desired average RMS across the mix.
        max_boost_db: Maximum gain applied (upward correction).
        max_cut_db: Maximum attenuation applied (downward correction).
        smoothing_bars: Half-width of the smoothing window (in bars).

    Returns:
        Linear gain array of shape (total_samples,), float32.
    """
    if not bar_rms_db:
        return np.ones(total_samples, dtype=np.float32)

    rms = np.array(bar_rms_db, dtype=np.float64)
    times = np.array(bar_times_s, dtype=np.float64)

    # Desired correction per bar (positive = boost, negative = cut).
    correction_db = target_rms_db - rms

    # Clamp.
    correction_db = np.clip(correction_db, -max_cut_db, max_boost_db)

    # Smooth over neighbouring bars to avoid rapid gain swings.
    if smoothing_bars > 0 and len(correction_db) > 1:
        # Clamp kernel to array length so convolve(mode='same') stays same size.
        kernel_size = min(2 * smoothing_bars + 1, len(correction_db))
        kernel = np.ones(kernel_size, dtype=np.float64) / kernel_size
        correction_db = np.convolve(correction_db, kernel, mode='same')
        # mode='same' returns max(len(a), len(kernel)); trim if kernel was larger.
        correction_db = correction_db[: len(rms)]

    # Convert dB → linear.
    gain_bars = 10.0 ** (correction_db / 20.0)

    # Interpolate bar-level values to sample resolution.
    # Use time in seconds as xp (unique, monotone) rather than sample indices
    # which can collapse to duplicates after clipping.
    times_clipped = np.clip(times, 0.0, total_samples / sr)
    sample_axis = np.arange(total_samples, dtype=np.float64) / sr
    gain_samples = np.interp(sample_axis, times_clipped, gain_bars)

    return gain_samples.astype(np.float32)


# ---------------------------------------------------------------------------
# 3. Headroom adjustment (gain multiplication only — no dynamics)
# ---------------------------------------------------------------------------

def _measure_lufs_ffmpeg(path: str) -> float:
    """Measure integrated LUFS via ffmpeg ebur128 (ITU-R BS.1770-4, accurate).

    ebur128 prints per-frame lines like "[...] I: -70.0 LUFS ..." throughout
    processing, then a summary block "    I:         -10.9 LUFS" at the end.
    We take the last match so we always read the final integrated value.
    """
    import re
    import subprocess
    result = subprocess.run(
        ["ffmpeg", "-i", path, "-af", "ebur128", "-f", "null", "-"],
        capture_output=True, text=True,
    )
    matches = re.findall(r"I:\s+([-\d.]+)\s+LUFS", result.stderr)
    if not matches:
        raise RuntimeError(f"ffmpeg ebur128 measurement failed:\n{result.stderr[-500:]}")
    return float(matches[-1])


def _measure_true_peak_ffmpeg(path: str) -> float:
    """Measure True Peak in dBTP via ffmpeg ebur128."""
    import re
    import subprocess
    result = subprocess.run(
        ["ffmpeg", "-i", path, "-af", "ebur128=peak=true", "-f", "null", "-"],
        capture_output=True, text=True,
    )
    # Summary line: "    Peak:        2.3 dBFS"  (under "True peak:" section)
    matches = re.findall(r"Peak:\s+([-+\d.]+)\s+dBFS", result.stderr)
    if not matches:
        raise RuntimeError(f"ffmpeg true-peak measurement failed:\n{result.stderr[-500:]}")
    return float(matches[-1])


def _ffmpeg_loudnorm_2pass(
    input_path: str,
    output_path: str,
    target_lufs: float,
    peak_ceiling_db: float,
    *,
    bits: int = 24,
    lra: float = 20.0,
) -> dict:
    """Loudness-normalise to target LUFS with a true-peak ceiling via ffmpeg loudnorm.

    Two passes (file streamed, never loaded into RAM):
      1. Measure integrated loudness / true-peak / LRA / threshold (print_format=json).
      2. Apply with the measured values and ``linear=true`` so the loudness
         correction is a single scalar gain (dynamics preserved — no compression);
         loudnorm's built-in true-peak limiter only clamps inter-sample peaks that
         would exceed ``peak_ceiling_db``.

    Replaces the earlier ``volume,alimiter`` approach: a bare alimiter (even with
    naive oversampling) could not hold the true-peak ceiling on this material —
    it let peaks through to ~0 dBTP regardless of ``limit``. loudnorm's true-peak
    limiter is the proven, correct stage here (verified ≤ ceiling on full mixes).

    Returns the pass-1 measurement dict.
    """
    import json
    import subprocess

    p1 = subprocess.run(
        ["ffmpeg", "-hide_banner", "-i", input_path,
         "-af", f"loudnorm=I={target_lufs}:TP={peak_ceiling_db}:LRA={lra}:print_format=json",
         "-f", "null", "-"],
        capture_output=True, text=True,
    )
    err = p1.stderr
    start, end = err.rfind("{"), err.rfind("}")
    if start == -1 or end == -1:
        raise RuntimeError(f"loudnorm measure failed:\n{err[-800:]}")
    meas = json.loads(err[start:end + 1])

    sample_fmt = "s32" if bits == 24 else "s16"
    af = (
        f"loudnorm=I={target_lufs}:TP={peak_ceiling_db}:LRA={lra}"
        f":measured_I={meas['input_i']}:measured_TP={meas['input_tp']}"
        f":measured_LRA={meas['input_lra']}:measured_thresh={meas['input_thresh']}"
        f":linear=true:print_format=summary"
    )
    args = ["ffmpeg", "-y", "-i", input_path, "-af", af,
            "-ar", "44100", "-sample_fmt", sample_fmt, "-c:a", "flac"]
    if bits == 24:
        args += ["-bits_per_raw_sample", "24"]
    args += [output_path]
    p2 = subprocess.run(args, capture_output=True, text=True)
    if p2.returncode != 0:
        raise RuntimeError(f"loudnorm apply failed:\n{p2.stderr[-800:]}")
    return meas


def master(
    input_path: str,
    output_path: str,
    *,
    target_lufs: float = MASTER_TARGET_LUFS,
    peak_ceiling_db: float = MASTER_PEAK_CEILING_DB,
    bits: int = 24,
    max_iter: int = 4,
    lufs_tolerance: float = 0.2,
) -> dict:
    """Loudness-normalise a finished mix to target LUFS with true-peak limiting.

    Pipeline (all via ffmpeg — file is never loaded into RAM):
      1. Measure input LUFS + true peak (ebur128).
      2. Two-pass loudnorm (linear=true) to target_lufs with a true-peak ceiling:
         a single scalar gain for the loudness correction (dynamics preserved),
         plus loudnorm's true-peak limiter clamping only inter-sample excursions
         above peak_ceiling_db.
      3. Re-measure output LUFS + true peak and report.

    ``max_iter`` / ``lufs_tolerance`` are accepted for backward compatibility but
    unused: loudnorm hits the target in one apply pass.
    """
    import os

    input_lufs = _measure_lufs_ffmpeg(input_path)
    input_tp = _measure_true_peak_ffmpeg(input_path)

    tmp_path = output_path + ".tmp.flac"
    try:
        _ffmpeg_loudnorm_2pass(
            input_path, tmp_path, target_lufs, peak_ceiling_db, bits=bits,
        )
        os.replace(tmp_path, output_path)
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise

    current_lufs = _measure_lufs_ffmpeg(output_path)
    output_tp = _measure_true_peak_ffmpeg(output_path)

    return {
        "input_lufs": round(input_lufs, 2),
        "input_tp_dbfs": round(input_tp, 2),
        "output_lufs": round(current_lufs, 2),
        "output_tp_dbfs": round(output_tp, 2),
        "gain_applied_db": round(current_lufs - input_lufs, 2),
        "target_lufs": target_lufs,
        "peak_ceiling_db": peak_ceiling_db,
        "output_path": output_path,
    }


def apply_headroom(y: np.ndarray, headroom_db: float = HEADROOM_DB) -> np.ndarray:
    """Apply a fixed headroom gain to the entire mix.

    Pure scalar multiplication — no compression, no limiting, no attack/release.
    Preserves transients and the original dynamic character of every track.

    Args:
        y: Audio (mono or stereo), any float dtype.
        headroom_db: Gain in dB (negative = attenuate). Default -2.5 dB.

    Returns:
        Scaled audio, float32.
    """
    gain = float(10 ** (headroom_db / 20.0))
    return (y * gain).astype(np.float32)
