"""Audio feature extraction using Essentia instead of librosa.

Replaces librosa-based feature extraction with Essentia for:
- Tempo/BPM estimation
- Key detection
- Loudness measurement (LUFS)
- Energy/spectral features

Maintains backward compatibility with existing mix_track_features.json format.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

try:
    from essentia.standard import (
        KeyExtractor,
        LoudnessEBUR128,
    )
    ESSENTIA_AVAILABLE = True
except ImportError:
    ESSENTIA_AVAILABLE = False


def _track_beats(audio: np.ndarray, sr: int, analysis_sr: int = 22050):
    """Shared librosa beat-tracking core for extract_bpm / extract_bpm_and_beat_grid.

    Returns (bpm, beat_times, is_confident). beat_times is None only when librosa
    itself failed to run (missing dependency, decode error, etc) - the 120.0
    fallback BPM in that case mirrors extract_bpm's old bare `except` behavior.
    """
    # Convert to mono if stereo
    if audio.ndim == 2:
        audio = audio.mean(axis=1)

    # Resample if needed
    if sr != analysis_sr:
        from scipy import signal
        ratio = analysis_sr / sr
        n_samples = int(audio.shape[0] * ratio)
        audio = signal.resample(audio, n_samples).astype(np.float32)
        sr = analysis_sr
    else:
        audio = audio.astype(np.float32)

    # Use librosa for reliable BPM estimation
    try:
        import librosa

        from .tempo_stability import is_tempo_confident

        tempo, beat_frames = librosa.beat.beat_track(y=audio, sr=sr, hop_length=512,
                                                       units="frames")
        bpm = float(np.atleast_1d(tempo)[0])
        # Double check for octave errors
        if bpm < 80:
            bpm *= 2
        beat_times = librosa.frames_to_time(beat_frames, sr=sr, hop_length=512)
        return bpm, beat_times, is_tempo_confident(beat_times)
    except Exception:
        # Fallback: return default BPM, no beat grid available
        return 120.0, None, False


def extract_bpm(audio: np.ndarray, sr: int, analysis_sr: int = 22050) -> float | None:
    """Estimate BPM (librosa as default, essentia as fallback).

    Uses librosa for reliability, since essentia tempo estimation requires
    precomputed onset detection values.

    Args:
        audio: audio array (mono or stereo)
        sr: sample rate
        analysis_sr: target analysis sample rate (default 22050 Hz)

    Returns:
        BPM as float, or None if the beat tracker's own inter-beat intervals
        are too irregular to trust (beatless ambient/drone material - the
        tracker always returns SOME number, so this is a confidence gate, not
        an error case). See `tempo_stability.py`.
    """
    bpm, beat_times, confident = _track_beats(audio, sr, analysis_sr)
    if beat_times is None:
        return bpm  # librosa unavailable/failed - fixed fallback, no confidence gate
    return bpm if confident else None


def extract_bpm_and_beat_grid(audio: np.ndarray, sr: int, analysis_sr: int = 22050) -> tuple[float | None, float | None]:
    """Like extract_bpm, but also returns a beat-grid anchor in one pass (no
    duplicate beat-tracking work).

    Returns (bpm, beat_offset_s). beat_offset_s is the first detected beat's
    timestamp in seconds - combined with bpm it lets a consumer predict every
    later beat/bar boundary via `beat_offset_s + n * 60/bpm`. Both are None
    when the tracker isn't confident (beatless material) or no beats were
    found at all.
    """
    bpm, beat_times, confident = _track_beats(audio, sr, analysis_sr)
    if beat_times is None:
        return bpm, None  # librosa unavailable/failed - fixed fallback BPM, no beat grid
    if not confident or len(beat_times) == 0:
        return None, None  # not confident enough to trust either number
    return bpm, round(float(beat_times[0]), 4)


def extract_key(audio: np.ndarray, sr: int, analysis_sr: int = 22050) -> dict[str, Any]:
    """Estimate key using Essentia KeyExtractor.

    Args:
        audio: audio array (mono or stereo)
        sr: sample rate
        analysis_sr: target analysis sample rate (default 22050 Hz)

    Returns:
        dict with 'pitch_class', 'mode', 'confidence'
    """
    if not ESSENTIA_AVAILABLE:
        raise ImportError("essentia is not installed. Install with: pip install essentia")

    # Convert to mono if stereo
    if audio.ndim == 2:
        audio = audio.mean(axis=1)

    # Resample if needed
    if sr != analysis_sr:
        from scipy import signal
        ratio = analysis_sr / sr
        n_samples = int(audio.shape[0] * ratio)
        audio = signal.resample(audio, n_samples).astype(np.float32)
    else:
        audio = audio.astype(np.float32)

    # Use Essentia KeyExtractor
    key_extractor = KeyExtractor()
    key_note, mode, strength = key_extractor(audio)

    # key_note is already a string like "D", "C#", etc.
    # Extract just the pitch class (before any mode/octave info)
    pitch_class = key_note.split()[0] if ' ' in key_note else key_note

    return {
        "pitch_class": pitch_class,
        "mode": mode.lower(),  # "major" or "minor"
        "confidence": float(strength),
    }


def extract_loudness(audio: np.ndarray, sr: int) -> dict[str, float]:
    """Estimate loudness using Essentia LoudnessEBUR128.

    Args:
        audio: audio array (mono or stereo)
        sr: sample rate

    Returns:
        dict with 'integrated_loudness_lufs', 'true_peak_dbfs', 'loudness_range_lu'
    """
    if not ESSENTIA_AVAILABLE:
        raise ImportError("essentia is not installed. Install with: pip install essentia")

    # Ensure stereo for LoudnessEBUR128
    if audio.ndim == 1:
        audio = np.stack([audio, audio], axis=1)
    elif audio.ndim == 2:
        # Check shape: should be (n_samples, 2) for stereo
        if audio.shape[1] != 2:
            if audio.shape[0] == 2:
                # Wrong orientation, transpose
                audio = audio.T
            else:
                # Mono audio, duplicate to stereo
                audio = np.stack([audio[:, 0] if audio.shape[1] > 0 else audio.flatten(),
                                 audio[:, 0] if audio.shape[1] > 0 else audio.flatten()], axis=1)

    # Use Essentia LoudnessEBUR128
    loudness_meter = LoudnessEBUR128()
    loudness_values, loudness_range, integrated_loudness, true_peak = loudness_meter(audio.astype(np.float32))

    return {
        "integrated_loudness_lufs": float(integrated_loudness),
        "loudness_range_lu": float(loudness_range[0]) if len(loudness_range) > 0 else 0.0,
        "true_peak_dbfs": float(true_peak),
    }


def extract_spectral_features(
    audio: np.ndarray,
    sr: int,
    hop_s: float = 0.05,
) -> dict[str, float]:
    """Extract spectral features using scipy/numpy (essentia alternatives).

    Args:
        audio: audio array (mono or stereo)
        sr: sample rate
        hop_s: hop size in seconds

    Returns:
        dict with spectral features (mean values)
    """
    # Convert to mono if stereo
    if audio.ndim == 2:
        audio = audio.mean(axis=1)

    hop_length = int(sr * hop_s)
    n_fft = max(2048, 2 ** int(np.ceil(np.log2(hop_length * 4))))

    # Compute STFT
    from scipy import signal
    freqs, _, Sxx = signal.spectrogram(
        audio.astype(np.float32),
        sr,
        nperseg=n_fft,
        noverlap=n_fft - hop_length,
    )

    # Spectral centroid
    spectral_centroids = []
    for col in Sxx.T:
        if col.sum() > 0:
            centroid = np.sum(freqs * col) / np.sum(col)
            spectral_centroids.append(centroid)

    centroid_mean = float(np.mean(spectral_centroids)) if spectral_centroids else 0.0

    # Spectral rolloff (95% of energy)
    spectral_rolloffs = []
    for col in Sxx.T:
        if col.sum() > 0:
            cumsum = np.cumsum(col)
            rolloff_idx = np.where(cumsum >= 0.95 * cumsum[-1])[0]
            if len(rolloff_idx) > 0:
                rolloff = freqs[rolloff_idx[0]]
                spectral_rolloffs.append(rolloff)

    rolloff_mean = float(np.mean(spectral_rolloffs)) if spectral_rolloffs else 0.0

    # Zero crossing rate
    zero_crossings = np.abs(np.diff(np.sign(audio)))
    zcr_mean = float(np.mean(zero_crossings[::hop_length])) if len(zero_crossings) > 0 else 0.0

    # RMS energy
    rms_values = []
    for i in range(0, len(audio) - n_fft, hop_length):
        frame = audio[i : i + n_fft].astype(np.float32)
        rms = np.sqrt(np.mean(frame ** 2))
        rms_values.append(rms)
    rms_mean = float(np.mean(rms_values)) if rms_values else 0.0

    return {
        "spectral_centroid_hz_mean": centroid_mean,
        "spectral_rolloff_hz_mean": rolloff_mean,
        "zero_crossing_rate_mean": zcr_mean,
        "rms_mean": rms_mean,
    }


def extract_energy_curve(
    audio: np.ndarray,
    sr: int,
    n_bins: int = 100,
    hop_s: float = 0.05,
) -> list[float]:
    """Extract energy envelope over time.

    Args:
        audio: audio array (mono or stereo)
        sr: sample rate
        n_bins: number of time bins
        hop_s: hop size in seconds

    Returns:
        list of energy values (normalized to 0..1)
    """
    # Convert to mono if stereo
    if audio.ndim == 2:
        audio = audio.mean(axis=1)

    # Compute frame energy (RMS)
    hop_length = int(sr * hop_s)
    n_fft = max(2048, 2 ** int(np.ceil(np.log2(hop_length * 4))))

    energy_values = []
    for i in range(0, len(audio) - n_fft, hop_length):
        frame = audio[i : i + n_fft].astype(np.float32)
        rms = np.sqrt(np.mean(frame ** 2))
        energy_values.append(float(rms))

    # Downsample to n_bins
    if len(energy_values) > n_bins:
        indices = np.linspace(0, len(energy_values) - 1, n_bins, dtype=int)
        energy_values = [energy_values[i] for i in indices]
    else:
        # Upsample if needed
        if len(energy_values) > 0:
            energy_values = np.interp(
                np.linspace(0, len(energy_values) - 1, n_bins),
                np.arange(len(energy_values)),
                energy_values,
            ).tolist()
        else:
            energy_values = [0.0] * n_bins

    # Normalize to 0..1
    max_energy = max(energy_values) if energy_values else 1.0
    if max_energy > 0:
        energy_values = [e / max_energy for e in energy_values]

    return energy_values


def extract_all_features(
    audio_path: str | Path,
    analysis_sr: int = 22050,
) -> dict[str, Any]:
    """Extract all features using Essentia.

    Args:
        audio_path: path to audio file
        analysis_sr: target analysis sample rate

    Returns:
        dict with all extracted features
    """
    if not ESSENTIA_AVAILABLE:
        raise ImportError("essentia is not installed. Install with: pip install essentia")

    audio_path = Path(audio_path)

    # Load audio info
    info = sf.info(str(audio_path))
    sr_original = info.samplerate
    channels = info.channels
    duration_s = info.duration

    # Load audio
    audio, sr = sf.read(str(audio_path), dtype=np.float32)
    if audio.ndim == 1:
        audio = np.expand_dims(audio, axis=1)

    # Ensure shape is (n_samples, channels)
    if audio.shape[0] < audio.shape[1]:
        audio = audio.T

    # Extract features
    print("  Extracting BPM...", end=" ", flush=True)
    bpm = extract_bpm(audio, sr, analysis_sr)
    print(f"✓ {bpm:.1f} BPM")

    print("  Extracting key...", end=" ", flush=True)
    key = extract_key(audio, sr, analysis_sr)
    print(f"✓ {key['pitch_class']}{key['mode'][0].upper()}")

    print("  Extracting loudness...", end=" ", flush=True)
    loudness = extract_loudness(audio, sr)
    print(f"✓ {loudness['integrated_loudness_lufs']:.1f} LUFS")

    print("  Extracting spectral features...", end=" ", flush=True)
    spectral = extract_spectral_features(audio, sr)
    print("✓")

    print("  Extracting energy curve...", end=" ", flush=True)
    energy_curve = extract_energy_curve(audio, sr)
    print(f"✓ {len(energy_curve)} bins")

    return {
        "duration_sec": float(duration_s),
        "sample_rate_native": int(sr_original),
        "channels": int(channels),
        "bpm": float(bpm),
        "key": key,
        "integrated_loudness_lufs": loudness["integrated_loudness_lufs"],
        "true_peak_dbfs": loudness["true_peak_dbfs"],
        "loudness_range_lu": loudness["loudness_range_lu"],
        "spectral_centroid_hz_mean": spectral["spectral_centroid_hz_mean"],
        "spectral_rolloff_hz_mean": spectral["spectral_rolloff_hz_mean"],
        "zero_crossing_rate_mean": spectral["zero_crossing_rate_mean"],
        "rms_mean": spectral["rms_mean"],
        "energy_curve_100": energy_curve,
    }
