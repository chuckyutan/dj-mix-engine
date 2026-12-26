"""Track analysis: BPM, beatgrid, downbeats (heuristic), key, 3-band energy, sections.

This is the **librosa-now** layer. M3 will replace BPM/downbeats/sections with
neural MIR; the JSON contract stays the same.

Outputs
-------
For a track at PATH, with stem = Path(PATH).stem:
  out_dir/<stem>.json   — summary (small, JSON-safe, human-readable)
  out_dir/<stem>.npz    — energy time-series (bands + RMS), too bulky for JSON

JSON schema
-----------
{
  "path": str,
  "sr_original": int,
  "duration_s": float,
  "channels": int,
  "tempo_bpm": float,
  "beats_s": [float, ...],
  "downbeat_offset": int,        # 0..3 — which beat is downbeat
  "downbeats_s": [float, ...],
  "beats_per_bar": 4,
  "key": str,                    # e.g. "Am", "F#"
  "key_confidence": float,       # 0..1
  "key_alt": str,                # second-best
  "sections": [
    {"start_s": float, "end_s": float, "kind": str, "label_idx": int}, ...
  ],
  "energy_npz": str,             # relative path to the NPZ
  "energy_hop_s": float,         # hop size in seconds
  "energy_band_edges_hz": [low_high, mid_high]   # 200, 2000 by default
}
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf

from .envelope import estimate_envelope
from .phrase import PhraseResult, detect_phrases
from .tempo_stability import TEMPO_STABILITY_CONFIDENT_MAX_PERCENT
from .tempo_stability import tempo_stability_percent as _tempo_stability

# Krumhansl-Schmuckler major / minor profiles (normalized).
_KS_MAJOR = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09,
                      2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_KS_MINOR = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53,
                      2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
_PITCH_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


# Coarse section labelling heuristic — purely energy-based for M1.
# (the brief plans neural MIR for this in M3)
_SECTION_LABELS = ("intro", "verse", "build", "drop", "breakdown", "bridge", "outro")


@dataclass
class Section:
    start_s: float
    end_s: float
    kind: str
    label_idx: int


@dataclass
class AnalysisResult:
    path: str
    sr_original: int
    duration_s: float
    channels: int
    tempo_bpm: float | None  # None when tempo_confident is False - suppressed rather than
    # reported/registered, since the beat tracker always returns SOME number even for
    # beatless material and a bogus BPM is worse than none for downstream matching/tagging
    beats_s: list[float]
    downbeat_offset: int
    downbeats_s: list[float]
    beats_per_bar: int
    key: str
    key_confidence: float
    key_alt: str
    sections: list[Section]
    energy_npz: str
    energy_hop_s: float
    energy_band_edges_hz: list[float]

    # Phrase detection (added in M2)
    phrases: PhraseResult | None = None
    envelope_npz: str | None = None

    # Audio descriptors (M3 expansion)
    loudness_lufs_overall: float | None = None
    loudness_lufs_npz: str | None = None  # timeseries in NPZ
    spectral_centroid_mean: float | None = None
    spectral_centroid_npz: str | None = None  # timeseries in NPZ
    onsets_s: list[float] | None = None
    tempo_stability_percent: float | None = None  # std dev of inter-beat intervals
    beat_strength_curve_npz: str | None = None  # per-beat energy
    hpss_percussive_ratio_mean: float | None = None
    hpss_percussive_ratio_npz: str | None = None  # timeseries
    zcr_mean: float | None = None
    zcr_npz: str | None = None
    rms_envelope_npz: str | None = None

    # Grid analysis (M3 expansion)
    tempo_curve_npz: str | None = None  # BPM at each beat
    section_boundary_strength: dict[int, float] | None = None  # per-section onset strength
    tempo_confident: bool | None = None  # False when tempo_stability_percent is too high to
    # trust tempo_bpm as a real, steady pulse (e.g. beatless ambient/drone material where the
    # beat tracker still returns SOME number). tempo_bpm/downbeats_s are kept as-is either way
    # (mirrors key_confidence: report the raw estimate, flag reliability separately) - callers
    # doing beatmatch/grid work should check this before trusting the tempo.

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["sections"] = [asdict(s) for s in self.sections]
        return d

    def to_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False))


def load_analysis(json_path: str | Path) -> AnalysisResult:
    from .phrase import PhraseBoundary, PhraseResult

    p = Path(json_path)
    d = json.loads(p.read_text())
    sections = [Section(**s) for s in d.pop("sections", [])]

    phrases_d = d.pop("phrases", None)
    phrases = None
    if phrases_d is not None:
        boundaries = [PhraseBoundary(**b) for b in phrases_d.get("boundaries", [])]
        phrases = PhraseResult(
            boundaries=boundaries,
            dominant_phrase_len_bars=phrases_d.get("dominant_phrase_len_bars", 8),
            beats_per_bar=phrases_d.get("beats_per_bar", 4),
            downbeats_s=phrases_d.get("downbeats_s", []),
        )

    return AnalysisResult(sections=sections, phrases=phrases, **d)


# --- helpers -------------------------------------------------------------------

def _estimate_key(y: np.ndarray, sr: int) -> tuple[str, float, str]:
    """Krumhansl-Schmuckler. Returns (key_name, confidence, alt_key_name)."""
    # chroma_cqt is robust to noise; average across the track.
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr, bins_per_octave=36)
    profile = chroma.mean(axis=1)
    profile = profile / (profile.sum() + 1e-12)

    scores = []
    for shift in range(12):
        rolled_maj = np.roll(_KS_MAJOR, shift)
        rolled_min = np.roll(_KS_MINOR, shift)
        corr_maj = float(np.corrcoef(profile, rolled_maj)[0, 1])
        corr_min = float(np.corrcoef(profile, rolled_min)[0, 1])
        scores.append((corr_maj, f"{_PITCH_NAMES[shift]}"))
        scores.append((corr_min, f"{_PITCH_NAMES[shift]}m"))
    scores.sort(key=lambda x: x[0], reverse=True)
    best_score, best = scores[0]
    _, alt = scores[1]
    # Map [-1, 1] correlation to a softmax-ish confidence over candidates.
    arr = np.array([s for s, _ in scores])
    arr = arr - arr.max()
    conf = float(np.exp(arr)[0] / np.exp(arr).sum())
    return best, conf, alt


def _estimate_downbeat_offset(y_low: np.ndarray, sr: int, beat_frames: np.ndarray,
                              beats_per_bar: int = 4) -> int:
    """Pick the beat offset (0..beats_per_bar-1) that maximizes low-band energy
    at the beats of that phase. Cheap, works well for 4/4 electronic music."""
    if len(beat_frames) < beats_per_bar * 2:
        return 0
    # RMS of low-band signal at each beat (small window).
    win = int(0.04 * sr)  # 40ms
    energies = np.zeros(len(beat_frames), dtype=np.float64)
    for i, bf in enumerate(beat_frames):
        center = int(bf)
        a = max(0, center - win // 2)
        b = min(len(y_low), center + win // 2)
        if b > a:
            energies[i] = float(np.sqrt(np.mean(y_low[a:b] ** 2)))
    best_off, best_score = 0, -1.0
    for off in range(beats_per_bar):
        score = energies[off::beats_per_bar].mean()
        if score > best_score:
            best_score, best_off = score, off
    return best_off


def _band_energies(y: np.ndarray, sr: int, hop_s: float = 0.05,
                   band_edges_hz: tuple[float, float] = (200.0, 2000.0)
                   ) -> dict[str, np.ndarray]:
    """STFT-based 3-band energy (low / mid / high) + overall RMS at hop_s."""
    hop_length = int(sr * hop_s)
    n_fft = max(2048, 2 ** int(np.ceil(np.log2(hop_length * 4))))
    S = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop_length))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    low_mask = freqs < band_edges_hz[0]
    mid_mask = (freqs >= band_edges_hz[0]) & (freqs < band_edges_hz[1])
    high_mask = freqs >= band_edges_hz[1]
    eps = 1e-9
    low = 20 * np.log10(np.sqrt((S[low_mask] ** 2).sum(axis=0)) + eps)
    mid = 20 * np.log10(np.sqrt((S[mid_mask] ** 2).sum(axis=0)) + eps)
    high = 20 * np.log10(np.sqrt((S[high_mask] ** 2).sum(axis=0)) + eps)
    rms = 20 * np.log10(np.sqrt((S ** 2).sum(axis=0)) + eps)
    return {"low_db": low.astype(np.float32),
            "mid_db": mid.astype(np.float32),
            "high_db": high.astype(np.float32),
            "rms_db": rms.astype(np.float32)}


def _loudness_ebu(y: np.ndarray, sr: int) -> tuple[float, np.ndarray]:
    """LUFS approximation via RMS (librosa). Returns (overall, timeseries at 0.4s hop)."""
    hop_s = 0.4
    hop_length = int(sr * hop_s)
    rms = librosa.feature.rms(y=y, hop_length=hop_length)[0]
    # LUFS ≈ -0.691 + 10*log10(RMS^2 + 1e-9) + reference_offset
    # Simplified: LUFS ≈ 20*log10(RMS) - 23  (approximate offset for 23 LUFS reference)
    loudness_ts = (20 * np.log10(rms + 1e-9) - 23).astype(np.float32)
    loudness_overall = float(np.mean(loudness_ts))
    return loudness_overall, loudness_ts


def _spectral_centroid_curve(y: np.ndarray, sr: int, hop_s: float = 0.05) -> tuple[float, np.ndarray]:
    """Spectral centroid (Hz). Returns (mean, timeseries)."""
    hop_length = int(sr * hop_s)
    S = np.abs(librosa.stft(y, hop_length=hop_length))
    freqs = librosa.fft_frequencies(sr=sr, n_fft=S.shape[0] * 2 - 2)
    centroid = librosa.feature.spectral_centroid(S=S, freq=freqs)[0].astype(np.float32)
    return float(np.mean(centroid)), centroid


def _detect_onsets(y: np.ndarray, sr: int) -> list[float]:
    """Onset times (seconds). Fast onset detection."""
    onset_frames = librosa.onset.onset_detect(y=y, sr=sr, units='time', backtrack=True)
    return onset_frames.tolist()



def _beat_strength_curve(y_low: np.ndarray, sr: int, beat_times: np.ndarray) -> np.ndarray:
    """Per-beat low-band energy. Window = 40ms around each beat."""
    win = int(0.04 * sr)
    strengths = []
    for bt in beat_times:
        center = int(bt * sr)
        a = max(0, center - win // 2)
        b = min(len(y_low), center + win // 2)
        if b > a:
            strengths.append(float(np.sqrt(np.mean(y_low[a:b] ** 2))))
        else:
            strengths.append(0.0)
    return np.array(strengths, dtype=np.float32)


def _hpss_percussive_ratio(y: np.ndarray, sr: int, hop_s: float = 0.05) -> tuple[float, np.ndarray]:
    """Harmonic vs Percussive Separation. Returns (mean ratio, timeseries)."""
    hop_length = int(sr * hop_s)
    S = np.abs(librosa.stft(y, hop_length=hop_length))
    S_h, S_p = librosa.decompose.hpss(S)
    ratio = S_p / (S_h + S_p + 1e-9)
    ratio_mean = float(np.mean(ratio))
    ratio_ts = np.mean(ratio, axis=0).astype(np.float32)
    return ratio_mean, ratio_ts


def _zero_crossing_rate(y: np.ndarray, sr: int, hop_s: float = 0.05) -> tuple[float, np.ndarray]:
    """Zero-crossing rate (texture roughness indicator). Returns (mean, timeseries)."""
    hop_length = int(sr * hop_s)
    zcr = librosa.feature.zero_crossing_rate(y, hop_length=hop_length)[0].astype(np.float32)
    return float(np.mean(zcr)), zcr


def _rms_envelope(y: np.ndarray, sr: int, hop_s: float = 0.05) -> np.ndarray:
    """RMS energy envelope (amplitude dynamics). Timeseries."""
    hop_length = int(sr * hop_s)
    rms = librosa.feature.rms(y=y, hop_length=hop_length)[0].astype(np.float32)
    return rms


def _tempo_curve(beat_times: np.ndarray) -> np.ndarray:
    """Tempo curve (BPM at each beat). Smoothed via median filter."""
    if len(beat_times) < 2:
        return np.array([], dtype=np.float32)
    intervals = np.diff(beat_times)
    bpms = 60.0 / intervals
    # Smooth via median filter (window=5) to reduce jitter
    from scipy.signal import medfilt
    smoothed = medfilt(bpms, kernel_size=5)
    return smoothed.astype(np.float32)


def _section_boundary_strength(y_low: np.ndarray, sr: int, sections: list[Section]) -> dict[int, float]:
    """Onset density at each section boundary. Higher = sharper cut."""
    # Compute local onset likelihood via RMS delta
    hop_s = 0.05
    hop_length = int(sr * hop_s)
    rms = librosa.feature.rms(y=y_low, hop_length=hop_length)[0]
    # Onset strength = derivative of RMS (sharpness)
    rms_delta = np.abs(np.diff(np.concatenate([[rms[0]], rms])))

    boundary_strength = {}
    for i, sec in enumerate(sections):
        boundary_frame = int(sec.end_s / hop_s)
        boundary_frame = min(boundary_frame, len(rms_delta) - 1)
        # Local max in a 1s window around boundary
        window_frames = int(1.0 / hop_s)
        start_frame = max(0, boundary_frame - window_frames // 2)
        end_frame = min(len(rms_delta), boundary_frame + window_frames // 2)
        if end_frame > start_frame:
            strength = float(np.mean(rms_delta[start_frame:end_frame]))
        else:
            strength = 0.0
        boundary_strength[i] = strength

    return boundary_strength


def _grid_compatibility(bpm1: float, bpm2: float, tolerance_percent: float = 5.0) -> dict:
    """Analyze grid compatibility between two BPMs.

    Returns:
      - ratio: bpm2 / bpm1
      - is_harmonic: whether ratio is close to small integer ratio
      - common_grid: suggested common beat grid (bars or sub-beats)
      - note: human-readable compatibility assessment
    """
    ratio = bpm2 / bpm1

    # Check against common ratios (2/3, 3/2, 4/3, etc.)
    common_ratios = [
        (2, 3, "2:3"),
        (3, 2, "3:2"),
        (3, 4, "3:4"),
        (4, 3, "4:3"),
        (1, 1, "1:1"),
        (5, 4, "5:4"),
        (4, 5, "4:5"),
    ]

    best_ratio = None
    min_error = tolerance_percent
    for num, den, label in common_ratios:
        expected = num / den
        error = abs(ratio - expected) / expected * 100.0
        if error < min_error:
            min_error = error
            best_ratio = (num, den, label)

    if best_ratio:
        num, den, label = best_ratio
        lcm_beats = num * den * 4  # 4-beat bars
        note = f"Grid-syncable: ratio ≈ {label} (error {min_error:.1f}%)"
        return {
            "ratio": ratio,
            "is_harmonic": True,
            "ratio_label": label,
            "common_grid_beats": lcm_beats,
            "common_grid_bars": lcm_beats // 4,
            "error_percent": min_error,
            "note": note,
        }
    else:
        note = f"Free-tempo: ratio {ratio:.3f} (no harmonic match within {tolerance_percent}%)"
        return {
            "ratio": ratio,
            "is_harmonic": False,
            "common_grid_beats": None,
            "common_grid_bars": None,
            "error_percent": min_error,
            "note": note,
        }


def _detect_sections(y: np.ndarray, sr: int, n_sections: int = 8) -> list[Section]:
    """Agglomerative segmentation on combined chroma + MFCC features.
    Returns sections labelled by a coarse energy-based heuristic."""
    hop_length = 1024
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr, hop_length=hop_length)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13, hop_length=hop_length)
    feats = np.vstack([chroma, mfcc])
    boundaries = librosa.segment.agglomerative(feats, k=n_sections)
    times = librosa.frames_to_time(boundaries, sr=sr, hop_length=hop_length)
    times = np.concatenate([[0.0], times, [len(y) / sr]])
    times = np.unique(np.clip(times, 0.0, len(y) / sr))

    # Per-section RMS for an energy-based label heuristic.
    rms = librosa.feature.rms(y=y, hop_length=hop_length).flatten()
    rms_t = librosa.frames_to_time(np.arange(len(rms)), sr=sr, hop_length=hop_length)

    sections: list[Section] = []
    for i in range(len(times) - 1):
        s, e = float(times[i]), float(times[i + 1])
        if e - s < 1.0:
            continue
        mask = (rms_t >= s) & (rms_t < e)
        section_rms = float(np.mean(rms[mask])) if np.any(mask) else 0.0
        sections.append(Section(start_s=s, end_s=e, kind="", label_idx=i,
                                # store RMS in `kind` field temporarily; replaced below
                                ))
        sections[-1].kind = f"_rms={section_rms:.6f}"

    if not sections:
        return sections

    # Heuristic labels: first = intro, last = outro, then label remaining by RMS rank.
    rms_vals = [float(s.kind.split("=")[1]) for s in sections]
    sorted_idx = np.argsort(rms_vals)  # ascending: quiet -> loud
    rank = {idx: r for r, idx in enumerate(sorted_idx)}

    n = len(sections)
    for i, sec in enumerate(sections):
        if i == 0:
            sec.kind = "intro"
        elif i == n - 1:
            sec.kind = "outro"
        else:
            r = rank[i]
            # bucket the rank into a 5-step scale across non-endpoints
            non_endpoints = n - 2
            if non_endpoints <= 0:
                bucket = 2
            else:
                bucket = int(np.floor((r / non_endpoints) * 5))
            bucket = max(0, min(4, bucket))
            # quiet → loud: breakdown / verse / build / drop / drop
            sec.kind = ["breakdown", "verse", "build", "drop", "drop"][bucket]

    return sections


# --- main entry ----------------------------------------------------------------

def analyze_track(path: str | Path, out_dir: str | Path,
                  *,
                  analysis_sr: int = 22050,
                  energy_hop_s: float = 0.05,
                  band_edges_hz: tuple[float, float] = (200.0, 2000.0),
                  n_sections: int = 8,
                  beats_per_bar: int = 4,
                  ) -> AnalysisResult:
    """Run the full M1 analysis. Writes JSON + NPZ to `out_dir`."""
    path = Path(path).expanduser().resolve()
    out_dir = Path(out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = path.stem

    # Original metadata for the JSON
    info = sf.info(str(path))
    sr_original = info.samplerate
    channels = info.channels
    duration_s = info.duration

    # Load mono @ 44100 Hz for Essentia (required sample rate).
    # Also keep a 22050 Hz copy for librosa-based steps (key, sections, energy).
    import essentia.standard as _es
    _loader = _es.MonoLoader(filename=str(path), sampleRate=44100)
    y_essentia = _loader()  # float32, 44100 Hz

    y, sr = librosa.load(str(path), sr=analysis_sr, mono=True, res_type="soxr_hq")

    # Beats & tempo — Essentia RhythmExtractor2013 (multifeature).
    # More accurate than librosa for electronic music; handles half-time correctly.
    _rhythm = _es.RhythmExtractor2013(method='multifeature')
    tempo_val, beat_times_essentia, _, _, _ = _rhythm(y_essentia)
    tempo_val = float(tempo_val)
    beat_times = np.array(beat_times_essentia, dtype=float)

    # Downbeat offset via low-band energy phase (uses 44100 Hz signal)
    from scipy.signal import butter, sosfilt
    sos = butter(4, 200.0 / (44100 / 2), btype="lowpass", output="sos")
    y_low = sosfilt(sos, y_essentia).astype(np.float32)
    beat_samples = (beat_times * 44100).astype(int)
    db_offset = _estimate_downbeat_offset(y_low, 44100, beat_samples, beats_per_bar=beats_per_bar)
    downbeats_s = beat_times[db_offset::beats_per_bar].tolist()

    # Key
    key, conf, alt = _estimate_key(y, sr)

    # Energy bands → NPZ
    bands = _band_energies(y, sr, hop_s=energy_hop_s, band_edges_hz=band_edges_hz)
    npz_path = out_dir / f"{stem}.npz"
    np.savez_compressed(npz_path, hop_s=energy_hop_s, **bands)

    # Sections
    sections = _detect_sections(y, sr, n_sections=n_sections)

    # Phrases
    phrases = detect_phrases(y, sr, downbeats_s)

    # Envelope
    envelope = estimate_envelope(y, sr, downbeats_s, band_edges_hz=band_edges_hz,
                                 frame_hop_s=energy_hop_s)
    env_npz_path = out_dir / f"{stem}_envelope.npz"
    envelope.to_npz(env_npz_path)

    # --- New M3 descriptors ---
    # Loudness (LUFS approximation via RMS)
    loudness_overall, loudness_ts = _loudness_ebu(y, sr)
    loudness_npz_path = out_dir / f"{stem}_loudness.npz"
    np.savez_compressed(loudness_npz_path, loudness_ts=loudness_ts, hop_s=0.4)

    # Spectral Centroid
    centroid_mean, centroid_ts = _spectral_centroid_curve(y, sr, hop_s=energy_hop_s)
    centroid_npz_path = out_dir / f"{stem}_centroid.npz"
    np.savez_compressed(centroid_npz_path, centroid_ts=centroid_ts, hop_s=energy_hop_s)

    # Onsets
    onsets = _detect_onsets(y, sr)

    # Tempo Stability
    tempo_stab = _tempo_stability(beat_times)

    # Tempo Curve (BPM at each beat)
    tempo_curve = _tempo_curve(beat_times)
    tempo_curve_path = out_dir / f"{stem}_tempo_curve.npz"
    np.savez_compressed(tempo_curve_path, tempo_curve=tempo_curve)

    # Section Boundary Strength
    section_boundary_str = _section_boundary_strength(y_low, 44100, sections)

    # Beat Strength Curve
    beat_strength = _beat_strength_curve(y_low, 44100, beat_times)
    beat_strength_path = out_dir / f"{stem}_beat_strength.npz"
    np.savez_compressed(beat_strength_path, beat_strength=beat_strength)

    # Harmonic vs Percussive
    hpss_mean, hpss_ts = _hpss_percussive_ratio(y, sr, hop_s=energy_hop_s)
    hpss_npz_path = out_dir / f"{stem}_hpss.npz"
    np.savez_compressed(hpss_npz_path, percussive_ratio=hpss_ts, hop_s=energy_hop_s)

    # Zero-Crossing Rate
    zcr_mean, zcr_ts = _zero_crossing_rate(y, sr, hop_s=energy_hop_s)
    zcr_npz_path = out_dir / f"{stem}_zcr.npz"
    np.savez_compressed(zcr_npz_path, zcr=zcr_ts, hop_s=energy_hop_s)

    # RMS Envelope
    rms_env = _rms_envelope(y, sr, hop_s=energy_hop_s)
    rms_npz_path = out_dir / f"{stem}_rms_env.npz"
    np.savez_compressed(rms_npz_path, rms_envelope=rms_env, hop_s=energy_hop_s)

    result = AnalysisResult(
        path=str(path),
        sr_original=int(sr_original),
        duration_s=float(duration_s),
        channels=int(channels),
        tempo_bpm=(tempo_val if tempo_stab < TEMPO_STABILITY_CONFIDENT_MAX_PERCENT else None),
        beats_s=beat_times.tolist(),
        downbeat_offset=int(db_offset),
        downbeats_s=downbeats_s,
        beats_per_bar=int(beats_per_bar),
        key=key,
        key_confidence=float(conf),
        key_alt=alt,
        sections=sections,
        energy_npz=str(npz_path.relative_to(out_dir.parent) if out_dir.parent in npz_path.parents else npz_path),
        energy_hop_s=float(energy_hop_s),
        energy_band_edges_hz=list(band_edges_hz),
        phrases=phrases,
        envelope_npz=str(env_npz_path),
        # M3 descriptors
        loudness_lufs_overall=loudness_overall,
        loudness_lufs_npz=str(loudness_npz_path.relative_to(out_dir.parent) if out_dir.parent in loudness_npz_path.parents else loudness_npz_path),
        spectral_centroid_mean=centroid_mean,
        spectral_centroid_npz=str(centroid_npz_path.relative_to(out_dir.parent) if out_dir.parent in centroid_npz_path.parents else centroid_npz_path),
        onsets_s=onsets,
        tempo_stability_percent=tempo_stab,
        beat_strength_curve_npz=str(beat_strength_path.relative_to(out_dir.parent) if out_dir.parent in beat_strength_path.parents else beat_strength_path),
        hpss_percussive_ratio_mean=hpss_mean,
        hpss_percussive_ratio_npz=str(hpss_npz_path.relative_to(out_dir.parent) if out_dir.parent in hpss_npz_path.parents else hpss_npz_path),
        zcr_mean=zcr_mean,
        zcr_npz=str(zcr_npz_path.relative_to(out_dir.parent) if out_dir.parent in zcr_npz_path.parents else zcr_npz_path),
        rms_envelope_npz=str(rms_npz_path.relative_to(out_dir.parent) if out_dir.parent in rms_npz_path.parents else rms_npz_path),
        # Grid analysis
        tempo_curve_npz=str(tempo_curve_path.relative_to(out_dir.parent) if out_dir.parent in tempo_curve_path.parents else tempo_curve_path),
        section_boundary_strength=section_boundary_str,
        tempo_confident=bool(tempo_stab < TEMPO_STABILITY_CONFIDENT_MAX_PERCENT),
    )

    json_path = out_dir / f"{stem}.json"
    result.to_json(json_path)
    return result
