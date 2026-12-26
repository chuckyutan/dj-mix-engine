"""Demucs stem separation with on-disk cache.

We use the lower-level `apply_model` (not demucs.api, which doesn't exist in 4.0.1).
htdemucs_ft is a bag of 4 models — best quality, ~4× slower than single htdemucs.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf
import soxr
import torch

_MODEL_CACHE: dict[str, object] = {}


def best_device() -> str:
    """The fastest device PyTorch can use here."""
    if torch.backends.mps.is_available():
        return "mps"
    return "cuda" if torch.cuda.is_available() else "cpu"


def get_demucs_model(name: str = "htdemucs_ft", device: str | None = None):
    """Memoized model loader. First call triggers weight download."""
    from demucs.pretrained import get_model
    device = device or best_device()
    key = f"{name}:{device}"
    if key not in _MODEL_CACHE:
        m = get_model(name)
        m.to(device)
        m.eval()
        _MODEL_CACHE[key] = m
    return _MODEL_CACHE[key]


def _cache_dir(out_dir: Path, audio_path: Path, model_name: str) -> Path:
    return out_dir / f"{audio_path.stem}__{model_name}"


def load_cached_stems(audio_path: str | Path, out_dir: str | Path,
                      *, model_name: str = "htdemucs_ft"
                      ) -> tuple[dict[str, np.ndarray], int] | None:
    """Load stems from disk if present; otherwise None."""
    audio_path = Path(audio_path).expanduser().resolve()
    out_dir = Path(out_dir).expanduser().resolve()
    stems_dir = _cache_dir(out_dir, audio_path, model_name)
    if not stems_dir.exists():
        return None
    stems = {}
    sr = None
    for name in ("drums", "bass", "other", "vocals"):
        p = stems_dir / f"{name}.wav"
        if not p.exists():
            return None
        data, src_sr = sf.read(str(p), dtype="float32", always_2d=True)
        stems[name] = data.astype(np.float32)
        sr = int(src_sr)
    return stems, sr


def separate_stems(
    audio_path: str | Path,
    out_dir: str | Path,
    *,
    model_name: str = "htdemucs_ft",
    device: str | None = None,
    shifts: int = 1,
    overlap: float = 0.25,
    cache: bool = True,
) -> tuple[dict[str, np.ndarray], int]:
    """Separate `audio_path` into stems, caching as 24-bit WAV.

    Returns:
        ({stem_name: (samples, 2) float32}, sr) where sr = model.samplerate (44100).
    """
    audio_path = Path(audio_path).expanduser().resolve()
    out_dir = Path(out_dir).expanduser().resolve()
    stems_dir = _cache_dir(out_dir, audio_path, model_name)
    stems_dir.mkdir(parents=True, exist_ok=True)

    if cache:
        cached = load_cached_stems(audio_path, out_dir, model_name=model_name)
        if cached is not None:
            return cached

    from demucs.apply import apply_model
    device = device or best_device()
    model = get_demucs_model(model_name, device=device)
    model_sr = model.samplerate

    # Load audio via soundfile (avoids torchaudio's torchcodec dependency).
    data, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)  # (samples, ch)
    if data.shape[1] == 1:
        data = np.repeat(data, 2, axis=1)
    elif data.shape[1] > 2:
        data = data[:, :2]
    if sr != model_sr:
        data = soxr.resample(data, sr, model_sr, quality="HQ").astype(np.float32)
    # Demucs expects (channels, samples) torch float32.
    audio = torch.from_numpy(data.T.copy()).float()

    # Demucs expects normalized input (mean / std of the *reference* channel).
    ref = audio.mean(0)
    mean = ref.mean()
    std = ref.std() + 1e-8
    audio_norm = (audio - mean) / std
    audio_norm = audio_norm.to(device)

    with torch.no_grad():
        sources = apply_model(
            model, audio_norm[None],
            shifts=shifts, split=True, overlap=overlap,
            device=device, progress=True,
        )

    sources = sources * std.to(device) + mean.to(device)
    sources = sources[0].cpu()  # (sources, channels, samples)

    out_stems: dict[str, np.ndarray] = {}
    for i, name in enumerate(model.sources):
        arr = sources[i].numpy().T.astype(np.float32)  # (samples, channels)
        sf.write(str(stems_dir / f"{name}.wav"), arr, model_sr, subtype="PCM_24")
        out_stems[name] = arr

    return out_stems, model_sr
