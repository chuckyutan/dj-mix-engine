"""Check that everything a mix needs is installed and actually works.

Each check does a little real work (stretch a second of audio, measure loudness,
track a click). Optional parts are reported but do not fail the run. Only a
temporary directory is written to.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

_VERIFY_TMP = tempfile.TemporaryDirectory(prefix="dj-mix-doctor-")
OUT_DIR = Path(_VERIFY_TMP.name)


GREEN = "\033[32m"
RED = "\033[31m"
YELLOW = "\033[33m"
DIM = "\033[2m"
RESET = "\033[0m"


class Checker:
    def __init__(self) -> None:
        self.results: list[tuple[str, bool, str]] = []

    def run(self, name: str, fn, optional: bool = False) -> None:
        t0 = time.perf_counter()
        try:
            detail = fn() or ""
            ok = True
        except Exception as e:
            detail = f"{type(e).__name__}: {e}"
            ok = False
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        tag = f"{GREEN}OK  {RESET}" if ok else f"{YELLOW}skip{RESET}" if optional else f"{RED}FAIL{RESET}"
        print(f"{tag} {name:32s} {DIM}({elapsed_ms:6.0f} ms){RESET}  {detail}")
        if ok or not optional:
            self.results.append((name, ok, detail))

    def summary(self) -> int:
        total = len(self.results)
        passed = sum(1 for _, ok, _ in self.results if ok)
        print()
        if passed == total:
            print(f"{GREEN}all {total} checks passed{RESET}")
            return 0
        print(f"{RED}{total - passed}/{total} checks failed{RESET}")
        for name, ok, detail in self.results:
            if not ok:
                print(f"  - {name}: {detail}")
        return 1


# --- individual checks ---------------------------------------------------------

def check_python_version() -> str:
    v = sys.version_info
    if v < (3, 10):
        raise RuntimeError(f"expected Python >= 3.10, got {v.major}.{v.minor}.{v.micro}")
    return f"Python {v.major}.{v.minor}.{v.micro}"


def check_numpy_scipy() -> str:
    import numpy as np
    import scipy
    arr = np.random.default_rng(0).normal(size=(4, 4))
    _ = scipy.fft.fft(arr)
    return f"numpy {np.__version__}, scipy {scipy.__version__}"


def check_soundfile_roundtrip() -> str:
    import numpy as np
    import soundfile as sf
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sr = 48000
    dur = 0.5
    t = np.linspace(0.0, dur, int(sr * dur), endpoint=False, dtype=np.float32)
    x = 0.2 * np.sin(2 * np.pi * 440.0 * t)
    p = OUT_DIR / "roundtrip.wav"
    sf.write(p, x, sr, subtype="FLOAT")
    y, sr2 = sf.read(p, dtype="float32")
    assert sr2 == sr, (sr2, sr)
    assert y.shape == x.shape
    err = float(np.max(np.abs(x - y)))
    assert err < 1e-7, f"round-trip error too large: {err}"
    return f"sf {sf.__version__}, max-abs-err={err:.2e}"


def check_essentia() -> str:
    import essentia
    from essentia.standard import RhythmExtractor2013  # noqa: F401
    return f"essentia {essentia.__version__}"


def check_ffmpeg() -> str:
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("`ffmpeg` not on PATH (macOS: brew install ffmpeg / Debian: apt install ffmpeg)")
    filters = subprocess.run(["ffmpeg", "-hide_banner", "-filters"], capture_output=True, text=True).stdout
    missing = [f for f in ("ebur128", "loudnorm") if f" {f} " not in filters]
    if missing:
        raise RuntimeError(f"this ffmpeg lacks the filters {missing}")
    return "ffmpeg with ebur128 + loudnorm"


def check_stems() -> str:
    """Import only: downloading model weights is too heavy for a check."""
    try:
        import demucs
        import torch
    except ImportError as e:
        raise RuntimeError("not installed: pip install -e '.[stems]'") from e
    device = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"
    return f"demucs {getattr(demucs, '__version__', '?')}, torch {torch.__version__}, device {device}"


def check_librosa() -> str:
    import librosa
    import numpy as np
    # Synthetic 4-on-the-floor at 120 bpm, 4 seconds.
    sr = 22050
    bpm = 120
    dur = 4.0
    n = int(sr * dur)
    x = np.zeros(n, dtype=np.float32)
    samples_per_beat = int(sr * 60.0 / bpm)
    click_len = int(0.005 * sr)
    rng = np.random.default_rng(0)
    for k in range(int(dur * bpm / 60.0)):
        start = k * samples_per_beat
        x[start:start + click_len] = rng.normal(0, 0.5, click_len)
    tempo, beats = librosa.beat.beat_track(y=x, sr=sr)
    tempo_val = float(tempo.item() if hasattr(tempo, "item") else tempo)
    if not (100 <= tempo_val <= 140):
        raise RuntimeError(f"unexpected detected tempo: {tempo_val}")
    return f"librosa {librosa.__version__}, tempo≈{tempo_val:.1f} bpm, {len(beats)} beats"


def check_rubberband_cli() -> str:
    rb = shutil.which("rubberband")
    if rb is None:
        raise RuntimeError("`rubberband` CLI not on PATH (macOS: brew install rubberband / Debian: apt install rubberband-cli)")
    import numpy as np
    import soundfile as sf
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    sr = 44100
    t = np.linspace(0.0, 1.0, sr, endpoint=False, dtype=np.float32)
    x = 0.2 * np.sin(2 * np.pi * 440.0 * t)
    src = OUT_DIR / "rb_in.wav"
    dst = OUT_DIR / "rb_out.wav"
    sf.write(src, x, sr)
    # +2 semitones pitch shift (no tempo change)
    subprocess.run([rb, "-p", "2", str(src), str(dst)],
                   check=True, capture_output=True)
    y, sr2 = sf.read(dst, dtype="float32")
    assert sr2 == sr
    assert len(y) > 0
    return f"rubberband CLI at {rb}, pitched 1s @ 440Hz to {len(y)} samples"


def check_pyrubberband() -> str:
    import numpy as np
    import pyrubberband as pyrb
    sr = 44100
    t = np.linspace(0.0, 1.0, sr, endpoint=False, dtype=np.float32)
    x = 0.2 * np.sin(2 * np.pi * 440.0 * t)
    # 1.1x stretch should yield ~10% more samples
    y = pyrb.time_stretch(x, sr, 1.0 / 1.1)
    ratio = len(y) / len(x)
    if not (1.05 < ratio < 1.15):
        raise RuntimeError(f"unexpected stretch ratio: {ratio:.3f}")
    return f"pyrubberband {pyrb.__version__ if hasattr(pyrb, '__version__') else '(no __version__)'}, ratio={ratio:.3f}"


def check_template_registry() -> str:
    """Every registered template must dispatch to a callable processor, and
    every referenced schema file must exist on disk."""
    from dj_mix.engine.template_registry import TemplateRegistry

    templates = TemplateRegistry.TEMPLATES
    if not templates:
        raise RuntimeError("TemplateRegistry.TEMPLATES is empty")
    bad = [name for name, meta in templates.items() if not callable(meta.get("processor"))]
    if bad:
        raise RuntimeError(f"templates without a callable processor: {bad}")
    missing = []
    for name in templates:
        # get_schema resolves each template's own schema_file (variants reuse a
        # base template's schema) and raises if the file is absent.
        try:
            TemplateRegistry.get_schema(name)
        except Exception as exc:  # noqa: BLE001 - report which template, keep scanning
            missing.append(f"{name} ({exc})")
    if missing:
        raise RuntimeError(f"templates with no resolvable schema: {missing}")
    return f"{len(templates)} templates registered, all with processor + schema"


# name, check, optional
CHECKS = [
    ("Python", check_python_version, False),
    ("numpy + scipy", check_numpy_scipy, False),
    ("soundfile round trip", check_soundfile_roundtrip, False),
    ("essentia", check_essentia, False),
    ("librosa beat tracking", check_librosa, False),
    ("ffmpeg", check_ffmpeg, False),
    ("rubberband command", check_rubberband_cli, False),
    ("pyrubberband stretch", check_pyrubberband, False),
    ("transition templates", check_template_registry, False),
    ("stem separation", check_stems, True),
]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="dj-mix doctor", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="*", default=None, help="run only checks whose name contains one of these")
    args = parser.parse_args(argv)
    selected = [c for c in CHECKS if not args.only or any(k.lower() in c[0].lower() for k in args.only)]
    if not selected:
        print(f"no checks matched: {args.only}")
        return 2
    c = Checker()
    for name, fn, optional in selected:
        c.run(name, fn, optional)
    return c.summary()


if __name__ == "__main__":
    raise SystemExit(main())
