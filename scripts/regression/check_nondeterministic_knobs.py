#!/usr/bin/env python3
"""Correctness checks for the knobs the golden master cannot cover.

    python scripts/regression/check_nondeterministic_knobs.py

`b_pitch_semitones` calls pyrubberband's pitch shifter directly: uncached, and
rubberband is nondeterministic run to run, so no exact-hash fixture can ever
include it — a `check` would fail every time for reasons that have nothing to do
with the code. Ignoring it entirely is worse: it would be the one knob nothing
guards.

So it gets a functional test instead. Rather than "did the bytes stay the same",
these assert the things that would actually be broken if the wiring rotted:
the output is the same length (placement is untouched), the audio really changed,
and the pitch moved by the ratio that was asked for. A synthesised tone is used
so the fundamental is unambiguous and the assertion is exact even though the
process behind it is not.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from dj_mix.rendering.moves import pitch_shift  # noqa: E402

SR = 44100
FAILURES: list[str] = []


def check(name: str, ok: bool, detail: str) -> None:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}: {detail}")
    if not ok:
        FAILURES.append(name)


def fundamental_hz(x: np.ndarray) -> float:
    """Strongest spectral peak of a mono-summed signal."""
    m = x.mean(axis=1) if x.ndim > 1 else x
    spec = np.abs(np.fft.rfft(m * np.hanning(len(m))))
    return float(np.fft.rfftfreq(len(m), 1.0 / SR)[int(np.argmax(spec))])


def tone(hz: float, dur_s: float = 2.0) -> np.ndarray:
    t = np.arange(int(dur_s * SR)) / SR
    y = 0.3 * np.sin(2 * np.pi * hz * t)
    return np.repeat(y[:, None], 2, axis=1).astype(np.float32)


def main() -> int:
    print("\nb_pitch_semitones (pitch_shift) — functional, not hash-based\n")
    src = tone(220.0)
    base_hz = fundamental_hz(src)

    for semis in (2.0, -3.0, 7.0):
        out = pitch_shift(src, SR, semis)
        got = fundamental_hz(out)
        want = base_hz * (2.0 ** (semis / 12.0))
        cents = 1200.0 * np.log2(got / want) if got > 0 else 9999.0

        check(f"{semis:+.0f} semitones: length preserved",
              len(out) == len(src), f"{len(src)} -> {len(out)} samples")
        check(f"{semis:+.0f} semitones: audio changed",
              not np.array_equal(out, src), "output differs from input")
        # 35 cents is loose enough for FFT bin resolution on a 2 s window plus
        # rubberband's own wobble, tight enough that a wrong ratio (or a silently
        # dropped shift) cannot pass.
        check(f"{semis:+.0f} semitones: pitch landed",
              abs(cents) < 35.0,
              f"{base_hz:.1f}Hz -> {got:.1f}Hz (wanted {want:.1f}Hz, off by {cents:+.0f} cents)")

    out0 = pitch_shift(src, SR, 0.0)
    check("0 semitones is a no-op",
          np.array_equal(out0, src),
          "returns the input untouched (skips rubberband entirely)")

    print()
    if FAILURES:
        print(f"FAILED: {', '.join(FAILURES)}")
        return 1
    print("all pitch checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
