"""Signal-level tests for the rendering DSP + gain-staging primitives.

These cover the audible foundation the rest of the system builds on: curve
shapes, band filters, crossfade gain, LUFS measurement, and the energy-arc
rider. Lightweight — numpy/scipy only, no torch/demucs/soundfile.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from dj_mix.rendering.defaults import ARC_MAX_BOOST_DB, ARC_MAX_CUT_DB, ARC_TARGET_DB, HEADROOM_DB
from dj_mix.rendering.dsp import (
    CurveShape,
    apply_gain_curve,
    biquad_filter,
    crossover_split,
    db_to_lin,
    lin_to_db,
    make_curve,
    overlay_at,
    silence,
)
from dj_mix.rendering.gain import (
    apply_headroom,
    energy_arc_curve,
    measure_integrated_lufs,
    normalize_gain_db,
)

SR = 22050


def tone(freq: float, dur: float = 1.0, amp: float = 0.5, stereo: bool = True) -> np.ndarray:
    t = np.arange(int(SR * dur)) / SR
    x = (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)
    return np.column_stack([x, x]) if stereo else x


def rms(y: np.ndarray) -> float:
    return float(np.sqrt(np.mean(y.astype(np.float64) ** 2)))


def peak(y: np.ndarray) -> float:
    return float(np.max(np.abs(y)))


class TestCurves:
    def test_endpoints_for_every_shape(self):
        for shape in CurveShape:
            c = make_curve(shape, 256, 1.0, 0.0)
            assert abs(c[0] - 1.0) < 1e-5, shape
            assert abs(c[-1] - 0.0) < 1e-5, shape
        print("✓ every curve shape honours its start/end endpoints")

    def test_linear_midpoint(self):
        c = make_curve(CurveShape.LINEAR, 101, 1.0, 0.0)
        assert abs(c[50] - 0.5) < 1e-4
        print("✓ linear curve midpoint is 0.5")

    def test_default_fade_is_monotonic(self):
        for shape in (CurveShape.LINEAR, CurveShape.EASE_IN, CurveShape.EASE_OUT,
                      CurveShape.EXPO_IN, CurveShape.EXPO_OUT):
            c = make_curve(shape, 256, 1.0, 0.0)
            assert np.all(np.diff(c) <= 1e-6), shape
        print("✓ 1→0 fade curves are monotonically non-increasing")

    def test_empty_length(self):
        assert make_curve(CurveShape.LINEAR, 0).size == 0
        print("✓ zero-length curve is empty")

    def test_linear_crossfade_pair_sums_to_unity(self):
        # The crossfade gain-staging property: a linear fade-out + fade-in pair
        # preserves level for a correlated source (no dip, no bump).
        n = 500
        fade_out = make_curve(CurveShape.LINEAR, n, 1.0, 0.0)
        fade_in = make_curve(CurveShape.LINEAR, n, 0.0, 1.0)
        assert np.allclose(fade_out + fade_in, 1.0, atol=1e-5)
        print("✓ linear fade-out + fade-in sums to unity gain")


class TestGainCurveApply:
    def test_unity_curve_is_identity(self):
        y = tone(440)
        out = apply_gain_curve(y, np.ones(len(y), dtype=np.float32))
        assert np.allclose(out, y)
        print("✓ ones gain curve is identity (stereo)")

    def test_half_curve_halves_both_channels(self):
        y = tone(440)
        out = apply_gain_curve(y, np.full(len(y), 0.5, dtype=np.float32))
        assert np.allclose(out, y * 0.5)
        print("✓ 0.5 gain curve halves both stereo channels")


class TestFilters:
    def test_lowpass_passes_lows_blocks_highs(self):
        low = tone(80)
        high = tone(6000)
        lp_low = biquad_filter(low, SR, btype="lowpass", cutoff_hz=1000)
        lp_high = biquad_filter(high, SR, btype="lowpass", cutoff_hz=1000)
        assert rms(lp_low) > 0.8 * rms(low)     # low tone preserved
        assert rms(lp_high) < 0.2 * rms(high)    # high tone strongly attenuated
        print("✓ lowpass preserves lows, attenuates highs")

    def test_highpass_passes_highs_blocks_lows(self):
        low = tone(80)
        high = tone(6000)
        hp_low = biquad_filter(low, SR, btype="highpass", cutoff_hz=1000)
        hp_high = biquad_filter(high, SR, btype="highpass", cutoff_hz=1000)
        assert rms(hp_high) > 0.8 * rms(high)
        assert rms(hp_low) < 0.2 * rms(low)
        print("✓ highpass preserves highs, attenuates lows")

    def test_crossover_split_routes_energy_by_band(self):
        low_band, high_band = crossover_split(tone(80), SR, cutoff_hz=1000)
        assert rms(low_band) > 0.7 * rms(tone(80))   # 80 Hz lands in the low band
        assert rms(high_band) < 0.3 * rms(tone(80))  # almost nothing in the high band
        print("✓ crossover split routes a low tone into the low band")


class TestDbHelpers:
    def test_db_to_lin_known_values(self):
        assert abs(db_to_lin(0.0) - 1.0) < 1e-9
        assert abs(db_to_lin(-6.0) - 0.5012) < 1e-3
        assert abs(db_to_lin(HEADROOM_DB) - 0.7499) < 1e-3
        print("✓ db_to_lin matches known values")

    def test_db_roundtrip(self):
        for db in (-12.0, -3.0, 0.0, 2.5):
            assert abs(lin_to_db(db_to_lin(db)) - db) < 1e-6
        print("✓ dB ↔ linear round-trips")


class TestOverlay:
    def test_overlay_adds_at_offset(self):
        host = silence(100, 2)
        addend = np.ones((10, 2), dtype=np.float32)
        overlay_at(host, addend, offset=5, gain_db=0.0)
        assert np.allclose(host[5:15], 1.0)
        assert np.allclose(host[:5], 0.0) and np.allclose(host[15:], 0.0)
        print("✓ overlay_at adds the addend at the given offset")

    def test_overlay_negative_offset_trims_head(self):
        host = silence(20, 2)
        addend = np.ones((10, 2), dtype=np.float32)
        overlay_at(host, addend, offset=-4)  # first 4 samples fall before t=0
        assert np.allclose(host[:6], 1.0)
        assert np.allclose(host[6:], 0.0)
        print("✓ overlay_at trims the head for a negative offset")

    def test_overlay_gain_applied(self):
        host = silence(20, 2)
        overlay_at(host, np.ones((5, 2), dtype=np.float32), offset=0, gain_db=-6.0)
        assert np.allclose(host[:5], db_to_lin(-6.0), atol=1e-4)
        print("✓ overlay_at applies gain_db to the addend")


class TestSilence:
    def test_shapes_and_dtype(self):
        s = silence(50, 2)
        assert s.shape == (50, 2) and s.dtype == np.float32 and not s.any()
        assert silence(50, 1).shape == (50,)
        print("✓ silence returns zeroed arrays of the right shape/dtype")


class TestLoudness:
    def test_louder_signal_measures_higher(self):
        assert measure_integrated_lufs(tone(440, amp=0.5), SR) > \
               measure_integrated_lufs(tone(440, amp=0.05), SR)
        print("✓ a louder signal measures a higher LUFS")

    def test_doubling_amplitude_adds_6db(self):
        y = tone(440, amp=0.3)
        delta = measure_integrated_lufs(y * 2.0, SR) - measure_integrated_lufs(y, SR)
        assert abs(delta - 6.02) < 0.3
        print("✓ doubling amplitude raises LUFS by ~6 dB")

    def test_normalize_gain_round_trip(self):
        y = tone(440, amp=0.2)
        g_db = normalize_gain_db(y, SR, target_lufs=-14.0)
        normalised = y * db_to_lin(g_db)
        assert abs(measure_integrated_lufs(normalised, SR) - (-14.0)) < 0.5
        print("✓ applying normalize_gain_db hits the LUFS target")

    def test_apply_headroom_is_pure_scalar(self):
        y = tone(440, amp=0.8)
        out = apply_headroom(y, headroom_db=-6.0)
        assert abs(peak(out) - peak(y) * db_to_lin(-6.0)) < 1e-4
        print("✓ apply_headroom scales the whole signal by a fixed gain")


class TestEnergyArc:
    def test_empty_bars_returns_unity(self):
        curve = energy_arc_curve([], [], total_samples=1000, sr=SR)
        assert curve.shape == (1000,) and np.allclose(curve, 1.0)
        print("✓ energy arc with no bar data is unity gain")

    def test_boost_cut_bounded_and_directional(self):
        total = SR * 3
        bars = [ARC_TARGET_DB - 30, ARC_TARGET_DB, ARC_TARGET_DB + 30]  # quiet, on-target, loud
        times = [0.0, 1.0, 2.0]
        curve = energy_arc_curve(bars, times, total_samples=total, sr=SR, smoothing_bars=0)
        assert curve.shape == (total,)
        # Bounded by the configured clamp.
        assert curve.max() <= db_to_lin(ARC_MAX_BOOST_DB) + 1e-3
        assert curve.min() >= db_to_lin(-ARC_MAX_CUT_DB) - 1e-3
        # Directional: quiet bar boosted (>1), loud bar cut (<1).
        assert curve[0] > 1.0
        assert curve[-1] < 1.0
        print("✓ energy arc boosts quiet bars, cuts loud bars, within bounds")
