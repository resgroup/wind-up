"""Tests for the analytic Hill of Towie Cp surface and Cp-space physics core."""

from __future__ import annotations

import numpy as np
import pytest

from benchmarking.synthetic.cp_core import (
    HOT_CP_MODEL,
    CpCore,
    cp_surface,
    power_from_cp_change,
    power_minimum_after,
    region2_fraction,
    rpm_from_power,
    rpm_from_power_change,
)


def test_cp_peaks_at_optimal_tsr_and_pitch() -> None:
    """At optimal TSR and pitch the surface returns Cp_max."""
    cp = cp_surface(tsr=HOT_CP_MODEL.opt_tsr, pitch=HOT_CP_MODEL.opt_pitch, params=HOT_CP_MODEL)
    assert cp == HOT_CP_MODEL.cp_max


def test_cp_off_optimal_pitch_matches_hand_calculation() -> None:
    """At optimal TSR the TSR factor is exactly 1, so Cp = cp_max * (1 - pitch_scale * opt_pitch^2)."""
    cp = cp_surface(tsr=HOT_CP_MODEL.opt_tsr, pitch=0.0, params=HOT_CP_MODEL)
    expected = HOT_CP_MODEL.cp_max * (1.0 - HOT_CP_MODEL.pitch_scale * HOT_CP_MODEL.opt_pitch**2)
    assert cp == pytest.approx(expected)


def test_cp_surface_is_vectorised() -> None:
    """Array inputs return an array of the per-element scalar Cp values."""
    cp = cp_surface(tsr=[7.0, 8.0], pitch=[-1.0, 0.0], params=HOT_CP_MODEL)
    assert cp.shape == (2,)
    expected = [
        float(cp_surface(tsr=7.0, pitch=-1.0, params=HOT_CP_MODEL)),
        float(cp_surface(tsr=8.0, pitch=0.0, params=HOT_CP_MODEL)),
    ]
    np.testing.assert_allclose(cp, expected)


def test_cp_clamps_to_zero_far_from_peak() -> None:
    """Far from the optimal TSR the quadratic falloff is clamped to zero, never negative."""
    cp = cp_surface(tsr=20.0, pitch=HOT_CP_MODEL.opt_pitch, params=HOT_CP_MODEL)
    assert cp == 0.0


def test_region2_fraction_is_quarter_at_sigmoid_midpoint() -> None:
    """At the sigmoid midpoint (2000 kW) the squared sigmoid is exactly 0.25."""
    assert region2_fraction(2000.0) == pytest.approx(0.25)


def test_region2_fraction_near_one_deep_in_region2() -> None:
    """Deep in region 2 (low power) almost all of the period is region 2."""
    assert region2_fraction(500.0) > 0.99


def test_region2_fraction_tails_off_near_rated() -> None:
    """Approaching rated power (2300 kW) the region-2 fraction tails toward zero."""
    assert region2_fraction(2300.0) < 0.01


def test_region2_fraction_decreases_monotonically_with_power() -> None:
    """The region-2 fraction is monotonically non-increasing in power."""
    powers = np.arange(0.0, 2400.0, 50.0)
    fractions = region2_fraction(powers)
    assert np.all(np.diff(fractions) <= 0.0)


def test_power_from_cp_change_applies_region2_weighted_ratio() -> None:
    """At 2000 kW (region-2 fraction 0.25) a +10% Cp gives +2.5% power: 2000 -> 2050."""
    new = power_from_cp_change(2000.0, cp_ratio=1.10, rated_power_kw=2300.0)
    assert new == pytest.approx(2050.0)


def test_power_from_cp_change_clips_at_rated() -> None:
    """A large Cp ratio below the near-rated band cannot push power above the rated clip."""
    new = power_from_cp_change(2200.0, cp_ratio=5.0, rated_power_kw=2300.0)
    assert new == pytest.approx(2300.0)


def test_power_from_cp_change_leaves_near_rated_power_unchanged() -> None:
    """A virtually-pure-rated record is untouched by a Cp change (positive or negative)."""
    assert power_from_cp_change(2295.0, cp_ratio=1.03, rated_power_kw=2300.0) == pytest.approx(2295.0)
    assert power_from_cp_change(2295.0, cp_ratio=0.97, rated_power_kw=2300.0) == pytest.approx(2295.0)


def test_power_from_cp_change_reduces_power_for_negative_delta() -> None:
    """A Cp ratio below 1 reduces power roughly proportionally deep in region 2."""
    new = power_from_cp_change(800.0, cp_ratio=0.90, rated_power_kw=2300.0)
    assert new == pytest.approx(800.0 * 0.90, rel=1e-3)


def test_power_from_cp_change_leaves_negative_power_unchanged() -> None:
    """A non-producing (negative power) record is untouched by a positive Cp change."""
    new = power_from_cp_change(-5.0, cp_ratio=1.03, rated_power_kw=2300.0)
    assert new == pytest.approx(-5.0)


def test_power_from_cp_change_leaves_negative_power_unchanged_for_negative_delta() -> None:
    """A degraded-blades (negative) Cp change is still a no-op on non-producing records."""
    new = power_from_cp_change(-5.0, cp_ratio=0.90, rated_power_kw=2300.0)
    assert new == pytest.approx(-5.0)


def test_power_from_cp_change_leaves_zero_power_unchanged() -> None:
    """A zero-power record is left at zero by a Cp change."""
    new = power_from_cp_change(0.0, cp_ratio=1.10, rated_power_kw=2300.0)
    assert new == pytest.approx(0.0)


def test_power_from_cp_change_is_vectorised() -> None:
    """Array inputs return an array of modified powers; non-producing rows are untouched."""
    new = power_from_cp_change(np.array([-5.0, 0.0, 2000.0]), cp_ratio=1.10, rated_power_kw=2300.0)
    assert new.shape == (3,)
    assert new[0] == pytest.approx(-5.0)
    assert new[1] == pytest.approx(0.0)
    assert new[2] == pytest.approx(2050.0)


def test_rpm_from_power_matches_curve_anchor() -> None:
    """The ported rpm-vs-power curve passes through its known knot (1000 kW -> 1392 rpm)."""
    assert rpm_from_power(1000.0) == pytest.approx(1392.0)


def test_rpm_unchanged_when_power_unchanged() -> None:
    """If power does not change, rpm is unchanged."""
    new_rpm = rpm_from_power_change(baseline_rpm=1392.0, baseline_power_kw=1000.0, new_power_kw=1000.0)
    assert new_rpm == pytest.approx(1392.0)


def test_rpm_increases_with_power() -> None:
    """Higher power scales rpm up by the curve ratio."""
    new_rpm = rpm_from_power_change(baseline_rpm=1392.0, baseline_power_kw=1000.0, new_power_kw=1100.0)
    assert new_rpm == pytest.approx(rpm_from_power(1100.0))
    assert new_rpm > 1392.0


def test_rpm_unchanged_when_new_power_not_positive() -> None:
    """A non-positive new power leaves rpm at its baseline value."""
    new_rpm = rpm_from_power_change(baseline_rpm=1392.0, baseline_power_kw=1000.0, new_power_kw=0.0)
    assert new_rpm == pytest.approx(1392.0)


def test_cpcore_defaults_to_hot_model() -> None:
    """A default CpCore uses the HoT Cp model and 2300 kW rated power."""
    core = CpCore()
    assert core.cp_params == HOT_CP_MODEL
    assert core.rated_power_kw == pytest.approx(2300.0)


def test_cpcore_apply_cp_ratio_uses_its_rated_power() -> None:
    """CpCore.apply_cp_ratio clips at the core's configured rated power."""
    core = CpCore(rated_power_kw=2300.0)
    assert core.apply_cp_ratio(2000.0, cp_ratio=1.10) == pytest.approx(2050.0)
    assert core.apply_cp_ratio(2200.0, cp_ratio=5.0) == pytest.approx(2300.0)


def test_cpcore_rpm_after_tracks_power() -> None:
    """CpCore.rpm_after scales rpm by the operating-curve ratio."""
    core = CpCore()
    new_rpm = core.rpm_after(baseline_rpm=1392.0, baseline_power_kw=1000.0, new_power_kw=1100.0)
    assert new_rpm == pytest.approx(rpm_from_power(1100.0))


def test_a_power_limit_shifts_the_region2_taper_to_the_limit() -> None:
    """At 1700 kW under a 2000 kW limit the record responds as one at 2000 kW under rated."""
    limited = power_from_cp_change(1700.0, cp_ratio=1.10, rated_power_kw=2300.0, power_limit_kw=2000.0)
    assert limited == pytest.approx(1700.0 * (1 + 0.25 * 0.10))


def test_a_power_limit_clips_and_freezes_records_at_it() -> None:
    assert power_from_cp_change(1900.0, cp_ratio=5.0, rated_power_kw=2300.0, power_limit_kw=2000.0) == pytest.approx(
        2000.0
    )
    assert power_from_cp_change(1995.0, cp_ratio=1.03, rated_power_kw=2300.0, power_limit_kw=2000.0) == 1995.0


def test_an_unknown_or_above_rated_power_limit_is_rated() -> None:
    power = np.array([800.0, 2000.0])
    plain = power_from_cp_change(power, cp_ratio=1.10, rated_power_kw=2300.0)
    for limit in (np.nan, 2500.0):
        assert power_from_cp_change(power, cp_ratio=1.10, rated_power_kw=2300.0, power_limit_kw=limit) == (
            pytest.approx(plain)
        )


@pytest.mark.parametrize("rated", [2050.0, 3450.0])
def test_a_turbine_of_another_rating_fades_at_the_same_fraction_of_rated_power(rated: float) -> None:
    fractions = np.array([0.3, 0.7, 2000.0 / 2300.0, 0.95])
    np.testing.assert_allclose(
        region2_fraction(fractions * rated, rated_power_kw=rated), region2_fraction(fractions * 2300.0)
    )
    relative_gain = power_from_cp_change(fractions * rated, cp_ratio=1.05, rated_power_kw=rated) / (fractions * rated)
    reference_gain = power_from_cp_change(fractions * 2300.0, cp_ratio=1.05, rated_power_kw=2300.0) / (
        fractions * 2300.0
    )
    np.testing.assert_allclose(relative_gain, reference_gain)


def test_rpm_tracks_power_at_the_same_fraction_of_rated_power() -> None:
    other = rpm_from_power_change(
        baseline_rpm=1400.0, baseline_power_kw=0.5 * 2050.0, new_power_kw=0.55 * 2050.0, rated_power_kw=2050.0
    )
    reference = rpm_from_power_change(baseline_rpm=1400.0, baseline_power_kw=0.5 * 2300.0, new_power_kw=0.55 * 2300.0)
    assert float(other) == pytest.approx(float(reference))


def test_a_record_with_a_missing_cp_ratio_keeps_its_power() -> None:
    new = power_from_cp_change([1000.0, 1000.0], cp_ratio=[np.nan, 1.1], rated_power_kw=2300.0)
    assert new[0] == 1000.0
    assert new[1] > 1000.0


def test_the_power_minimum_moves_with_the_mean_unless_it_is_not_positive() -> None:
    minimum = power_minimum_after(
        np.array([800.0, -5.0, 0.0, 100.0]),
        baseline_power_kw=np.array([1000.0, 1000.0, 1000.0, 0.0]),
        new_power_kw=np.array([1100.0, 1100.0, 1100.0, 0.0]),
    )
    np.testing.assert_allclose(minimum, [880.0, -5.0, 0.0, 100.0])
