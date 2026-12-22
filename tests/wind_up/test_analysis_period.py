"""Tests for choosing each test turbine's analysis span and power references."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from tests.wind_up.layouts import line_layout, scatter_layout
from wind_up.analysis_period import MONTH, AnalysisPlan, PlanSettings, plan_analysis
from wind_up.layout import Layout

ROTOR_D = 100.0


def utc(text: str) -> pd.Timestamp:
    return pd.Timestamp(text, tz="UTC")


def line(n: int, *, spacing_d: float = 3.0) -> Layout:
    """T0..T{n-1} on a line, T0 at the west end, ``spacing_d`` rotor diameters apart."""
    return Layout.from_frame(line_layout([i * spacing_d * ROTOR_D for i in range(n)], rotor_diameter_m=ROTOR_D))


EXTENT = (utc("2017-01-01"), utc("2022-01-01"))
TEST_CHANGEOVER = (utc("2020-01-01"), utc("2020-01-08"))


def validity(
    extents: dict[str, tuple[pd.Timestamp, pd.Timestamp]],
    *,
    exclusions: list | None = None,
    record: tuple[pd.Timestamp, pd.Timestamp] = EXTENT,
) -> pd.DataFrame:
    """Hourly validity over ``record``: each turbine valid in its extent, outside its own or farm-wide exclusions."""
    index = pd.date_range(*record, freq="1h", inclusive="left")
    valid = pd.DataFrame(
        {name: (index >= first) & (index < end) for name, (first, end) in extents.items()}, index=index
    )
    for who, start, end in exclusions or []:
        inside = (index >= start) & (index < end)
        for name in valid.columns if who is None else [who]:
            valid[name] &= ~inside
    return valid


def plan(
    layout: Layout,
    *,
    change_windows: dict | None = None,
    extents: dict | None = None,
    exclusions: list | None = None,
    **overrides: object,
) -> AnalysisPlan:
    """Plan T0, changed over ``TEST_CHANGEOVER``, with every other turbine a candidate and valid over ``EXTENT``."""
    names = [str(n) for n in layout.frame["name"]]
    fields: dict[str, object] = {
        "turbine": "T0",
        "change_windows": {"T0": [TEST_CHANGEOVER], **(change_windows or {})},
        "valid": validity(extents if extents is not None else dict.fromkeys(names, EXTENT), exclusions=exclusions),
        "candidates": [n for n in names if n != "T0"],
    }
    fields.update(overrides)
    return plan_analysis(layout, **fields)  # type: ignore[arg-type]


class TestTheSpan:
    def test_with_no_other_change_windows_both_sides_reach_their_caps(self) -> None:
        p = plan(line(6))
        assert p.start == TEST_CHANGEOVER[0] - 24 * MONTH
        assert p.end == TEST_CHANGEOVER[1] + 12 * MONTH
        assert p.pre == 24 * MONTH
        assert p.post == 12 * MONTH
        assert p.pool_rule_met
        assert p.pool_rule_reason == ""

    def test_the_span_ends_before_the_nearest_references_change_window(self) -> None:
        # a longer post would lose T1, the nearest, and with it the pool rule
        p = plan(line(6), change_windows={"T1": [(utc("2020-06-01"), utc("2020-06-05"))]})
        assert p.end == utc("2020-06-01")
        assert p.power_references[0] == "T1"

    def test_the_span_starts_after_the_nearest_references_change_window(self) -> None:
        p = plan(line(6), change_windows={"T1": [(utc("2018-11-01"), utc("2018-12-01"))]})
        assert p.start == utc("2018-12-01")
        assert p.end == TEST_CHANGEOVER[1] + 12 * MONTH

    def test_a_longer_short_side_wins_over_a_nearer_reference(self) -> None:
        # dropping T2 keeps the pool rule (T1, T3, T4 eligible), so the full post is kept without it
        p = plan(line(6), change_windows={"T2": [(utc("2020-03-01"), utc("2020-03-05"))]})
        assert p.end == TEST_CHANGEOVER[1] + 12 * MONTH
        assert p.power_references == ("T1", "T3", "T4", "T5")
        assert p.waking_only["T2"] == "change window 2020-03-01..2020-03-04 overlaps the span"

    def test_pre_is_as_long_as_the_data_allows_up_to_its_cap(self) -> None:
        extents = dict.fromkeys([f"T{i}" for i in range(6)], (utc("2019-06-01"), EXTENT[1]))
        assert plan(line(6), extents=extents).start == utc("2019-06-01")

    def test_among_equal_lengths_the_tighter_span_keeps_the_nearer_references(self) -> None:
        # ending at the data end instead of the post cap would lose T3 for no extra counted post
        p = plan(line(7), change_windows={"T3": [(utc("2021-03-01"), utc("2021-03-05"))]})
        assert p.end == TEST_CHANGEOVER[1] + 12 * MONTH
        assert p.power_references == ("T1", "T2", "T3", "T4")

    def test_a_full_set_of_references_beats_fewer_nearer_ones(self) -> None:
        # ending at the data end drops T5 and so tightens the worst distance, but leaves k unfilled
        p = plan(line(6), change_windows={"T5": [(utc("2021-03-01"), utc("2021-03-05"))]}, settings=PlanSettings(k=5))
        assert p.power_references == ("T1", "T2", "T3", "T4", "T5")

    def test_lengths_subtract_the_test_turbines_exclusions(self) -> None:
        exclusions = [("T0", utc("2020-02-01"), utc("2020-03-01")), (None, utc("2019-06-01"), utc("2019-06-11"))]
        p = plan(line(6), exclusions=exclusions)
        assert p.post == (p.end - TEST_CHANGEOVER[1]) - pd.Timedelta(days=29)
        assert p.pre == (TEST_CHANGEOVER[0] - p.start) - pd.Timedelta(days=10)

    def test_the_caps_are_reached_in_usable_time_without_overshooting(self) -> None:
        exclusions = [("T0", utc("2020-02-01"), utc("2020-03-01")), (None, utc("2019-06-01"), utc("2019-06-11"))]
        p = plan(line(6), exclusions=exclusions)
        assert p.post == 12 * MONTH
        assert p.end == TEST_CHANGEOVER[1] + 12 * MONTH + pd.Timedelta(days=29)
        assert p.pre == 24 * MONTH
        assert p.start == TEST_CHANGEOVER[0] - 24 * MONTH - pd.Timedelta(days=10)

    def test_another_turbines_exclusion_does_not_shorten_the_sides(self) -> None:
        p = plan(line(6), exclusions=[("T3", utc("2020-02-01"), utc("2020-03-01"))])
        assert p.post == p.end - TEST_CHANGEOVER[1]


class TestEligibility:
    def test_a_turbine_without_data_over_the_span_is_ineligible(self) -> None:
        extents = {f"T{i}": EXTENT for i in range(6)} | {"T3": (utc("2020-06-01"), EXTENT[1])}
        p = plan(line(6), extents=extents)
        assert "T3" not in p.power_references
        assert p.waking_only["T3"] == "valid for uplift over 20 % of T0's valid records in the span, under 50 %"

    def test_another_analysed_turbine_changed_inside_the_span_is_ineligible(self) -> None:
        change_windows = {"T1": [(utc("2020-04-01"), utc("2020-04-03"))]}
        p = plan(line(6), change_windows=change_windows, settings=PlanSettings(min_side=12 * MONTH))
        assert "T1" not in p.power_references

    def test_another_analysed_turbine_changed_before_the_span_is_eligible(self) -> None:
        p = plan(line(6), change_windows={"T1": [(utc("2017-04-01"), utc("2017-04-03"))]})
        assert "T1" in p.power_references

    def test_a_shared_changeover_makes_another_analysed_turbine_ineligible(self) -> None:
        change = utc("2020-01-08")
        change_windows = {"T0": [(change, change)], "T1": [(change, change)]}
        p = plan(line(6), change_windows=change_windows, settings=PlanSettings(min_side=MONTH))
        assert "T1" not in p.power_references
        assert p.pre == p.changeover[0] - p.start

    def test_a_turbine_not_offered_is_waking_only(self) -> None:
        p = plan(line(6), candidates=["T2", "T3", "T4", "T5"])
        assert p.waking_only["T1"] == "not offered as a reference"

    def test_a_far_turbine_is_waking_only(self) -> None:
        p = plan(line(5, spacing_d=6.0))
        assert p.waking_only["T4"] == "beyond 20 D (24.0 D)"


class TestReferences:
    def test_the_k_nearest_eligible_are_power_references(self) -> None:
        p = plan(line(8), settings=PlanSettings(k=3))
        assert p.power_references == ("T1", "T2", "T3")
        assert p.reserves == ("T4", "T5", "T6")
        assert p.waking_only["T4"] == "reserve: beyond the best-ranked 3"
        assert p.waking_only["T7"] == "beyond 20 D (21.0 D)"

    def test_distances_are_in_the_test_turbines_rotor_diameters(self) -> None:
        assert plan(line(4)).distances_d == pytest.approx({"T1": 3.0, "T2": 6.0, "T3": 9.0}, rel=1e-6)


class TestFallback:
    def test_the_pool_rule_breaks_gracefully_with_a_reason(self) -> None:
        change_windows = {w: [(utc("2020-03-01"), utc("2020-03-05"))] for w in ("T1", "T2")}
        p = plan(line(6), change_windows=change_windows, settings=PlanSettings(min_side=6 * MONTH))
        assert not p.pool_rule_met
        assert (
            "best-ranked T1 is not eligible (change window 2020-03-01..2020-03-04 overlaps the span)"
            in p.pool_rule_reason
        )
        assert "only 2 of the 4 best-ranked are eligible within 20 D: T3, T4" in p.pool_rule_reason

    def test_no_span_with_both_sides_long_enough_raises(self) -> None:
        extents = dict.fromkeys([f"T{i}" for i in range(6)], (utc("2019-12-01"), utc("2020-02-01")))
        with pytest.raises(ValueError, match="3 months"):
            plan(line(6), extents=extents)

    def test_no_eligible_reference_at_all_raises(self) -> None:
        with pytest.raises(ValueError, match="power reference"):
            plan(line(6), candidates=[])

    def test_a_shorter_span_with_three_references_beats_a_longer_one_with_fewer(self) -> None:
        # T1 and T2 have no data, so the pool rule fails over every span; a full post keeps only T5, T6
        extents = {f"T{i}": EXTENT for i in range(7)} | {t: (utc("2021-06-01"), EXTENT[1]) for t in ("T1", "T2")}
        change_windows = {t: [(utc("2020-06-01"), utc("2020-06-05"))] for t in ("T3", "T4")}
        p = plan(line(7), extents=extents, change_windows=change_windows)
        assert not p.pool_rule_met
        assert p.end == utc("2020-06-01")
        assert p.power_references == ("T3", "T4", "T5", "T6")

    def test_no_span_with_three_power_references_raises(self) -> None:
        extents = {f"T{i}": EXTENT for i in range(4)} | {"T3": (utc("2021-06-01"), EXTENT[1])}
        with pytest.raises(ValueError, match="no span with both sides at least 3 months has 3 power references"):
            plan(line(4), extents=extents)

    def test_references_that_start_later_move_the_span_start(self) -> None:
        # only T1 and T2 have data from T0's first record; waiting for T3..T5 buys the references
        late = (utc("2019-06-01"), EXTENT[1])
        extents = {f"T{i}": EXTENT for i in range(3)} | {f"T{i}": late for i in range(3, 6)}
        p = plan(line(6), extents=extents, settings=self.WHOLE_SPAN)
        assert p.start == late[0]
        assert p.power_references == ("T1", "T2", "T3", "T4")
        assert p.pool_rule_met

    WHOLE_SPAN = PlanSettings(reference_share=1.0)

    def test_a_reference_ending_inside_the_post_ends_the_span_when_it_is_needed(self) -> None:
        extents = {f"T{i}": EXTENT for i in range(4)} | {"T3": (EXTENT[0], utc("2020-06-01"))}
        p = plan(line(4), extents=extents, settings=self.WHOLE_SPAN)
        assert p.end == utc("2020-06-01")
        assert p.power_references == ("T1", "T2", "T3")

    def test_a_reference_ending_inside_the_post_does_not_shorten_it_when_others_suffice(self) -> None:
        extents = {f"T{i}": EXTENT for i in range(6)} | {"T3": (EXTENT[0], utc("2020-06-01"))}
        p = plan(line(6), extents=extents, settings=self.WHOLE_SPAN)
        assert p.end == TEST_CHANGEOVER[1] + 12 * MONTH
        assert p.power_references == ("T1", "T2", "T4", "T5")
        assert p.waking_only["T3"] == "valid for uplift over 80 % of T0's valid records in the span, under 100 %"

    def test_a_reference_valid_over_enough_of_the_span_is_kept(self) -> None:
        extents = {f"T{i}": EXTENT for i in range(6)} | {"T3": (EXTENT[0], utc("2020-06-01"))}
        p = plan(line(6), extents=extents)
        assert p.end == TEST_CHANGEOVER[1] + 12 * MONTH
        assert p.power_references == ("T1", "T2", "T3", "T4")

    def test_a_short_minimum_side_is_reported_in_days(self) -> None:
        extents = {f"T{i}": EXTENT for i in range(4)} | {"T3": (utc("2021-06-01"), EXTENT[1])}
        with pytest.raises(ValueError, match="no span with both sides at least 14 days has 3 power references"):
            plan(line(4), extents=extents, settings=PlanSettings(min_side=pd.Timedelta(days=14)))

    def test_the_minimum_number_of_references_is_a_setting(self) -> None:
        extents = {f"T{i}": EXTENT for i in range(4)} | {"T3": (utc("2021-06-01"), EXTENT[1])}
        p = plan(line(4), extents=extents, settings=PlanSettings(min_references=2))
        assert p.power_references == ("T1", "T2")


class TestADeclaredSpan:
    SPAN = (utc("2019-06-01"), utc("2020-06-01"))

    def test_it_is_used_as_declared(self) -> None:
        p = plan(line(6), span=self.SPAN)
        assert (p.start, p.end) == self.SPAN
        assert p.declared

    def test_a_declared_reference_is_forced_in_despite_its_change_window(self) -> None:
        change_windows = {"T1": [(utc("2020-03-01"), utc("2020-03-05"))]}
        p = plan(line(6), span=self.SPAN, change_windows=change_windows, allow_change_overlap=["T1"])
        assert p.forced == ("T1",)
        assert p.power_references == ("T2", "T3", "T4", "T5", "T1")

    def test_forcing_a_reference_needs_its_data(self) -> None:
        extents = {f"T{i}": EXTENT for i in range(6)} | {"T1": (utc("2020-01-01"), EXTENT[1])}
        p = plan(line(6), span=self.SPAN, extents=extents, allow_change_overlap=["T1"])
        assert p.forced == ()

    def test_it_must_bracket_the_changeover(self) -> None:
        with pytest.raises(ValueError, match="does not bracket"):
            plan(line(6), span=(utc("2020-02-01"), utc("2021-02-01")))
        with pytest.raises(ValueError, match="does not bracket"):
            plan(line(6), span=(utc("2019-01-01"), utc("2020-01-05")))

    def test_forcing_does_nothing_without_a_declared_span(self) -> None:
        change_windows = {"T1": [(utc("2020-03-01"), utc("2020-03-05"))]}
        assert plan(line(6), change_windows=change_windows, allow_change_overlap=["T1"]).forced == ()


class TestTheReferenceShare:
    """A power reference is judged on the share of the span's records it is valid for uplift over."""

    def test_a_reference_just_over_the_share_is_eligible_and_just_under_is_not(self) -> None:
        span = (TEST_CHANGEOVER[0] - 12 * MONTH, TEST_CHANGEOVER[1] + 12 * MONTH)
        hours = (span[1] - span[0]) / pd.Timedelta(hours=1)
        for share, eligible in ((0.51, True), (0.49, False)):
            gap = pd.Timedelta(hours=round(hours * (1 - share)))
            exclusions = [("T1", span[0], span[0] + gap)]
            p = plan(line(6), span=span, exclusions=exclusions)
            assert ("T1" in p.power_references) is eligible

    def test_a_farm_wide_stop_does_not_count_against_a_reference(self) -> None:
        """A stop of every turbine over 60 % of the span left every reference under 50 % of its records."""
        span = (TEST_CHANGEOVER[0] - 12 * MONTH, TEST_CHANGEOVER[1] + 12 * MONTH)
        stop = (span[0], span[0] + 0.6 * (span[1] - span[0]))
        p = plan(line(6), span=span, exclusions=[(None, *stop)])
        assert p.power_references == ("T1", "T2", "T3", "T4")

    def test_a_reference_down_while_the_test_turbine_runs_still_counts_against_it(self) -> None:
        span = (TEST_CHANGEOVER[0] - 12 * MONTH, TEST_CHANGEOVER[1] + 12 * MONTH)
        stop = (span[0], span[0] + 0.6 * (span[1] - span[0]))
        p = plan(line(6), span=span, exclusions=[("T1", *stop)])
        assert "T1" not in p.power_references
        assert p.waking_only["T1"].startswith("valid for uplift over 40 % of T0's valid records in the span")

    def test_the_share_is_a_setting(self) -> None:
        span = (TEST_CHANGEOVER[0] - 12 * MONTH, TEST_CHANGEOVER[1] + 12 * MONTH)
        exclusions = [("T1", span[0], span[0] + 3 * MONTH)]
        assert "T1" in plan(line(6), span=span, exclusions=exclusions).power_references
        p = plan(line(6), span=span, exclusions=exclusions, settings=PlanSettings(reference_share=0.95))
        assert "T1" not in p.power_references

    def test_the_span_starts_where_a_reference_with_a_long_gap_reaches_the_share(self) -> None:
        # over the whole record T3 is valid for 16 of 37 months; from about 2018-08-01 it is valid over half
        record = (utc("2018-01-01"), utc("2021-02-01"))
        gap = (utc("2018-02-01"), utc("2019-11-01"))
        valid = validity(dict.fromkeys(["T0", "T1", "T2", "T3"], record), exclusions=[("T3", *gap)], record=record)
        p = plan(line(4), valid=valid)
        assert p.power_references == ("T1", "T2", "T3")
        assert p.end == record[1]
        assert utc("2018-07-25") < p.start < utc("2018-08-05")
        assert valid.loc[p.start : p.end - pd.Timedelta(hours=1), "T3"].mean() >= 0.5
        assert valid.loc[p.start - pd.Timedelta(hours=1) : p.end - pd.Timedelta(hours=1), "T3"].mean() < 0.5

    def test_the_span_start_is_found_on_the_share_of_the_test_turbines_valid_records(self) -> None:
        """T0 down for four months of T3's gap moves the start four months earlier, to about 2018-04-01."""
        record = (utc("2018-01-01"), utc("2021-02-01"))
        gap = (utc("2018-02-01"), utc("2019-11-01"))
        down = (utc("2018-10-01"), utc("2019-02-01"))
        valid = validity(
            dict.fromkeys(["T0", "T1", "T2", "T3"], record), exclusions=[("T3", *gap), ("T0", *down)], record=record
        )
        p = plan(line(4), valid=valid)
        assert p.power_references == ("T1", "T2", "T3")
        assert p.end == record[1]
        assert utc("2018-03-25") < p.start < utc("2018-04-08")
        own = valid.loc[valid["T0"], "T3"]
        assert own.loc[p.start :].mean() >= 0.5
        assert own.loc[p.start - pd.Timedelta(hours=1) :].mean() < 0.5

    def test_a_side_is_the_test_turbines_valid_time(self) -> None:
        span = (TEST_CHANGEOVER[0] - 12 * MONTH, TEST_CHANGEOVER[1] + 12 * MONTH)
        exclusions = [("T0", span[0], span[0] + pd.Timedelta(days=30))]
        p = plan(line(6), span=span, exclusions=exclusions)
        assert p.pre == 12 * MONTH - pd.Timedelta(days=30)
        assert p.post == 12 * MONTH


def test_the_plan_table_lists_every_other_turbine_once() -> None:
    table = plan(line(8), settings=PlanSettings(k=3)).table()
    assert list(table["turbine"]) == ["T1", "T2", "T3", "T4", "T5", "T6", "T7"]
    assert list(table["role"]) == ["power_reference"] * 3 + ["reserve"] * 3 + ["waking_only"]
    assert list(table.columns) == ["turbine", "role", "distance_d", "cost_share", "reason"]


def test_the_summary_is_plain_data() -> None:
    summary = plan(line(6)).summary()
    assert summary["power_references"] == ["T1", "T2", "T3", "T4"]
    assert summary["post_days"] == pytest.approx(365.25)
    assert summary["pool_rule_met"] is True


def test_the_before_and_after_periods_bracket_the_changeover() -> None:
    chosen = plan(line(6))
    assert chosen.before == (chosen.start, chosen.changeover[0])
    assert chosen.after == (chosen.changeover[1], chosen.end)


def westerly() -> np.ndarray:
    """A rose with all the wind from the west."""
    rose = np.zeros(360)
    rose[270] = 1.0
    return rose


def cross_layout() -> Layout:
    """T0 at the origin; T1 3 D east (downwind in a westerly), T2 5 D north, T3 5.5 D south, T4 6 D north."""
    points = [(0.0, 0.0), (300.0, 0.0), (0.0, 500.0), (0.0, -550.0), (50.0, 600.0)]
    return Layout.from_frame(scatter_layout(points, rotor_diameter_m=ROTOR_D))


class TestDemotion:
    def test_without_a_rose_the_order_is_by_distance(self) -> None:
        chosen = plan(cross_layout(), settings=PlanSettings(k=3))
        assert chosen.power_references == ("T1", "T2", "T3")
        assert set(chosen.table()["cost_share"]) == {0.0}

    def test_a_near_downwind_candidate_is_demoted_behind_farther_crosswind_ones(self) -> None:
        settings = PlanSettings(k=3, rose=westerly(), wake_reach_d=12.0)
        chosen = plan(cross_layout(), settings=settings)
        assert chosen.power_references == ("T2", "T3", "T4")
        assert chosen.reserves == ("T1",)
        row = chosen.table().set_index("turbine").loc["T1"]
        assert row["role"] == "reserve"
        assert row["cost_share"] == pytest.approx(1.0)
        assert row["reason"] == "demoted: the test turbine is upwind of it 100 % of the time within 12 D"

    def test_a_candidate_beyond_the_reach_is_not_demoted(self) -> None:
        chosen = plan(cross_layout(), settings=PlanSettings(k=3, rose=westerly(), wake_reach_d=2.0))
        assert chosen.power_references == ("T1", "T2", "T3")

    def test_a_cost_at_the_threshold_is_not_demoted(self) -> None:
        settings = PlanSettings(k=3, rose=westerly(), wake_reach_d=12.0, demotion_share=1.0)
        assert plan(cross_layout(), settings=settings).power_references == ("T1", "T2", "T3")

    def test_the_summary_records_the_reach_and_the_rose(self) -> None:
        settings = PlanSettings(rose=westerly(), wake_reach_d=12.0, rose_source="ERA5 2018-2020")
        summary = plan(cross_layout(), settings=settings).summary()
        assert summary["wake_reach_d"] == 12.0
        assert summary["demotion_share"] == 0.2
        assert summary["rose"] == "ERA5 2018-2020"
