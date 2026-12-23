"""Tests for planning each subject of an analysis from the facts' change timelines."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest

from wind_up.analysis import AnalysisSpec
from wind_up.analysis_period import PlanSettings
from wind_up.facts import NonTurbineMeasurement, WindFarmFacts
from wind_up.labels import Label
from wind_up.planning import mode_of
from wind_up.toggle import ToggleSchedule

if TYPE_CHECKING:
    from pathlib import Path

    from wind_up.change import Change

from .facts_fixtures import COLS, condition, data_issue, modification, turbine_table

START = pd.Timestamp("2020-01-01", tz="UTC")
HOUR = pd.Timedelta(hours=1)
DAY = pd.Timedelta(days=1)
NAMES = ("T1", "T2", "T3", "T4", "T5", "T6")
SETTINGS = PlanSettings(
    pre_cap=180 * DAY,
    side_cap=90 * DAY,
    min_side=20 * DAY,
    k=2,
    pool_size=2,
    pool_min_eligible=1,
    min_references=1,
)


def day(n: float) -> pd.Timestamp:
    return START + n * DAY


def farm(*changes: Change, days: int = 400) -> WindFarmFacts:
    """Hourly records of six turbines on a north-south line over ``days`` days."""
    index = pd.date_range(START, periods=days * 24, freq=HOUR)
    frames = [
        pd.DataFrame(
            {
                COLS.turbine: name,
                COLS.active_power: 1000.0 + np.arange(len(index)) % 7,
                COLS.wind_speed: 8.0,
                COLS.availability: 3600.0,
                COLS.pitch: 1.0,
            },
            index=index,
        )
        for name in NAMES
    ]
    return WindFarmFacts(
        records=pd.concat(frames).sort_index(kind="stable"),
        columns=COLS,
        timebase=HOUR,
        turbines=turbine_table(NAMES),
        changes=list(changes),
    )


def analysis(changes: str | list[str] = "blades", **fields: object) -> AnalysisSpec:
    fields.setdefault("plan_settings", SETTINGS)
    return AnalysisSpec(name="a", changes=changes, **fields)  # type: ignore[arg-type]


def test_staggered_subjects_are_each_planned_around_their_own_changeover() -> None:
    staggered = modification(turbines=["T1", "T2"], timing={"T1": day(100), "T2": day(200)})
    plans = farm(staggered).plan(analysis()).plans
    assert plans["T1"].changeover == (day(100), day(100))
    assert plans["T2"].changeover == (day(200), day(200))
    assert plans["T1"].end <= day(200) or "T2" not in plans["T1"].power_references


def test_a_reference_changed_before_the_span_is_eligible_and_one_changed_inside_it_is_not() -> None:
    blades = modification(timing=day(200), installation_windows={"T1": [(day(199), day(201))]})
    before = modification("before", turbines=["T2"], timing=day(10))
    inside = modification("inside", turbines=["T3"], timing=day(210))
    plan = farm(blades, before, inside).plan(analysis(plan_settings=dataclasses.replace(SETTINGS, k=5))).plans["T1"]
    assert plan.start > day(10)
    assert "T2" in plan.power_references
    assert "T3" not in plan.power_references
    assert "overlaps the span" in plan.waking_only["T3"]


def test_another_change_of_the_subject_bounds_its_span() -> None:
    blades = modification(timing=day(150))
    earlier = modification("earlier", turbines=["T1"], timing=day(60))
    later = modification("later", turbines=["T1"], timing=day(250))
    plan = farm(blades, earlier, later).plan(analysis()).plans["T1"]
    assert plan.start >= day(60)
    assert plan.end <= day(250)


def test_two_measured_changes_switch_over_from_the_first_to_the_last() -> None:
    vgs = modification("vgs", timing=day(100))
    flaps = modification("flaps", timing=day(130))
    made = farm(vgs, flaps)
    plan = made.plan(analysis(["vgs", "flaps"])).plans["T1"]
    assert plan.changeover == (day(100), day(130))
    single = made.plan(analysis("vgs")).plans["T1"]
    assert single.end <= day(130)


def test_more_than_one_switch_is_unplanned_until_the_period_holds_one() -> None:
    toggled = modification(timing=[(day(100), "on"), (day(200), "off"), (day(300), "on")])
    plans = farm(toggled).plan(analysis())
    assert plans.plans == {}
    assert "switches 'T1' 3 times" in plans.unplanned["T1"]
    (warning,) = plans.warnings
    assert warning.severity == "high"
    assert warning.turbine == "T1"
    held = farm(toggled).plan(analysis(period=(day(0), day(150)))).plans["T1"]
    assert held.changeover == (day(100), day(100))


def test_operating_conditions_and_data_issues_remove_time_without_ending_a_span() -> None:
    blades = modification(timing=day(150))
    plain = farm(blades).plan(analysis()).plans["T1"]
    gap = (day(100), day(110))
    issue = data_issue(turbines=["T1"], timing=gap)
    iced = condition(name="ice", turbines=["T1"], timing=gap, state="full downtime")
    for removed in (issue, iced):
        plan = farm(blades, removed).plan(analysis()).plans["T1"]
        assert plan.start <= gap[0]
        assert plan.pre == plain.pre - 10 * DAY


def test_the_period_bounds_every_span() -> None:
    staggered = modification(turbines=["T1", "T2"], timing={"T1": day(100), "T2": day(200)})
    period = (day(70), day(230))
    plans = farm(staggered).plan(analysis(period=period)).plans
    for plan in plans.values():
        assert plan.start >= period[0]
        assert plan.end <= period[1]


def test_named_references_are_the_only_candidates() -> None:
    plan = farm(modification(timing=day(150))).plan(analysis(references=["T3", "T4"])).plans["T1"]
    assert set(plan.power_references) == {"T3", "T4"}


def test_a_declared_span_is_used_as_given_with_the_named_references_forced_in() -> None:
    blades = modification(timing=day(150))
    inside = modification("inside", turbines=["T2"], timing=day(160))
    span = (day(100), day(200))
    plans = farm(blades, inside).plan(analysis(references=["T2", "T3"]), spans={"T1": span}, force_references=True)
    plan = plans.plans["T1"]
    assert (plan.start, plan.end) == span
    assert plan.declared
    assert plan.forced == ("T2",)


def test_a_subject_with_no_switch_in_the_period_is_unplanned() -> None:
    plans = farm(modification(timing=day(150))).plan(analysis(period=(day(200), None)))
    assert "does not switch 'T1' from off to on" in plans.unplanned["T1"]


def test_the_plans_table_has_a_row_per_subject_and_says_why_one_is_unplanned(tmp_path: Path) -> None:
    staggered = modification(turbines=["T1", "T2"], timing={"T1": day(150), "T2": day(390)})
    plans = farm(staggered).plan(analysis(period=(None, day(380))))
    table = plans.table().set_index("turbine")
    plan = plans.plans["T1"]
    assert list(table.index) == ["T1", "T2"]
    assert table.loc["T1", "planned"]
    assert (table.loc["T1", "pre_start"], table.loc["T1", "post_end"]) == (plan.start, plan.end)
    assert (table.loc["T1", "pre_end"], table.loc["T1", "post_start"]) == (day(150), day(150))
    assert table.loc["T1", "power_references"] == ";".join(plan.power_references)
    assert not table.loc["T2", "planned"]
    assert table.loc["T2", "reason"] == plans.unplanned["T2"]
    assert plans.write(tmp_path) == tmp_path / "plans.csv"
    written = pd.read_csv(plans.write(tmp_path / "new", analysis="a"))
    assert (tmp_path / "new" / "a_plans.csv").exists()
    assert list(written["turbine"]) == ["T1", "T2"]


# ---- toggle plans --------------------------------------------------------------------------------

SCHEDULE = ToggleSchedule(period=2 * DAY)


def test_a_toggle_plan_spans_the_toggle_phase_with_the_best_ranked_references() -> None:
    trial = modification(name="control", timing=[(day(100), SCHEDULE), (day(160), "on")])
    wide = dataclasses.replace(SETTINGS, max_reference_distance_d=30.0)
    plans = farm(trial).plan(analysis("control", mode="toggle", plan_settings=wide))
    plan = plans.plans["T1"]
    assert (plan.start, plan.end) == (day(100), day(160))
    assert plan.power_references == ("T2", "T3")
    assert plan.reserves == ("T4", "T5", "T6")
    assert plan.waking_only["T4"] == "reserve: beyond the best-ranked 2"
    assert (plan.k, plan.pool_rule_met) == (2, True)
    assert plans.warnings == ()
    more = dataclasses.replace(wide, k=5)
    every = farm(trial).plan(analysis("control", mode="toggle", plan_settings=more)).plans["T1"]
    assert every.power_references == ("T2", "T3", "T4", "T5", "T6")
    row = plans.table().iloc[0]
    assert pd.isna(row["pre_start"])
    assert pd.isna(row["pre_end"])
    assert (row["post_start"], row["post_end"]) == (day(100), day(160))


def test_a_trial_then_rollout_is_a_toggle_or_a_prepost_analysis() -> None:
    trial = modification(name="control", timing=[(day(100), SCHEDULE), (day(160), "on")])
    made = farm(trial)
    assert mode_of(made, analysis("control")) == "toggle"
    assert mode_of(made, analysis("control", period=(day(170), None))) == "prepost"
    rollout = made.plan(analysis("control", mode="prepost")).plans["T1"]
    assert rollout.changeover == (day(100), day(160))


def test_a_change_inside_a_toggle_leaves_its_longest_stretch_with_a_warning() -> None:
    trial = modification(name="control", timing=[(day(100), SCHEDULE), (day(200), "on")])
    tune = modification("tune", turbines=["T1"], timing=day(130))
    plans = farm(trial, tune).plan(analysis("control"))
    plan = plans.plans["T1"]
    assert (plan.start, plan.end) == (day(130), day(200))
    (warning,) = plans.warnings
    assert warning.severity == "medium"
    assert "cut to" in warning.message


def test_a_toggle_reference_with_placebo_timing_stays_eligible() -> None:
    control = modification(name="control", timing=[(day(100), SCHEDULE)])
    placebo = analysis("control", references=["T2", "T3"], placebo_timing={"T2": SCHEDULE})
    assert "T2" in farm(control).plan(placebo).plans["T1"].power_references


def test_a_toggle_analysis_measures_one_modification() -> None:
    a = modification(name="a", timing=[(day(100), SCHEDULE)])
    b = modification(name="b", timing=day(50))
    with pytest.raises(ValueError, match="a toggle analysis measures one modification"):
        farm(a, b).plan(analysis(["a", "b"], mode="toggle"))


def test_a_subject_without_records_is_unplanned() -> None:
    made = farm(modification(timing=day(150)))
    kept = made.records[made.records[COLS.turbine] != "T1"]
    plans = dataclasses.replace(made, records=kept).plan(analysis())
    assert "no record is valid for uplift" in plans.unplanned["T1"]


def test_a_toggle_without_an_eligible_reference_is_unplanned() -> None:
    control = modification(name="control", timing=[(day(100), SCHEDULE)])
    plans = farm(control).plan(analysis("control", references=["T6"]))
    reason = plans.unplanned["T1"]
    assert "no candidate is an eligible power reference" in reason
    assert "T6: " in reason


def test_a_candidate_toggling_through_the_span_is_not_eligible() -> None:
    blades = modification(timing=day(150))
    trial = modification("trial", turbines=["T2"], timing=[(day(50), SCHEDULE)])
    plan = farm(blades, trial).plan(analysis()).plans["T1"]
    assert "T2" not in plan.power_references
    assert "overlaps the span" in plan.waking_only["T2"]


def test_another_toggle_of_the_subject_bounds_its_span() -> None:
    blades = modification(timing=day(150))
    trial = modification("trial", turbines=["T1"], timing=[(day(220), SCHEDULE), (day(240), "off")])
    plan = farm(blades, trial).plan(analysis()).plans["T1"]
    assert plan.end <= day(220)


def test_overlapping_changes_inside_a_toggle_leave_the_stretch_clear_of_both() -> None:
    trial = modification(name="control", timing=[(day(100), SCHEDULE), (day(200), "on")])
    wide = modification("wide", turbines=["T1"], timing=[(day(110), "neither"), (day(180), "off")])
    narrow = modification("narrow", turbines=["T1"], timing=[(day(120), "neither"), (day(130), "off")])
    plans = farm(trial, wide, narrow).plan(analysis("control"))
    plan = plans.plans["T1"]
    assert (plan.start, plan.end) == (day(180), day(200))


def test_a_toggle_without_valid_records_of_the_subject_is_unplanned() -> None:
    control = modification(name="control", timing=[(day(100), SCHEDULE), (day(150), "on")])
    issue = data_issue(turbines=["T1"], timing=(day(100), day(150)))
    plans = farm(control, issue).plan(analysis("control", mode="toggle"))
    assert "no record is valid for uplift over its toggle" in plans.unplanned["T1"]


def test_the_analysis_labels_select_the_subjects_records() -> None:
    made = farm(modification(timing=day(150)))
    records = made.records.assign(after=made.records.index >= day(150))
    labelled = dataclasses.replace(made, records=records, labels=[Label(name="after", column="after")])
    plans = labelled.plan(analysis(include_labels=["after"]))
    assert "no span gives both sides" in plans.unplanned["T1"]


def test_a_span_never_ends_after_the_period() -> None:
    end = day(230) + pd.Timedelta(minutes=30)
    plan = farm(modification(timing=day(150))).plan(analysis(period=(None, end))).plans["T1"]
    assert plan.end <= end


def test_an_open_toggle_ends_with_the_records_even_when_the_period_runs_on() -> None:
    control = modification(name="control", timing=[(day(100), SCHEDULE)])
    plan = farm(control).plan(analysis("control", period=(None, day(1000)))).plans["T1"]
    assert plan.end == day(400)


def test_a_schedule_without_a_start_toggles_from_the_first_record() -> None:
    control = modification(name="control", timing=SCHEDULE)
    plan = farm(control).plan(analysis("control")).plans["T1"]
    assert (plan.start, plan.end) == (day(0), day(400))


def test_a_toggle_against_a_measurement_alone_needs_no_turbine_reference() -> None:
    control = modification(name="control", timing=[(day(100), SCHEDULE)])
    lidar = NonTurbineMeasurement(name="LiDAR", latitude=57.5, longitude=-3.0, records=pd.DataFrame())
    made = dataclasses.replace(farm(control), non_turbine_measurements=[lidar])
    plan = made.plan(analysis("control", references=["LiDAR"])).plans["T1"]
    assert plan.power_references == ()


def test_subjects_sharing_a_changeover_and_references_share_a_span_despite_a_missing_last_record() -> None:
    """Pins two subjects one record apart at the end getting two spans, hence two comparisons."""
    made = farm(modification(turbines=["T1", "T2"], timing=day(150)), days=200)
    last = made.records.index.max()
    kept = made.records[~((made.records[COLS.turbine] == "T1") & (made.records.index == last))]
    plans = dataclasses.replace(made, records=kept).plan(analysis(references=["T3", "T4"])).plans
    assert plans["T1"].power_references == plans["T2"].power_references
    assert (plans["T1"].start, plans["T1"].end) == (plans["T2"].start, plans["T2"].end)
    assert plans["T1"].post == plans["T2"].post - HOUR


def test_a_plan_moved_to_a_shared_span_describes_its_candidates_over_that_span() -> None:
    """Pins a widened plan still listing as a reserve a candidate whose change window is in the added days."""
    blades = modification(turbines=["T1", "T2"], timing=day(150))
    other = modification(name="other", turbines=["T5"], timing=day(199))
    made = farm(blades, other, days=200)
    late = (made.records[COLS.turbine] == "T1") & (made.records.index >= day(198))
    shorter = dataclasses.replace(made, records=made.records[~late])
    plan = shorter.plan(analysis(references=["T3", "T4", "T5"])).plans["T1"]
    assert plan.end == day(200)
    assert plan.power_references == ("T3", "T4")
    assert "T5" not in plan.reserves
    assert "change window" in plan.waking_only["T5"]
    assert not plan.declared
