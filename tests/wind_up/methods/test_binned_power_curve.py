"""Tests for binned_power_curve: the v0 run each analysis configures from the facts, and its answer.

v0's own pipeline is stubbed; the slow SMARTEOLE test runs it for real.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
import pytest

import wind_up
from tests.wind_up import facts_fixtures as ff
from wind_up.analysis import AnalysisSpec
from wind_up.analysis_period import PlanSettings
from wind_up.change import Change
from wind_up.facts import NonTurbineMeasurement, Reanalysis
from wind_up.labels import Label
from wind_up.method import MethodConfigurationError
from wind_up.methods import binned_power_curve
from wind_up.methods.binned_power_curve import EXCLUDE_ROW_COL, BinnedPowerCurveMethod, v0_records
from wind_up.operating_state import VALID_UPLIFT_COL, OperatingStateConfig, StateValidity
from wind_up.toggle import ToggleSchedule
from wind_up_v0.constants import TIMESTAMP_COL, DataColumns
from wind_up_v0.interface import AssessmentInputs, PrePostSplitter
from wind_up_v0.models import PrePost

if TYPE_CHECKING:
    from pathlib import Path

    from wind_up.facts import WindFarmFacts

OPTIONS = {
    "years_for_lt_distribution": 1,
    "years_for_detrend": 1,
    "ws_bin_width": 1.0,
}
TURBINE_TYPE = {"normal_operation_pitch_range": (-10.0, 40.0), "normal_operation_genrpm_range": (500.0, 1600.0)}
TOGGLE_OPTIONS = {"years_for_lt_distribution": 1, "years_for_detrend": 1, "ws_bin_width": 1.0}


def _method(tmp_path: Path, **kwargs: Any) -> BinnedPowerCurveMethod:  # noqa: ANN401
    kwargs.setdefault("options", OPTIONS)
    kwargs.setdefault("turbine_type", TURBINE_TYPE)
    return BinnedPowerCurveMethod(out_dir=tmp_path, **kwargs)


# Plan settings the fixture's six hours of records can satisfy.
LOOSE = PlanSettings(
    pre_cap=pd.Timedelta(days=1),
    side_cap=pd.Timedelta(days=1),
    min_side=ff.TIMEBASE,
    pool_size=1,
    pool_min_eligible=1,
    min_references=1,
)


def _config(
    method: BinnedPowerCurveMethod, facts: WindFarmFacts, analysis: AnalysisSpec, *, use_lt_distribution: bool
) -> Any:  # noqa: ANN401
    """Plan ``analysis`` and return v0's configuration of its one group of subjects."""
    planned = facts.plan(analysis)
    if planned.unplanned:
        raise ValueError(next(iter(planned.unplanned.values())))
    groups = binned_power_curve._groups(planned.plans, subjects=facts.subjects_of(analysis))  # noqa: SLF001
    (plan, members), *_ = groups
    return method._config(  # noqa: SLF001
        facts, analysis, plan=plan, subjects=members, use_lt_distribution=use_lt_distribution, groups=len(groups)
    )


def _analysis(**fields: Any) -> AnalysisSpec:  # noqa: ANN401
    given = {
        "plan_settings": LOOSE,
        "name": "an analysis",
        "changes": "blades",
        "subjects": ["T1"],
        "references": ["T2", "T3"],
        "report": "campaign",
    }
    given.update(fields)
    return AnalysisSpec(**given)


def _toggle_facts(*, held_until: float | None = None, **fields: Any) -> WindFarmFacts:  # noqa: ANN401
    """Facts of a toggle on T1 and T2, in neither state from the first record until ``held_until`` hours when given."""
    timing: object = ff.toggle_frame()
    if held_until is not None:
        timing = [(ff.at(0), "neither"), (ff.at(held_until), timing)]
    upgrade = Change(name="control", kind="modification", turbines=("T1", "T2"), timing=timing, **fields)
    return ff.facts(changes=[upgrade])


def _lidar(**columns: str) -> NonTurbineMeasurement:
    records = pd.DataFrame({"ws": 8.0, "wd": 270.0}, index=pd.date_range(ff.START, periods=36, freq=ff.TIMEBASE))
    return NonTurbineMeasurement(name="LiDAR", latitude=57.6, longitude=-3.0, records=records, columns=columns)


class TestOptions:
    def test_a_field_the_facts_set_is_refused(self) -> None:
        with pytest.raises(MethodConfigurationError, match="come from the facts"):
            BinnedPowerCurveMethod(options={"exclusion_periods_utc": []})

    def test_a_field_v0_does_not_have_is_refused(self) -> None:
        with pytest.raises(MethodConfigurationError, match="not fields of v0"):
            BinnedPowerCurveMethod(options={"no_such_field": 1})

    def test_a_toggle_field_the_facts_set_is_refused(self) -> None:
        with pytest.raises(MethodConfigurationError, match="toggle options"):
            BinnedPowerCurveMethod(options={"toggle": {"toggle_change_settling_filter_seconds": 60}})

    def test_a_turbine_type_fact_is_refused(self) -> None:
        with pytest.raises(MethodConfigurationError, match="turbine_type fields"):
            BinnedPowerCurveMethod(turbine_type={"rated_power_kw": 2000.0})

    def test_a_required_turbine_type_field_missing_is_named(self, tmp_path: Path) -> None:
        method = _method(tmp_path, turbine_type={})
        with pytest.raises(MethodConfigurationError, match="normal_operation_pitch_range"):
            _config(method, ff.facts(), _analysis(), use_lt_distribution=False)

    def test_a_required_option_missing_is_named(self, tmp_path: Path) -> None:
        method = _method(tmp_path, options={"years_for_lt_distribution": 1, "years_for_detrend": 1})
        with pytest.raises(MethodConfigurationError, match="ws_bin_width"):
            _config(method, ff.facts(), _analysis(), use_lt_distribution=False)

    def test_an_analysis_of_two_modifications_is_refused(self, tmp_path: Path) -> None:
        """Without this the run answers NaN with a warning, which a script that reads no warnings misses."""
        facts = ff.facts(changes=[ff.permanent(), ff.permanent("tune", turbines=("T1",))])
        with pytest.raises(MethodConfigurationError, match="measures one modification"):
            _method(tmp_path).estimate(facts, [_analysis(changes=["blades", "tune"])])

    @pytest.mark.parametrize("value", [True, False])
    def test_v0s_own_northing_is_refused(self, *, value: bool) -> None:
        with pytest.raises(MethodConfigurationError, match="optimize_northing_corrections"):
            BinnedPowerCurveMethod(options={**OPTIONS, "optimize_northing_corrections": value})

    def test_the_before_period_is_the_plans_by_default(self, tmp_path: Path) -> None:
        cfg = _config(_method(tmp_path), ff.facts(), _analysis(period=(ff.at(1), ff.at(5))), use_lt_distribution=False)
        assert cfg.prepost == PrePost(
            pre_first_dt_utc_start=ff.at(1),
            pre_last_dt_utc_start=ff.at(3) - ff.TIMEBASE,
            post_first_dt_utc_start=ff.at(3),
            post_last_dt_utc_start=ff.at(5) - ff.TIMEBASE,
        )


class TestConfigurationFromTheFacts:
    def test_subjects_and_references(self, tmp_path: Path) -> None:
        cfg = _config(_method(tmp_path), ff.facts(), _analysis(), use_lt_distribution=False)
        assert [t.name for t in cfg.test_wtgs] == ["T1"]
        assert [t.name for t in cfg.ref_wtgs] == ["T2", "T3"]
        assert cfg.non_wtg_ref_names == []

    def test_the_asset_is_the_turbine_table(self, tmp_path: Path) -> None:
        method = _method(
            tmp_path, turbine_type={**TURBINE_TYPE, "turbine_type": "Type X", "pitch_to_stall": True}, site_name="Farm"
        )
        cfg = _config(method, ff.facts(), _analysis(), use_lt_distribution=False)
        assert cfg.asset.name == "Farm"
        assert [t.name for t in cfg.asset.wtgs] == list(ff.NAMES)
        first = cfg.asset.wtgs[0]
        assert first.turbine_type.rotor_diameter_m == 100.0
        assert first.turbine_type.rated_power_kw == ff.RATED
        assert first.turbine_type.pitch_to_stall
        assert first.latitude == 57.5

    def test_a_measurement_reference_is_a_non_turbine_reference(self, tmp_path: Path) -> None:
        facts = ff.facts(non_turbine_measurements=[_lidar(wind_speed="ws", wind_direction="wd")])
        cfg = _config(_method(tmp_path), facts, _analysis(references=["T2", "LiDAR"]), use_lt_distribution=False)
        assert [t.name for t in cfg.ref_wtgs] == ["T2"]
        assert cfg.non_wtg_ref_names == ["LiDAR"]
        (mast,) = cfg.asset.masts_and_lidars
        assert (mast.wind_speed_column, mast.wind_direction_column) == ("ws", "wd")

    def test_a_measurement_needs_its_wind_roles(self, tmp_path: Path) -> None:
        facts = ff.facts(non_turbine_measurements=[_lidar(wind_speed="ws")])
        with pytest.raises(MethodConfigurationError, match="wind_direction"):
            _config(_method(tmp_path), facts, _analysis(), use_lt_distribution=False)

    def test_dates_follow_the_changeover_and_the_period(self, tmp_path: Path) -> None:
        analysis = _analysis(period=(None, ff.at(5)))
        cfg = _config(_method(tmp_path), ff.facts(), analysis, use_lt_distribution=False)
        assert cfg.upgrade_first_dt_utc_start == ff.at(3)
        assert cfg.analysis_last_dt_utc_start == ff.at(5) - ff.TIMEBASE
        assert cfg.prepost is not None
        assert cfg.prepost.pre_first_dt_utc_start == ff.START
        assert cfg.prepost.pre_last_dt_utc_start == ff.at(3) - ff.TIMEBASE
        assert cfg.analysis_first_dt_utc_start == ff.START
        assert cfg.lt_last_dt_utc_start == cfg.prepost.pre_last_dt_utc_start
        assert cfg.detrend_first_dt_utc_start == cfg.lt_last_dt_utc_start - pd.DateOffset(years=1)

    def test_without_a_period_end_the_analysis_runs_to_the_last_record(self, tmp_path: Path) -> None:
        cfg = _config(_method(tmp_path), ff.facts(), _analysis(), use_lt_distribution=False)
        assert cfg.analysis_last_dt_utc_start == ff.at(35 / 6)

    @staticmethod
    def _offset_config(tmp_path: Path, *, plan_start: pd.Timestamp, plan_end: pd.Timestamp) -> Any:  # noqa: ANN401
        """v0's configuration with ``years_offset_for_pre_period`` of 1 over a plan widened to the given span."""
        facts, analysis = ff.facts(), _analysis()
        (plan,) = facts.plan(analysis).plans.values()
        wide = dataclasses.replace(plan, start=plan_start, end=plan_end)
        method = _method(tmp_path, options={**OPTIONS, "years_offset_for_pre_period": 1})
        return method._config(facts, analysis, plan=wide, subjects=["T1"], use_lt_distribution=False)  # noqa: SLF001

    def test_years_offset_mirrors_the_after_period_a_year_earlier_within_the_plan(self, tmp_path: Path) -> None:
        cfg = self._offset_config(tmp_path, plan_start=ff.at(3) - pd.DateOffset(years=1), plan_end=ff.at(6))
        assert cfg.years_offset_for_pre_period == 1
        assert cfg.prepost.pre_first_dt_utc_start == ff.at(3) - pd.DateOffset(years=1)
        assert cfg.prepost.pre_last_dt_utc_start == ff.at(6) - ff.TIMEBASE - pd.DateOffset(years=1)
        assert cfg.prepost.post_first_dt_utc_start == ff.at(3)

    def test_years_offset_ends_the_before_period_a_record_before_the_changeover_at_latest(self, tmp_path: Path) -> None:
        cfg = self._offset_config(
            tmp_path, plan_start=ff.at(3) - pd.DateOffset(years=1), plan_end=ff.at(3) + pd.DateOffset(years=1, days=1)
        )
        assert cfg.prepost.pre_last_dt_utc_start == ff.at(3) - ff.TIMEBASE

    def test_years_offset_reaching_before_the_plan_is_refused(self, tmp_path: Path) -> None:
        with pytest.raises(MethodConfigurationError, match="before its plan starts"):
            self._offset_config(tmp_path, plan_start=ff.START, plan_end=ff.at(6))

    def test_given_dates_are_kept(self, tmp_path: Path) -> None:
        options = {**OPTIONS, "lt_first_dt_utc_start": ff.at(0), "lt_last_dt_utc_start": ff.at(1)}
        cfg = _config(_method(tmp_path, options=options), ff.facts(), _analysis(), use_lt_distribution=False)
        assert (cfg.lt_first_dt_utc_start, cfg.lt_last_dt_utc_start) == (ff.at(0), ff.at(1))

    def test_a_given_prepost_is_used(self, tmp_path: Path) -> None:
        prepost = {
            "pre_first_dt_utc_start": ff.at(0),
            "pre_last_dt_utc_start": ff.at(1),
            "post_first_dt_utc_start": ff.at(3),
            "post_last_dt_utc_start": ff.at(5),
        }
        method = _method(tmp_path, options={**OPTIONS, "prepost": prepost})
        cfg = _config(method, ff.facts(), _analysis(period=(ff.START, ff.at(5))), use_lt_distribution=False)
        assert cfg.prepost == PrePost.model_validate(prepost)
        assert cfg.analysis_last_dt_utc_start == ff.at(5) - ff.TIMEBASE

    def test_a_given_prepost_before_the_analysis_period_is_refused(self, tmp_path: Path) -> None:
        prepost = {
            "pre_first_dt_utc_start": ff.at(0),
            "pre_last_dt_utc_start": ff.at(1),
            "post_first_dt_utc_start": ff.at(3),
            "post_last_dt_utc_start": ff.at(5),
        }
        method = _method(tmp_path, options={**OPTIONS, "prepost": prepost})
        with pytest.raises(MethodConfigurationError, match="before the analysis period starts"):
            _config(method, ff.facts(), _analysis(period=(ff.at(0.5), ff.at(5))), use_lt_distribution=False)

    def test_the_report_sets_the_long_term_distribution(self, tmp_path: Path) -> None:
        method = _method(tmp_path)
        assert _config(method, ff.facts(), _analysis(report="aep"), use_lt_distribution=True).use_lt_distribution

    def test_a_run_writes_to_the_analysis_folder(self, tmp_path: Path) -> None:
        cfg = _config(_method(tmp_path), ff.facts(), _analysis(report=("aep", "campaign")), use_lt_distribution=True)
        assert cfg.out_dir == tmp_path / "an analysis"

    def test_exclusions_installation_windows_and_northing(self, tmp_path: Path) -> None:
        window = (ff.at(1), ff.at(2))
        facts = ff.facts(
            changes=[
                ff.permanent(installation_windows={"T1": [window]}),
                ff.data_issue(timing=(ff.at(4), ff.at(5))),
                ff.data_issue("bad T2", turbines=["T2"], timing=(ff.at(0), ff.at(1))),
                ff.data_issue("bad yaw", turbines=["T2"], timing=(ff.at(1), ff.at(2)), withholds="northing"),
            ],
            north_offsets=[("T1", ff.at(0), 3.0)],
        )
        cfg = _config(_method(tmp_path), facts, _analysis(), use_lt_distribution=False)
        assert [tuple(x) for x in cfg.exclusion_periods_utc] == [
            ("ALL", ff.at(4), ff.at(5)),
            ("T2", ff.at(0), ff.at(1)),
            ("T1", *window),
        ]
        assert [tuple(x) for x in cfg.northing_corrections_utc] == [("T1", ff.at(0), 3.0)]


class TestToggleConfiguration:
    def test_the_toggle_starts_at_its_first_stated_record_before_settling(self, tmp_path: Path) -> None:
        facts = _toggle_facts(settling_time=pd.Timedelta(minutes=10))
        analysis = _analysis(changes="control", references=["T3"])
        method = _method(tmp_path, options={**TOGGLE_OPTIONS, "toggle": {"pairing_filter_method": "none"}})
        cfg = _config(method, facts, analysis, use_lt_distribution=False)
        assert cfg.upgrade_first_dt_utc_start == ff.at(1)
        assert cfg.analysis_first_dt_utc_start == ff.at(1)
        assert cfg.lt_last_dt_utc_start == ff.at(1) - pd.Timedelta(days=7)
        assert cfg.toggle is not None
        assert cfg.toggle.toggle_change_settling_filter_seconds == 600
        assert cfg.toggle.pairing_filter_method == "none"

    def test_the_toggle_is_named_for_the_upgrade(self, tmp_path: Path) -> None:
        analysis = _analysis(changes="control", references=["T3"])
        cfg = _config(_method(tmp_path, options=TOGGLE_OPTIONS), _toggle_facts(), analysis, use_lt_distribution=False)
        assert cfg.toggle is not None
        assert cfg.toggle.name == "control"

    def test_without_years_a_campaign_toggle_takes_its_periods_from_the_analysis(self, tmp_path: Path) -> None:
        options = {"ws_bin_width": 1.0, "toggle": {"detrend_data_selection": "use_toggle_off_data"}}
        analysis = _analysis(changes="control", references=["T3"])
        cfg = _config(_method(tmp_path, options=options), _toggle_facts(), analysis, use_lt_distribution=False)
        span = (cfg.analysis_first_dt_utc_start, cfg.analysis_last_dt_utc_start)
        assert (cfg.lt_first_dt_utc_start, cfg.lt_last_dt_utc_start) == span
        assert (cfg.detrend_first_dt_utc_start, cfg.detrend_last_dt_utc_start) == span

    def test_without_years_an_aep_or_a_toggle_detrended_on_all_records_needs_them(self, tmp_path: Path) -> None:
        analysis = _analysis(changes="control", references=["T3"])
        off = {"ws_bin_width": 1.0, "toggle": {"detrend_data_selection": "use_toggle_off_data"}}
        with pytest.raises(MethodConfigurationError, match="years_for_lt_distribution"):
            _config(_method(tmp_path, options=off), _toggle_facts(), analysis, use_lt_distribution=True)
        with pytest.raises(MethodConfigurationError, match="years_for_detrend"):
            _config(
                _method(tmp_path, options={"ws_bin_width": 1.0}), _toggle_facts(), analysis, use_lt_distribution=False
            )

    def test_detrending_on_off_records_runs_to_the_analysis_end(self, tmp_path: Path) -> None:
        options = {**TOGGLE_OPTIONS, "toggle": {"detrend_data_selection": "use_toggle_off_data"}}
        analysis = _analysis(changes="control", references=["T3"])
        cfg = _config(_method(tmp_path, options=options), _toggle_facts(), analysis, use_lt_distribution=False)
        assert cfg.detrend_last_dt_utc_start == cfg.analysis_last_dt_utc_start

    def test_a_phase_in_neither_state_moves_the_first_stated_record(self, tmp_path: Path) -> None:
        facts = _toggle_facts(held_until=2)
        analysis = _analysis(changes="control", references=["T3"])
        cfg = _config(_method(tmp_path, options=TOGGLE_OPTIONS), facts, analysis, use_lt_distribution=False)
        assert cfg.upgrade_first_dt_utc_start == ff.at(2)

    def test_a_toggle_with_no_stated_record_in_the_period_raises(self, tmp_path: Path) -> None:
        analysis = _analysis(changes="control", references=["T3"], period=(ff.at(10), None))
        facts = _toggle_facts(held_until=12)
        with pytest.raises(ValueError, match="does not toggle 'T1' in one phase"):
            _config(_method(tmp_path, options=TOGGLE_OPTIONS), facts, analysis, use_lt_distribution=False)

    def test_a_trial_then_rollout_is_compared_over_the_trial(self, tmp_path: Path) -> None:
        schedule = ToggleSchedule(period=pd.Timedelta(hours=1))
        trial = Change(
            name="control", kind="modification", turbines=("T1",), timing=[(ff.at(1), schedule), (ff.at(4), "on")]
        )
        analysis = _analysis(changes="control", references=["T3"])
        method, facts = _method(tmp_path, options=TOGGLE_OPTIONS), ff.facts(changes=[trial])
        cfg = _config(method, facts, analysis, use_lt_distribution=False)
        assert cfg.upgrade_first_dt_utc_start == ff.at(1)
        assert cfg.analysis_last_dt_utc_start == ff.at(4) - ff.TIMEBASE

    def test_a_schedule_becomes_v0s_toggle_frame(self) -> None:
        schedule = ToggleSchedule(period=pd.Timedelta(minutes=20), start=ff.START)
        upgrade = Change(name="control", kind="modification", turbines=("T1",), timing=schedule)
        index = pd.date_range(ff.START, periods=6, freq=ff.TIMEBASE)
        frame = binned_power_curve._toggle_frame(upgrade, index=index, turbines=ff.NAMES)  # noqa: SLF001
        assert frame is not None
        assert list(frame.columns[:2]) == ["toggle_on", "toggle_off"]
        assert binned_power_curve._toggle_frame(ff.permanent(), index=index, turbines=ff.NAMES) is None  # noqa: SLF001

    def test_frames_per_turbine_become_v0s_frame_per_turbine(self, tmp_path: Path) -> None:
        late = ff.toggle_frame(first=12)
        upgrade = Change(
            kind="modification", name="control", turbines=("T1", "T2"), timing={"T1": ff.toggle_frame(), "T2": late}
        )
        facts = ff.facts(changes=[upgrade])
        analysis = _analysis(changes="control", subjects=["T2"], references=["T3"])
        cfg = _config(_method(tmp_path, options=TOGGLE_OPTIONS), facts, analysis, use_lt_distribution=False)
        assert cfg.toggle is not None
        assert cfg.toggle.toggle_file_per_turbine
        assert cfg.toggle.placebo_toggle_wtgs == ["T3"]
        assert cfg.upgrade_first_dt_utc_start == ff.at(2)
        index = pd.date_range(ff.START, periods=36, freq=ff.TIMEBASE)
        frame = binned_power_curve._toggle_frame(upgrade, index=index, turbines=ff.NAMES)  # noqa: SLF001
        assert frame is not None
        assert list(frame.index.get_level_values(0).unique()) == list(ff.NAMES)
        pd.testing.assert_frame_equal(frame.loc["T2"], late, check_names=False)
        pd.testing.assert_frame_equal(frame.loc["T3"], ff.toggle_frame(), check_names=False)

    def test_a_reference_the_toggle_states_as_off_is_a_placebo_toggle(self, tmp_path: Path) -> None:
        late = ff.toggle_frame(first=12)
        upgrade = Change(
            kind="modification",
            name="control",
            turbines=("T1", "T2", "T3"),
            timing={"T1": ff.toggle_frame(), "T2": late, "T3": [(ff.at(1), "neither"), (ff.at(2), "off")]},
        )
        facts = ff.facts(changes=[upgrade])
        analysis = _analysis(changes="control", subjects=["T2"], references=["T3", "T4"])
        cfg = _config(_method(tmp_path, options=TOGGLE_OPTIONS), facts, analysis, use_lt_distribution=False)
        assert cfg.toggle is not None
        assert cfg.toggle.placebo_toggle_wtgs == ["T3", "T4"]
        index = pd.date_range(ff.START, periods=36, freq=ff.TIMEBASE)
        frame = binned_power_curve._toggle_frame(upgrade, index=index, turbines=ff.NAMES, borrowed_from="T2")  # noqa: SLF001
        assert frame is not None
        pd.testing.assert_frame_equal(frame.loc["T3"], late, check_names=False)


class TestExcludedRecords:
    @staticmethod
    def _excluded(facts: WindFarmFacts, analysis: AnalysisSpec | None = None) -> pd.Series:  # noqa: ARG004
        mask = binned_power_curve._excluded_records(facts)  # noqa: SLF001
        return pd.Series(mask, index=pd.MultiIndex.from_arrays([facts.records.index, facts.records[ff.COLS.turbine]]))

    @staticmethod
    def _labelled(hours: tuple[float, float], turbine: str | None = None) -> pd.DataFrame:
        frame = ff.records()
        inside = (frame.index >= ff.at(hours[0])) & (frame.index < ff.at(hours[1]))
        if turbine is not None:
            inside &= (frame[ff.COLS.turbine] == turbine).to_numpy()
        return frame.assign(flag=inside)

    def test_nothing_is_excluded_by_default(self) -> None:
        assert not self._excluded(ff.facts(), _analysis()).any()

    def test_a_label_withholding_uplift_excludes_every_turbine_it_holds_on(self) -> None:
        facts = ff.facts(self._labelled((1, 2)), labels=[Label(name="curtailed", column="flag", withholds={"uplift"})])
        excluded = self._excluded(facts, _analysis())
        assert excluded.groupby(level=1).sum().to_dict() == dict.fromkeys(ff.NAMES, 6)

    def test_an_operating_condition_excludes_its_turbine(self) -> None:
        condition = ff.condition(turbines=["T2"], timing=(ff.at(1), ff.at(2)), state="partial downtime")
        facts = ff.facts(changes=[ff.permanent(), condition])
        excluded = self._excluded(facts, _analysis())
        assert excluded.groupby(level=1).sum().to_dict() == {"T1": 0, "T2": 6, "T3": 0, "T4": 0}

    def test_an_operating_condition_valid_for_uplift_excludes_nothing(self) -> None:
        """The planner counts such records valid, so v0 must keep them too."""
        config = OperatingStateConfig(
            site_states={"low noise": StateValidity(northing=True, waking="waking", uplift=True)}
        )
        condition = ff.condition(turbines=["T2"], timing=(ff.at(1), ff.at(2)), state="low noise")
        facts = ff.facts(operating_states=config, changes=[ff.permanent(), condition])
        assert not self._excluded(facts, _analysis()).any()

    def test_an_operating_condition_valid_for_uplift_replaces_a_site_state_that_is_not(self) -> None:
        """The record labels give such a record the condition's state, so v0 must keep it as the planner does."""
        frame = ff.records()
        derated = (frame.index >= ff.at(1)) & (frame.index < ff.at(2)) & (frame[ff.COLS.turbine] == "T3").to_numpy()
        frame["state"] = np.where(derated, "derated", None)
        config = OperatingStateConfig(
            site_state_column="state",
            site_states={
                "derated": StateValidity(northing=True, waking="part waking", uplift=False),
                "low noise": StateValidity(northing=True, waking="waking", uplift=True),
            },
        )
        condition = ff.condition(turbines=["T3"], timing=(ff.at(1.5), ff.at(3)), state="low noise")
        facts = ff.facts(frame, operating_states=config, changes=[ff.permanent(), condition])
        excluded = self._excluded(facts, _analysis())
        assert excluded.groupby(level=1).sum().to_dict() == {"T1": 0, "T2": 0, "T3": 3, "T4": 0}
        valid = facts.record_labels().set_index(ff.COLS.turbine, append=True)[VALID_UPLIFT_COL]
        assert (~valid).groupby(level=1).sum().to_dict() == excluded.groupby(level=1).sum().to_dict()

    def test_a_site_state_not_valid_for_uplift_excludes_its_records(self) -> None:
        frame = ff.records()
        derated = (frame.index >= ff.at(1)) & (frame.index < ff.at(2)) & (frame[ff.COLS.turbine] == "T3").to_numpy()
        frame["state"] = np.where(derated, "derated", None)
        frame.loc[(frame.index >= ff.at(4)) & (frame[ff.COLS.turbine] == "T4").to_numpy(), "state"] = "icing"
        config = OperatingStateConfig(
            site_state_column="state",
            site_states={
                "derated": StateValidity(northing=True, waking="part waking", uplift=False),
                "icing": StateValidity(northing=True, waking="waking", uplift=True),
            },
        )
        excluded = self._excluded(ff.facts(frame, operating_states=config), _analysis())
        assert excluded.groupby(level=1).sum().to_dict() == {"T1": 0, "T2": 0, "T3": 6, "T4": 0}

    def test_a_data_issue_withholding_uplift_excludes_its_records(self) -> None:
        issue = ff.data_issue(turbines=["T3"], timing=(ff.at(1), ff.at(2)), withholds="uplift")
        excluded = self._excluded(ff.facts(changes=[ff.permanent(), issue]), _analysis())
        assert excluded.groupby(level=1).sum().to_dict() == {"T1": 0, "T2": 0, "T3": 6, "T4": 0}

    def test_a_spell_in_neither_state_is_preprocessed_and_left_out_of_the_comparisons_it_touches(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pipeline = _Pipeline(monkeypatch)
        paused = ff.modification("pause", turbines=["T2"], timing=[(ff.at(1), "neither"), (ff.at(2), "off")])
        facts = ff.facts(changes=[ff.permanent(), paused])
        assert not self._excluded(facts).any()
        analyses = [_analysis(references=["T2", "T3"]), _analysis(name="apart", references=["T3", "T4"])]
        _method(tmp_path, auto_choose_refs=False).estimate(facts, analyses)
        assert EXCLUDE_ROW_COL not in pipeline.calls[0]["scada_df"].columns
        with_t2, without = (run.comparison_exclusions for run in pipeline.runs)
        assert with_t2 is not None
        assert without is not None
        assert list(with_t2["T1"]) == list(pd.date_range(ff.at(1), ff.at(2), freq=ff.TIMEBASE, inclusive="left"))
        assert len(without["T1"]) == 0

    def test_a_subject_switched_more_than_once_is_unplanned(self, tmp_path: Path) -> None:
        rolled_back = ff.modification(timing=[(ff.at(3), "on"), (ff.at(4), "off")])
        (out,) = _method(tmp_path).estimate(ff.facts(changes=[rolled_back]), [_analysis()])
        assert out.per_turbine.drop(columns=["turbine", "placebo", "placebo_for"]).isna().all(axis=None)
        assert any(w.severity == "high" and "switches 'T1' 2 times" in w.message for w in out.warnings)


class TestV0Records:
    def test_roles_take_v0s_names_and_downtime_comes_from_availability(self) -> None:
        records = ff.records().assign(**{ff.COLS.availability: 450.0})
        out = v0_records(records, columns=ff.COLS, timebase=ff.TIMEBASE)
        assert {DataColumns.turbine_name, DataColumns.active_power_mean, DataColumns.pitch_angle_mean} <= set(out)
        assert (out[DataColumns.shutdown_duration] == 150.0).all()
        assert out.index.name == TIMESTAMP_COL
        assert records.index.name is None

    def test_a_missing_availability_counter_gives_a_missing_shutdown_duration(self) -> None:
        records = ff.records()
        records.loc[records.index[0], ff.COLS.availability] = np.nan
        out = v0_records(records, columns=ff.COLS, timebase=ff.TIMEBASE)
        assert out[DataColumns.shutdown_duration].isna().sum() == (records[ff.COLS.availability].isna()).sum() > 0
        assert (out[DataColumns.shutdown_duration].dropna() == 0.0).all()

    def test_the_nacelle_extremes_take_the_yaw_angle_names_v0_filters_on(self) -> None:
        columns = dataclasses.replace(ff.COLS, nacelle_position_min="nac_min", nacelle_position_max="nac_max")
        records = ff.records().assign(nac_min=1.0, nac_max=2.0, ShutdownDuration=0.0)
        out = v0_records(records, columns=columns, timebase=ff.TIMEBASE)
        assert (out[DataColumns.yaw_angle_min] == 1.0).all()
        assert (out[DataColumns.yaw_angle_max] == 2.0).all()

    def test_a_column_already_named_for_v0_is_kept(self) -> None:
        records = ff.records().assign(ActivePowerMean=1.0, ShutdownDuration=0.0)
        out = v0_records(records, columns=ff.COLS, timebase=ff.TIMEBASE)
        assert (out[DataColumns.active_power_mean] == 1.0).all()
        assert ff.COLS.active_power in out.columns

    def test_without_downtime_or_availability_it_raises(self) -> None:
        columns = ff.COLS.__class__(turbine=ff.COLS.turbine, active_power=ff.COLS.active_power)
        with pytest.raises(MethodConfigurationError, match="ShutdownDuration"):
            v0_records(ff.records(), columns=columns, timebase=ff.TIMEBASE)


def _pairs(subjects: list[str], references: list[str], *, uplift: float = 0.02) -> pd.DataFrame:
    rows = [
        {
            "test_wtg": s,
            "ref": r,
            "uplift_frc": uplift,
            "unc_one_sigma_frc": 0.01,
            "pp_valid_hours_pre": 100.0 + i,
            "pp_valid_hours_post": 90.0 + i,
            "mean_power_post": 1000.0,
        }
        for i, (s, r) in enumerate((s, r) for s in subjects for r in references)
    ]
    return pd.DataFrame(rows)


class _Pipeline:
    """v0's pipeline replaced: records what it was given and returns fixed test-reference results."""

    def __init__(
        self,
        monkeypatch: pytest.MonkeyPatch,
        *,
        fails: bool = False,
        unmeasured: str = "",
        refs_tested: bool = False,
        campaign_uplift: float | None = None,
    ) -> None:
        self.refs_tested = refs_tested
        self.campaign_uplift = campaign_uplift
        self.calls: list[dict] = []
        self.runs: list[AssessmentInputs] = []
        self.fails = fails
        self.unmeasured = unmeasured
        monkeypatch.setattr(binned_power_curve.AssessmentInputs, "from_cfg", self.from_cfg)
        monkeypatch.setattr(binned_power_curve, "run_wind_up_analysis", self.run)

    def from_cfg(self, **kwargs: Any) -> AssessmentInputs:  # noqa: ANN401
        self.calls.append(kwargs)
        return AssessmentInputs(
            wf_df=pd.DataFrame(),
            pc_per_ttype={},
            cfg=kwargs["cfg"],
            plot_cfg=kwargs["plot_cfg"],
            pre_post_splitter=PrePostSplitter(cfg=kwargs["cfg"], toggle_df=None),
        )

    def run(self, inputs: AssessmentInputs) -> pd.DataFrame:
        self.runs.append(inputs)
        if self.fails:
            msg = "not enough data"
            raise ValueError(msg)
        cfg = inputs.cfg
        references = [t.name for t in cfg.ref_wtgs]
        pairs = _pairs([t.name for t in cfg.test_wtgs], references)
        if self.refs_tested:
            tested = [_pairs([r], [o for o in references if o != r], uplift=0.001) for r in references]
            pairs = pd.concat([pairs, *tested], ignore_index=True)
        if self.campaign_uplift is not None and cfg.report_campaign_uplift:
            pairs = pairs.assign(uplift_frc_campaign=self.campaign_uplift, unc_one_sigma_frc_campaign=0.01)
        if self.unmeasured == "nan":
            return pairs.assign(uplift_frc=np.nan, unc_one_sigma_frc=np.nan)
        if self.unmeasured == "missing":
            return pairs.drop(columns=["uplift_frc", "unc_one_sigma_frc"])
        return pairs


class TestAnsweringAnalyses:
    def test_mast_wind_and_operating_defaults_fill_missing_turbine_signals(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pipeline = _Pipeline(monkeypatch)
        frame = ff.records().drop(columns=ff.COLS.wind_speed)
        columns = dataclasses.replace(ff.COLS, wind_speed=None)
        times = frame.index.unique()
        mast = NonTurbineMeasurement(
            name="mast",
            latitude=57.5,
            longitude=-3.0,
            records=pd.DataFrame({"speed": np.arange(len(times)), "direction": 220.0}, index=times),
            columns={"wind_speed": "speed", "wind_direction": "direction"},
        )
        facts = ff.facts(frame, columns=columns, non_turbine_measurements=[mast])
        method = _method(tmp_path, turbine_wind_measurement="mast", default_pitch_deg=0, default_gen_rpm=1000)

        method.estimate(facts, [_analysis()])

        converted = pipeline.calls[0]["scada_df"]
        np.testing.assert_array_equal(converted[DataColumns.wind_speed_mean], mast.records["speed"].loc[frame.index])
        assert converted[DataColumns.yaw_angle_mean].eq(220).all()
        assert converted[DataColumns.gen_rpm_mean].eq(1000).all()
        np.testing.assert_array_equal(converted[DataColumns.pitch_angle_mean], frame[ff.COLS.pitch])

    def test_configured_turbine_wind_measurement_must_be_declared(self, tmp_path: Path) -> None:
        method = _method(tmp_path, turbine_wind_measurement="missing mast")
        with pytest.raises(MethodConfigurationError, match="unknown turbine wind measurement 'missing mast'"):
            method.estimate(ff.facts(), [_analysis()])

    def test_one_subject_gives_v0s_combined_uplift_and_sigma(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _Pipeline(monkeypatch)
        (out,) = _method(tmp_path, auto_choose_refs=False).estimate(ff.facts(), [_analysis()])
        assert out.campaign_uplift == pytest.approx(0.02)
        assert np.isfinite(out.campaign_sigma)
        assert np.isnan(out.aep_uplift)
        assert out.per_reference is not None
        assert list(out.per_reference["ref"]) == ["T2", "T3"]
        row = out.per_turbine.iloc[0]
        assert (row["hours_on"], row["hours_off"]) == (90.0, 100.0)
        # the mean over its two pairs of 1000 kW times 90 and 91 h
        assert row["actual_energy"] == pytest.approx(90_500.0)

    def test_a_group_gets_v0s_total_uplift(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        _Pipeline(monkeypatch)
        facts = ff.facts(changes=[ff.permanent(turbines=("T1", "T2"))])
        analysis = _analysis(subjects=["T1", "T2"], references=["T3", "T4"], report="aep")
        (out,) = _method(tmp_path, auto_choose_refs=False).estimate(facts, [analysis])
        assert out.aep_uplift == pytest.approx(0.02)
        assert np.isfinite(out.aep_sigma)
        assert list(out.per_turbine["turbine"]) == ["T1", "T2"]

    def test_a_group_asked_for_its_net_uplift_gets_it_and_no_sigma(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _Pipeline(monkeypatch)
        facts = ff.facts(changes=[ff.permanent(turbines=("T1", "T2"))])
        analysis = _analysis(subjects=["T1", "T2"], references=["T3", "T4"], report="aep", combination="net")
        (out,) = _method(tmp_path, auto_choose_refs=False).estimate(facts, [analysis])
        assert out.aep_uplift == pytest.approx(0.02)
        assert out.aep_uplift == wind_up.combine_subjects(out).aep_uplift
        assert np.isnan(out.aep_sigma)
        assert any(w.severity == "low" and "no sigma for a group's net uplift" in w.message for w in out.warnings)

    @pytest.mark.parametrize("per_turbine_plots", [True, False])
    def test_per_turbine_plots_reach_v0(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *, per_turbine_plots: bool
    ) -> None:
        pipeline = _Pipeline(monkeypatch)
        method = _method(tmp_path, auto_choose_refs=False, per_turbine_plots=per_turbine_plots)
        method.estimate(ff.facts(), [_analysis()])
        assert pipeline.calls[0]["plot_cfg"].skip_per_turbine_plots is not per_turbine_plots

    def test_both_reports_come_from_one_run(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        pipeline = _Pipeline(monkeypatch, campaign_uplift=0.03)
        (out,) = _method(tmp_path, auto_choose_refs=False).estimate(ff.facts(), [_analysis(report=("aep", "campaign"))])
        (run,) = pipeline.runs
        assert (run.cfg.use_lt_distribution, run.cfg.report_campaign_uplift) == (True, True)
        assert (out.aep_uplift, out.campaign_uplift) == pytest.approx((0.02, 0.03))
        assert set(out.per_reference["report"]) == {"aep", "campaign"}
        assert not [c for c in out.per_reference.columns if c.endswith("_campaign")]
        by_report = out.per_reference.groupby("report")["uplift_frc"].first()
        assert by_report.to_dict() == pytest.approx({"aep": 0.02, "campaign": 0.03})

    @pytest.mark.parametrize(("report", "long_term"), [("aep", True), ("campaign", False)])
    def test_one_report_asks_v0_for_that_uplift_alone(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, report: str, *, long_term: bool
    ) -> None:
        pipeline = _Pipeline(monkeypatch)
        _method(tmp_path).estimate(ff.facts(), [_analysis(report=report)])
        (run,) = pipeline.runs
        assert (run.cfg.use_lt_distribution, run.cfg.report_campaign_uplift) == (long_term, False)

    def test_a_pair_without_a_valid_campaign_uplift_is_left_out_of_the_campaign_report(self) -> None:
        pairs = _pairs(["T1"], ["T2", "T3"]).assign(
            uplift_frc_campaign=[0.03, np.nan], unc_one_sigma_frc_campaign=[0.01, 0.01]
        )
        aep = binned_power_curve._report_pairs(pairs, report="aep", both=True)  # noqa: SLF001
        campaign = binned_power_curve._report_pairs(pairs, report="campaign", both=True)  # noqa: SLF001
        assert list(aep["ref"]) == ["T2", "T3"]
        assert list(aep.columns) == list(_pairs(["T1"], ["T2"]).columns)
        assert list(campaign["ref"]) == ["T2"]
        assert campaign["uplift_frc"].tolist() == [0.03]
        assert set(campaign.columns) == set(aep.columns)

    def test_a_run_that_fails_leaves_every_subject_unmeasured(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _Pipeline(monkeypatch, fails=True)
        (out,) = _method(tmp_path).estimate(ff.facts(), [_analysis()])
        assert np.isnan(out.campaign_uplift)
        assert out.per_reference is None
        assert any(w.severity == "high" and "not enough data" in w.message for w in out.warnings)

    @pytest.mark.parametrize("unmeasured", ["nan", "missing"])
    def test_a_run_v0_cannot_combine_keeps_its_test_reference_results(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, unmeasured: str
    ) -> None:
        _Pipeline(monkeypatch, unmeasured=unmeasured)
        (out,) = _method(tmp_path).estimate(ff.facts(), [_analysis()])
        assert np.isnan(out.campaign_uplift)
        assert out.per_reference is not None
        assert list(out.per_reference["ref"]) == ["T2", "T3"]
        assert np.isnan(out.per_turbine.iloc[0]["campaign_uplift"])
        assert any(w.severity == "high" and "could not combine" in w.message for w in out.warnings)

    def test_the_records_reach_v0_without_label_columns_and_analysis_labels_as_comparison_exclusions(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pipeline = _Pipeline(monkeypatch)
        frame = ff.records().assign(flag=lambda f: (f.index >= ff.at(1)) & (f.index < ff.at(2)))
        facts = ff.facts(frame, labels=[Label(name="steered", column="flag")])
        _method(tmp_path).estimate(facts, [_analysis(exclude_labels=["steered"])])
        scada = pipeline.calls[0]["scada_df"]
        assert "flag" not in scada.columns
        assert EXCLUDE_ROW_COL not in scada.columns
        assert scada.index.name == TIMESTAMP_COL
        (run,) = pipeline.runs
        assert run.comparison_exclusions is not None
        assert {s: len(t) for s, t in run.comparison_exclusions.items()} == {"T1": 6}

    def test_the_records_reach_v0_without_the_site_state_column(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pipeline = _Pipeline(monkeypatch)
        frame = ff.records().assign(state=None)
        config = OperatingStateConfig(
            site_state_column="state",
            site_states={"derated": StateValidity(northing=True, waking="part waking", uplift=False)},
        )
        _method(tmp_path).estimate(ff.facts(frame, operating_states=config), [_analysis()])
        assert "state" not in pipeline.calls[0]["scada_df"].columns

    def test_nothing_excluded_adds_no_exclude_row(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        pipeline = _Pipeline(monkeypatch)
        _method(tmp_path).estimate(ff.facts(), [_analysis()])
        assert EXCLUDE_ROW_COL not in pipeline.calls[0]["scada_df"].columns

    def test_the_inputs_come_from_the_facts(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        pipeline = _Pipeline(monkeypatch)
        reanalysis = Reanalysis(name="node", latitude=57.5, longitude=-3.0, records=pd.DataFrame({"x": [1.0]}))
        facts = ff.facts(
            reanalysis=[reanalysis], non_turbine_measurements=[_lidar(wind_speed="ws", wind_direction="wd")]
        )
        _method(tmp_path, to_v0_records=lambda r: r.assign(converted=True)).estimate(facts, [_analysis()])
        call = pipeline.calls[0]
        assert [d.id for d in call["reanalysis_datasets"]] == ["node"]
        assert [d.id for d in call["mast_or_lidar_datasets"]] == ["LiDAR"]
        assert call["scada_df"]["converted"].all()
        metadata = call["metadata_df"]
        assert list(metadata["Name"]) == list(ff.NAMES)
        assert set(metadata["TimeFormat"]) == {"Start"}
        assert set(metadata["TimeSpanMinutes"]) == {10.0}

    def test_a_toggle_hands_v0_the_toggle_frame(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        pipeline = _Pipeline(monkeypatch)
        facts = _toggle_facts()
        _method(tmp_path, options=TOGGLE_OPTIONS).estimate(facts, [_analysis(changes="control", references=["T3"])])
        pd.testing.assert_frame_equal(pipeline.runs[0].pre_post_splitter.toggle_df, ff.toggle_frame())

    def test_the_turbine_table_needs_rotor_diameters(self, tmp_path: Path) -> None:
        facts = ff.facts(turbines=ff.turbine_table().drop(columns="rotor_diameter_m"))
        with pytest.raises(MethodConfigurationError, match="rotor_diameter_m"):
            _method(tmp_path).estimate(facts, [_analysis()])

    def test_without_an_out_dir_a_temp_dir_is_used(self, monkeypatch: pytest.MonkeyPatch) -> None:
        pipeline = _Pipeline(monkeypatch)
        BinnedPowerCurveMethod(options=OPTIONS, turbine_type=TURBINE_TYPE).estimate(ff.facts(), [_analysis()])
        assert pipeline.calls[0]["cfg"].out_dir.exists()

    def test_an_out_dir_gets_the_timeline_and_the_analysis_plans(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _Pipeline(monkeypatch)
        analysis = _analysis()
        _method(tmp_path).estimate(ff.facts(), [analysis])
        assert not pd.read_csv(tmp_path / "timeline.csv").empty
        assert not pd.read_csv(tmp_path / f"{analysis.name}_plans.csv").empty


def test_a_configuration_error_in_a_run_fails_the_call(tmp_path: Path) -> None:
    method = _method(tmp_path, options={**OPTIONS, "years_offset_for_pre_period": 1})
    with pytest.raises(MethodConfigurationError, match="years_offset_for_pre_period"):
        method.estimate(ff.facts(), [_analysis()])


def test_staggered_subjects_are_preprocessed_once_and_compared_per_group(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pipeline = _Pipeline(monkeypatch, refs_tested=True)
    upgrade = Change(name="blades", kind="modification", turbines=("T1", "T2"), timing={"T1": ff.at(2), "T2": ff.at(3)})
    analysis = _analysis(subjects=["T1", "T2"], references=["T3", "T4"])
    (out,) = _method(tmp_path, auto_choose_refs=False).estimate(ff.facts(changes=[upgrade]), [analysis])
    assert len(pipeline.calls) == 1
    assert [[t.name for t in r.cfg.test_wtgs] for r in pipeline.runs] == [["T1"], ["T2"]]
    assert [r.cfg.upgrade_first_dt_utc_start for r in pipeline.runs] == [ff.at(2), ff.at(3)]
    assert set(out.per_reference["plan"]) == {binned_power_curve._plan_label(out.plans[t]) for t in ("T1", "T2")}  # noqa: SLF001
    subjects = out.per_turbine[~out.per_turbine["placebo"]]
    assert list(subjects["turbine"]) == ["T1", "T2"]
    assert subjects["campaign_uplift"].notna().all()
    placebos = out.per_turbine[out.per_turbine["placebo"]]
    assert set(placebos["placebo_for"]) == {"T1", "T2"}
    assert np.isfinite(out.campaign_uplift)


class TestPlacebo:
    def test_a_placebo_reaches_v0_as_a_placebo_toggle_with_its_own_frame(self, tmp_path: Path) -> None:
        reversed_order = ff.toggle_frame().rename(columns={"toggle_on": "toggle_off", "toggle_off": "toggle_on"})
        analysis = _analysis(changes="control", references=["T3", "T4"], placebo_timing={"T3": reversed_order})
        facts = _toggle_facts()
        cfg = _config(_method(tmp_path, options=TOGGLE_OPTIONS), facts, analysis, use_lt_distribution=False)
        assert cfg.toggle is not None
        assert cfg.toggle.placebo_toggle_wtgs == ["T3", "T4"]
        assert cfg.toggle.toggle_file_per_turbine
        index = pd.date_range(ff.START, periods=36, freq=ff.TIMEBASE)
        frame = binned_power_curve._toggle_frame(  # noqa: SLF001
            facts.change("control"), index=index, turbines=ff.NAMES, placebo=analysis.placebo_timing
        )
        assert frame is not None
        pd.testing.assert_frame_equal(frame.loc["T3"], reversed_order, check_names=False, check_like=True)
        pd.testing.assert_frame_equal(frame.loc["T1"], ff.toggle_frame(), check_names=False)
        pd.testing.assert_frame_equal(frame.loc["T4"], ff.toggle_frame(), check_names=False)

    def test_a_placebo_row_is_v0s_placebo_test_and_left_out_of_the_uplift(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        trdf = pd.DataFrame(
            {
                "test_wtg": ["T1", "T1", "T3"],
                "ref": ["T3", "T4", "T4"],
                "pp_valid_hours_post": [10.0, 11.0, 12.0],
                "pp_valid_hours_pre": [9.0, 9.5, 8.0],
            }
        )
        tdf = pd.DataFrame(
            {
                "test_wtg": ["T1", "T3"],
                "is_ref": [False, True],
                "p50_uplift": [0.03, 0.001],
                "sigma": [0.01, 0.02],
                "sigma_test": [0.008, 0.02],
            }
        )
        monkeypatch.setattr(BinnedPowerCurveMethod, "_run", lambda *_a, **k: {r: [(trdf, tdf)] for r in k["reports"]})
        monkeypatch.setattr(binned_power_curve, "_actual_energy", lambda _pairs: 100.0)
        analysis = _analysis(
            changes="control",
            subjects=["T1"],
            references=["T3", "T4"],
            report="campaign",
            placebo_timing={"T3": ff.toggle_frame()},
        )
        (out,) = _method(tmp_path, options=TOGGLE_OPTIONS).estimate(_toggle_facts(), [analysis])
        rows = out.per_turbine.set_index("turbine")
        assert rows["placebo"].tolist() == [False, True]
        assert rows.loc["T3", "campaign_uplift"] == 0.001
        assert rows.loc["T3", "placebo_for"] == "T1"
        assert rows.loc["T1", "campaign_sigma"] == 0.01
        assert out.campaign_uplift == 0.03


class TestReviewedToggleCases:
    def test_a_declared_placebo_v0_could_not_test_stays_a_row_of_nan(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _Pipeline(monkeypatch, fails=True)
        analysis = _analysis(
            changes="control", references=["T3", "T4"], placebo_timing={"T3": ff.toggle_frame()}, report="campaign"
        )
        (out,) = _method(tmp_path, options=TOGGLE_OPTIONS).estimate(_toggle_facts(), [analysis])
        placebos = out.per_turbine[out.per_turbine["placebo"]]
        assert placebos["turbine"].tolist() == ["T3"]
        assert placebos["campaign_uplift"].isna().all()
        assert placebos["placebo_for"].tolist() == ["T1"]

    def test_a_subject_without_a_toggle_leaves_the_others_measured(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _Pipeline(monkeypatch)
        mixed = Change(
            name="control", kind="modification", turbines=("T1", "T2"), timing={"T1": ff.toggle_frame(), "T2": ff.at(3)}
        )
        analysis = _analysis(changes="control", subjects=["T1", "T2"], references=["T3"], mode="toggle")
        (out,) = _method(tmp_path, options=TOGGLE_OPTIONS).estimate(ff.facts(changes=[mixed]), [analysis])
        rows = out.per_turbine.set_index("turbine")
        assert np.isfinite(rows.loc["T1", "campaign_uplift"])
        assert np.isnan(rows.loc["T2", "campaign_uplift"])

    def test_each_group_borrows_its_own_subjects_toggle_for_its_references(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pipeline = _Pipeline(monkeypatch)
        late = ff.toggle_frame(first=12)
        control = Change(
            name="control", kind="modification", turbines=("T1", "T2"), timing={"T1": ff.toggle_frame(), "T2": late}
        )
        analysis = _analysis(changes="control", subjects=["T1", "T2"], references=["T3"])
        _method(tmp_path, options=TOGGLE_OPTIONS).estimate(ff.facts(changes=[control]), [analysis])
        assert len(pipeline.runs) == 2
        frames = {r.cfg.test_wtgs[0].name: r.pre_post_splitter.toggle_df for r in pipeline.runs}
        pd.testing.assert_frame_equal(frames["T1"].loc["T3"], ff.toggle_frame(), check_names=False)
        pd.testing.assert_frame_equal(frames["T2"].loc["T3"], late, check_names=False)

    def test_zero_x_dates_leave_a_toggles_end_alone(self, tmp_path: Path) -> None:
        schedule = ToggleSchedule(period=pd.Timedelta(hours=1))
        trial = Change(
            name="control", kind="modification", turbines=("T1",), timing=[(ff.at(1), schedule), (ff.at(4), "on")]
        )
        options = {**TOGGLE_OPTIONS, "years_offset_for_pre_period": 1}
        analysis = _analysis(changes="control", references=["T3"], period=(None, ff.at(6)))
        cfg = _config(
            _method(tmp_path, options=options), ff.facts(changes=[trial]), analysis, use_lt_distribution=False
        )
        assert cfg.analysis_last_dt_utc_start == ff.at(4) - ff.TIMEBASE


class TestTheHeadlineOverSeveralGroups:
    def test_each_subjects_sigma_is_floored_at_its_groups_reference_sigma(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Pins the headline, and the per-turbine sigmas, of several groups using v0's unfloored ``sigma_test``."""

        def group(subject: str) -> tuple[pd.DataFrame, pd.DataFrame]:
            trdf = pd.DataFrame(
                {"test_wtg": [subject], "ref": ["T3"], "pp_valid_hours_post": [10.0], "pp_valid_hours_pre": [9.0]}
            )
            tdf = pd.DataFrame(
                {
                    "test_wtg": [subject],
                    "is_ref": [False],
                    "p50_uplift": [0.03],
                    "sigma": [0.02],
                    "sigma_test": [0.008],
                    "sigma_ref": [0.02],
                }
            )
            return trdf, tdf

        monkeypatch.setattr(
            BinnedPowerCurveMethod, "_run", lambda *_a, **k: {r: [group("T1"), group("T2")] for r in k["reports"]}
        )
        monkeypatch.setattr(binned_power_curve, "_actual_energy", lambda _pairs: 100.0)
        control = Change(
            name="control",
            kind="modification",
            turbines=("T1", "T2"),
            timing={"T1": ff.toggle_frame(), "T2": ff.toggle_frame(first=12)},
        )
        analysis = _analysis(
            changes="control",
            subjects=["T1", "T2"],
            references=["T3"],
            report="campaign",
            combination="inverse_variance",
        )
        (out,) = _method(tmp_path, options=TOGGLE_OPTIONS).estimate(ff.facts(changes=[control]), [analysis])
        rows = out.per_turbine.set_index("turbine")
        assert rows["campaign_sigma"].tolist() == [0.02, 0.02]
        assert rows["campaign_sigma_test"].tolist() == [0.008, 0.008]
        assert rows["campaign_sigma_ref"].tolist() == [0.02, 0.02]
        combined = wind_up.combine_subjects(out, combination="inverse_variance")
        assert (combined.campaign_uplift, combined.campaign_sigma) == (out.campaign_uplift, out.campaign_sigma)
        assert out.campaign_uplift == pytest.approx(0.03)
        assert out.campaign_sigma == pytest.approx((0.02 / np.sqrt(2) + 0.02) / 2)


class TestPreprocessing:
    def test_it_runs_once_for_every_analysis_and_report(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        pipeline = _Pipeline(monkeypatch)
        analyses = [
            _analysis(report=("aep", "campaign")),
            _analysis(name="later", period=(ff.at(1), ff.at(5))),
        ]
        _method(tmp_path, auto_choose_refs=False).estimate(ff.facts(), analyses)
        assert len(pipeline.calls) == 1
        assert len(pipeline.runs) == 2

    def test_it_covers_the_whole_record_and_names_no_analysis(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        pipeline = _Pipeline(monkeypatch)
        facts = ff.facts()
        _method(tmp_path).estimate(facts, [_analysis(period=(ff.at(1), ff.at(5)))])
        cfg = pipeline.calls[0]["cfg"]
        first, last = facts.records.index.min(), facts.records.index.max()
        assert (cfg.lt_first_dt_utc_start, cfg.analysis_last_dt_utc_start) == (first, last)
        assert (cfg.test_wtgs, cfg.ref_wtgs, cfg.toggle, cfg.prepost) == ([], [], None, None)
        assert cfg.out_dir == tmp_path / binned_power_curve.PREPROCESSING_DIR
        assert len(pipeline.calls[0]["scada_df"]) == len(facts.records)

    def test_a_failure_is_not_retried(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        calls = []

        def fails(**kwargs: Any) -> AssessmentInputs:  # noqa: ANN401
            calls.append(kwargs)
            msg = "no reanalysis covers the records"
            raise ValueError(msg)

        monkeypatch.setattr(binned_power_curve.AssessmentInputs, "from_cfg", fails)
        (out,) = _method(tmp_path).estimate(ff.facts(), [_analysis(report=("aep", "campaign"))])
        assert len(calls) == 1
        messages = [w.message for w in out.warnings if w.severity == "high"]
        assert len(messages) == 2
        assert all("no reanalysis covers the records" in m for m in messages)

    def test_without_north_offsets_a_warning_says_v0_reads_the_positions_as_they_are(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _Pipeline(monkeypatch)
        columns = dataclasses.replace(ff.COLS, nacelle_position="yaw")
        frame = ff.records().assign(yaw=200.0)
        (bare,) = _method(tmp_path).estimate(ff.facts(frame, columns=columns), [_analysis()])
        declared = ff.facts(frame, columns=columns, north_offsets=[("T1", ff.at(0), 3.0)])
        (northed,) = _method(tmp_path).estimate(declared, [_analysis()])
        assert [w.severity for w in bare.warnings if w.step == binned_power_curve.NORTHING_STEP] == ["medium"]
        assert not [w for w in northed.warnings if w.step == binned_power_curve.NORTHING_STEP]
