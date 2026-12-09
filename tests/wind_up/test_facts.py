"""Tests for the wind farm facts and the record labels."""

from __future__ import annotations

import dataclasses
import logging
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest

from wind_up.analysis import AnalysisSpec
from wind_up.change import Change
from wind_up.facts import SIDE_COL, NonTurbineMeasurement, WindFarmFacts
from wind_up.labels import (
    NEITHER,
    NORTHING,
    NORTHING_REASON_COL,
    OFF,
    ON,
    UPLIFT,
    UPLIFT_REASON_COL,
    Label,
    change_state_column,
    settling_reason,
)
from wind_up.operating_state import (
    FULL_DOWNTIME,
    MISSING,
    NORMAL_OPERATION,
    PARTIAL_DOWNTIME,
    STATE_COL,
    STATE_COLUMNS,
    VALID_NORTHING_COL,
    VALID_UPLIFT_COL,
    WAKING,
    WAKING_STATE_COL,
    OperatingStateConfig,
    StateValidity,
    apply_declarations,
    fill_grid,
    label_operating_states,
)
from wind_up.record_selection import ChangedInterval
from wind_up.toggle import ToggleSchedule

from .facts_fixtures import (
    COLS,
    FULL,
    NAMES,
    RATED,
    START,
    TIMEBASE,
    at,
    condition,
    data_issue,
    facts,
    modification,
    permanent,
    records,
    toggle_frame,
    turbine_table,
)

if TYPE_CHECKING:
    from pathlib import Path

INDEX = pd.date_range(START, periods=36, freq=TIMEBASE, tz="UTC")
MINUTES = pd.Timedelta(minutes=1)


def states(upgrade: Change, turbine: str = "T1", index: pd.DatetimeIndex = INDEX) -> list[str]:
    return list(upgrade.states(index, turbine=turbine))


def of(labels: pd.DataFrame, turbine: str) -> pd.DataFrame:
    return labels[labels[COLS.turbine] == turbine]


# ---- WindFarmFacts: declaration -----------------------------------------------------------------


def test_the_facts_freeze_their_collections() -> None:
    made = facts()
    assert isinstance(made.changes, tuple)
    assert isinstance(made.labels, tuple)
    with pytest.raises(dataclasses.FrozenInstanceError):
        made.timebase = pd.Timedelta(hours=1)  # type: ignore[misc]


def test_the_records_need_a_time_index() -> None:
    with pytest.raises(TypeError, match="time index"):
        facts(records().reset_index(drop=True))


def test_the_timebase_is_positive() -> None:
    with pytest.raises(ValueError, match="timebase"):
        facts(timebase=pd.Timedelta(0))


def test_the_records_need_the_turbine_and_power_columns() -> None:
    with pytest.raises(ValueError, match="active_power"):
        facts(records().drop(columns=COLS.active_power))


def test_the_records_need_the_availability_column_the_schema_names() -> None:
    with pytest.raises(ValueError, match="availability"):
        facts(records().drop(columns=COLS.availability))


def test_pitch_outside_a_full_turn_is_blanked_with_a_warning(caplog: pytest.LogCaptureFixture) -> None:
    frame = records()
    frame.iloc[[0, 5, 9], frame.columns.get_loc(COLS.pitch)] = [3.8e12, -360.5, 360.0]
    given = frame.copy()
    with caplog.at_level(logging.WARNING, logger="wind_up.facts"):
        made = facts(frame)
    pitch = made.records[COLS.pitch]
    assert pitch.isna().sum() == 2
    assert np.isnan(pitch.iloc[0])
    assert np.isnan(pitch.iloc[5])
    assert pitch.iloc[9] == 360.0
    pd.testing.assert_frame_equal(frame, given)
    assert "2 record(s)" in caplog.text
    assert "pitch" in caplog.text
    assert "values -360.5 to 3.8e+12 deg" in caplog.text


def test_a_single_blanked_value_is_shown_in_the_warning(caplog: pytest.LogCaptureFixture) -> None:
    frame = records()
    frame.iloc[4, frame.columns.get_loc(COLS.pitch)] = 999.0
    with caplog.at_level(logging.WARNING, logger="wind_up.facts"):
        facts(frame)
    assert "1 record(s)" in caplog.text
    assert "value 999 deg" in caplog.text


def test_pitch_within_a_full_turn_is_kept_without_a_warning(caplog: pytest.LogCaptureFixture) -> None:
    frame = records()
    with caplog.at_level(logging.WARNING, logger="wind_up.facts"):
        made = facts(frame)
    assert made.records is frame
    assert not caplog.records


def test_wind_speed_outside_its_range_is_blanked_and_its_bounds_are_kept() -> None:
    frame = records()
    frame.iloc[[0, 1, 2, 3], frame.columns.get_loc(COLS.wind_speed)] = [-0.1, 0.0, 200.0, 200.1]
    wind_speed = facts(frame).records[COLS.wind_speed]
    assert wind_speed.iloc[:4].isna().tolist() == [True, False, False, True]


EXTRA_COLS = dataclasses.replace(
    COLS, ambient_temp="temp", reactive_power="q", active_power_min="p_min", power_setpoint="setpoint"
)


def test_every_checked_role_is_blanked_outside_its_range(caplog: pytest.LogCaptureFixture) -> None:
    frame = records().assign(temp=10.0, q=0.0, p_min=500.0, setpoint=1.0e9)
    frame.iloc[0, frame.columns.get_loc("temp")] = -100.5
    frame.iloc[1, frame.columns.get_loc("temp")] = 200.0
    frame.iloc[2, frame.columns.get_loc("q")] = -2 * RATED - 1
    frame.iloc[3, frame.columns.get_loc("p_min")] = 2 * RATED + 1
    with caplog.at_level(logging.WARNING, logger="wind_up.facts"):
        made = facts(frame, columns=EXTRA_COLS).records
    assert made["temp"].isna().sum() == 1
    assert np.isnan(made["temp"].iloc[0])
    assert made["q"].isna().sum() == 1
    assert made["p_min"].isna().sum() == 1
    assert not made["setpoint"].isna().any()
    for column in ("temp", "q", "p_min"):
        assert repr(column) in caplog.text
    assert "setpoint" not in caplog.text


def test_a_range_in_rated_power_reads_each_turbines_own_rating() -> None:
    frame = records().assign(q=1500.0)
    made = facts(frame, columns=EXTRA_COLS, turbines=turbine_table(rated_power_kw=[500.0, RATED, RATED, RATED])).records
    blanked = made.loc[made["q"].isna(), COLS.turbine]
    assert set(blanked) == {"T1"}
    assert len(blanked) == len(frame) // len(NAMES)


def test_a_label_needs_its_column_and_its_own_name() -> None:
    with pytest.raises(ValueError, match="in_sector"):
        facts(labels=[Label(name="in sector", column="in_sector")])
    frame = records().assign(a=True)
    with pytest.raises(ValueError, match="its own name"):
        facts(frame, labels=[Label(name="x", column="a"), Label(name="x", column="a")])


@pytest.mark.parametrize("value", [np.nan, "yes", 2])
def test_a_label_column_is_true_or_false_on_every_record(value: object) -> None:
    frame = records().assign(flag=True).astype({"flag": object})
    frame.iloc[0, frame.columns.get_loc("flag")] = value
    with pytest.raises(ValueError, match="true or false on every record"):
        facts(frame, labels=[Label(name="flag", column="flag")])


def test_the_turbine_table_needs_its_columns() -> None:
    with pytest.raises(ValueError, match="rated_power_kw"):
        facts(turbines=turbine_table().drop(columns="rated_power_kw"))


def test_the_turbine_table_names_each_turbine_once() -> None:
    with pytest.raises(ValueError, match="more than once"):
        facts(turbines=turbine_table(("T1", "T2", "T3", "T4", "T4")))


@pytest.mark.parametrize("rated", [0.0, -1.0, np.nan])
def test_every_turbine_needs_a_rated_power(rated: float) -> None:
    with pytest.raises(ValueError, match="rated power"):
        facts(turbines=turbine_table(rated_power_kw=rated))


def test_the_records_hold_only_turbines_of_the_table() -> None:
    with pytest.raises(ValueError, match=r"\['T4'\]"):
        facts(turbines=turbine_table(("T1", "T2", "T3")))


def test_the_facts_need_a_modification_and_each_change_its_own_name() -> None:
    with pytest.raises(ValueError, match="at least one modification"):
        facts(changes=[])
    with pytest.raises(ValueError, match="at least one modification"):
        facts(changes=[data_issue(timing=(at(0), at(1)))])
    with pytest.raises(ValueError, match="its own name"):
        facts(changes=[permanent(), permanent()])


def test_a_change_names_only_turbines_of_the_table() -> None:
    with pytest.raises(ValueError, match=r"\['T9'\]"):
        facts(changes=[permanent(turbines=("T9",))])


def test_an_operating_condition_takes_a_known_state() -> None:
    with pytest.raises(ValueError, match="'paused', which is neither a declared site state nor a generic state"):
        facts(changes=[permanent(), condition(timing=(at(0), at(1)), state="paused")])


@pytest.mark.parametrize(
    "declared",
    [
        {"changes": [permanent(), data_issue(turbines=["T9"], timing=(at(0), at(1)))]},
        {"changes": [permanent(), condition(turbines=["T9"], timing=(at(0), at(1)), state=FULL_DOWNTIME)]},
        {"north_offsets": [("T9", at(0), 3.0)]},
    ],
)
def test_a_declaration_names_only_turbines_of_the_table(declared: dict) -> None:
    with pytest.raises(ValueError, match=r"\['T9'\]"):
        facts(**declared)


def test_a_non_turbine_measurement_cannot_carry_a_turbines_name() -> None:
    mast = NonTurbineMeasurement(name="T1", latitude=57.5, longitude=-3.0, records=pd.DataFrame())
    with pytest.raises(ValueError, match="carry a turbine's name"):
        facts(non_turbine_measurements=[mast])


def test_a_reference_may_be_a_measurement_and_a_subject_may_not() -> None:
    lidar = NonTurbineMeasurement(name="LiDAR", latitude=57.5, longitude=-3.0, records=pd.DataFrame())
    given = facts(non_turbine_measurements=[lidar])
    analysis = AnalysisSpec(name="a", changes="blades", references=["T2", "LiDAR"])
    given.check(analysis)
    assert given.measurement_names == ["LiDAR"]
    assert given.measurement_references(analysis) == ["LiDAR"]
    assert given.turbine_references(analysis) == ["T2"]
    with pytest.raises(ValueError, match="LiDAR"):
        given.check(AnalysisSpec(name="a", changes="blades", subjects=["LiDAR"]))


# ---- WindFarmFacts: lookups ---------------------------------------------------------------------


def test_the_turbine_names_follow_the_table() -> None:
    assert facts().turbine_names == list(NAMES)


def test_the_layout_comes_from_the_turbine_table() -> None:
    layout = facts().layout
    assert list(layout.frame["name"]) == list(NAMES)
    assert layout.distance_m[0, 1] == pytest.approx(500.0, rel=0.01)


def test_a_layout_needs_a_rotor_diameter() -> None:
    with pytest.raises(ValueError, match="rotor_diameter_m"):
        _ = facts(turbines=turbine_table().drop(columns="rotor_diameter_m")).layout


def test_a_turbines_rated_power_is_read_from_the_table() -> None:
    made = facts(turbines=turbine_table(rated_power_kw=[2000.0, 2300.0, 2000.0, 2000.0]))
    assert made.rated_power_kw("T2") == 2300.0
    with pytest.raises(KeyError, match="T9"):
        made.rated_power_kw("T9")


def test_a_change_is_found_by_its_name() -> None:
    issue = data_issue(timing=(at(0), at(1)))
    made = facts(changes=[permanent(), permanent("tune", turbines=("T2",)), issue])
    assert made.change("tune").turbines == ("T2",)
    assert made.modifications == (made.change("blades"), made.change("tune"))
    with pytest.raises(KeyError, match="no change is called 'paint'"):
        made.change("paint")
    with pytest.raises(ValueError, match="is a data_issue, not a modification"):
        made.modification("bad data")


def test_an_analysis_measures_one_modification() -> None:
    made = facts(changes=[permanent(), permanent("tune", turbines=("T2",))])
    assert made.measured(AnalysisSpec(name="a", changes=["tune"])).name == "tune"
    with pytest.raises(ValueError, match="a method measures one modification"):
        made.measured(AnalysisSpec(name="a", changes=["blades", "tune"]))


def test_a_turbines_timeline_holds_every_change_in_date_order() -> None:
    issue = data_issue(timing=(at(1), at(2)))
    iced = condition(name="ice", turbines=["T2"], timing=(at(0), at(1)), state=FULL_DOWNTIME)
    made = facts(changes=[permanent(), issue, iced])
    assert [(e.change, e.start) for e in made.timeline("T1")] == [("blades", at(3)), ("bad data", at(1))][::-1]
    assert [e.change for e in made.timeline("T2")] == ["ice", "bad data"]
    with pytest.raises(KeyError, match="T9"):
        made.timeline("T9")


def test_the_timeline_table_holds_every_turbines_entries_and_is_written_as_a_csv(tmp_path: Path) -> None:
    iced = condition(name="ice", turbines=["T2"], timing=(at(0), at(1)), state=FULL_DOWNTIME)
    made = facts(changes=[permanent(), iced])
    table = made.timeline_table()
    assert list(table.columns) == ["turbine", "change", "kind", "start", "end", "state"]
    assert list(zip(table["turbine"], table["change"], strict=True)) == [("T1", "blades"), ("T2", "ice")]
    path = made.write_timeline(tmp_path / "out")
    assert path == tmp_path / "out" / "timeline.csv"
    assert list(pd.read_csv(path)["state"]) == ["on", FULL_DOWNTIME]


def test_the_validity_table_holds_every_state_and_label_and_is_written_as_a_csv(tmp_path: Path) -> None:
    states = OperatingStateConfig(
        site_state_column="site_state",
        site_states={"test": StateValidity(northing=True, waking=WAKING, uplift=False)},
    )
    frame = records().assign(site_state=None, noisy=False)
    made = facts(frame, operating_states=states, labels=[Label(name="noise", column="noisy", withholds="uplift")])
    table = made.validity_table().set_index("name")
    assert list(table.index) == [MISSING, FULL_DOWNTIME, PARTIAL_DOWNTIME, NORMAL_OPERATION, "test", "noise"]
    assert list(table.loc["test"]) == ["site state", True, WAKING, False]
    assert list(table.loc["noise", ["kind", "northing", "uplift"]]) == ["label", True, False]
    assert pd.isna(table.loc["noise", "waking"])
    assert table.loc[NORMAL_OPERATION, "kind"] == "generic state"
    path = made.write_validity(tmp_path / "out")
    assert path == tmp_path / "out" / "validity.csv"
    assert list(pd.read_csv(path)["name"]) == list(table.index)


def test_facts_with_an_availability_counter_raise_no_warning() -> None:
    assert facts().warnings() == ()


def test_facts_without_an_availability_counter_warn_that_downtime_is_not_labelled() -> None:
    (warning,) = facts(columns=dataclasses.replace(COLS, availability=None)).warnings()
    assert warning.severity == "medium"
    assert "downtime could not be labelled" in warning.message


# ---- WindFarmFacts: record labels ---------------------------------------------------------------


def test_the_record_labels_hold_a_row_per_turbine_and_timestamp() -> None:
    labels = facts().record_labels()
    assert len(labels) == 36 * 4
    assert list(labels.columns) == [
        COLS.turbine,
        *STATE_COLUMNS,
        change_state_column("blades"),
        UPLIFT_REASON_COL,
        NORTHING_REASON_COL,
    ]
    assert labels[COLS.turbine].iloc[:4].tolist() == list(NAMES)
    assert (labels[STATE_COL] == NORMAL_OPERATION).all()
    assert labels[VALID_UPLIFT_COL].all()
    assert (labels[UPLIFT_REASON_COL] == "").all()


def test_a_record_never_supplied_reads_as_missing() -> None:
    frame = records()
    kept = ~((frame[COLS.turbine] == "T2") & (frame.index == INDEX[5]))
    labels = of(facts(frame[kept]).record_labels(), "T2")
    assert len(labels) == 36
    assert labels[STATE_COL].iloc[5] == MISSING
    assert not labels[VALID_UPLIFT_COL].iloc[5]
    assert labels[UPLIFT_REASON_COL].iloc[5] == MISSING


def test_the_operating_states_are_those_of_the_step_two_functions() -> None:
    frame = records()
    frame.loc[(frame[COLS.turbine] == "T3") & (frame.index < at(1)), [COLS.availability, COLS.active_power]] = 0.0
    frame.loc[(frame[COLS.turbine] == "T4") & (frame.index < at(1)), COLS.availability] = FULL / 2
    config = OperatingStateConfig(parked_pitch_above_deg=4.0)
    exclusions = [("T1", at(1), at(2))]
    overrides = [(None, at(2), at(2.5), PARTIAL_DOWNTIME)]
    declared = [
        permanent(),
        data_issue(turbines=["T1"], timing=(at(1), at(2))),
        condition(timing=(at(2), at(2.5)), state=PARTIAL_DOWNTIME),
    ]
    made = facts(frame, operating_states=config, changes=declared)
    expected = apply_declarations(
        label_operating_states(
            fill_grid(frame, turbine_col=COLS.turbine, timebase=TIMEBASE),
            columns=COLS,
            config=config,
            timebase=TIMEBASE,
            rated_power_kw=RATED,
        ),
        turbine_col=COLS.turbine,
        config=config,
        exclusions=exclusions,
        overrides=overrides,
    )
    labels = made.record_labels()
    pd.testing.assert_frame_equal(labels[[COLS.turbine, *STATE_COLUMNS]], expected[[COLS.turbine, *STATE_COLUMNS]])
    assert set(labels[STATE_COL]) == {MISSING, FULL_DOWNTIME, PARTIAL_DOWNTIME, NORMAL_OPERATION}


def test_a_settling_record_keeps_its_upgrade_state_and_is_not_valid_for_uplift_or_northing() -> None:
    control = Change(
        kind="modification",
        name="control",
        turbines=["T1"],
        timing=toggle_frame(block=3, first=6),
        settling_time=5 * MINUTES,
    )
    labels = facts(changes=[control]).record_labels()
    t1, t2 = of(labels, "T1"), of(labels, "T2")
    assert t1[change_state_column("control")].iloc[6:15].tolist() == [OFF] * 3 + [ON] * 3 + [OFF] * 3
    assert t1[VALID_UPLIFT_COL].iloc[6:15].tolist() == [True] * 3 + [False, True, True] * 2
    assert t1[UPLIFT_REASON_COL].iloc[9] == settling_reason("control")
    assert t1[VALID_NORTHING_COL].iloc[6:15].tolist() == [True] * 3 + [False, True, True] * 2
    assert t1[NORTHING_REASON_COL].iloc[12] == settling_reason("control")
    assert t2[VALID_UPLIFT_COL].all()
    assert t2[VALID_NORTHING_COL].all()


def test_a_site_state_is_read_from_its_column() -> None:
    frame = records().assign(site=None)
    frame.loc[frame.index < at(1), "site"] = "noise mode"
    config = OperatingStateConfig(
        site_state_column="site",
        site_states={"noise mode": StateValidity(northing=True, waking="waking", uplift=False)},
    )
    labels = facts(frame, operating_states=config).record_labels()
    early = labels[labels.index < at(1)]
    assert (early[STATE_COL] == "noise mode").all()
    assert not early[VALID_UPLIFT_COL].any()
    assert early[VALID_NORTHING_COL].all()
    assert (early[UPLIFT_REASON_COL] == "noise mode").all()
    assert (early[NORTHING_REASON_COL] == "").all()


def test_a_site_state_only_an_operating_condition_takes_needs_no_column() -> None:
    config = OperatingStateConfig(
        site_states={"controller test": StateValidity(northing=True, waking="waking", uplift=False)}
    )
    test = condition("test", turbines=["T2"], timing=(at(1), at(2)), state="controller test")
    labels = facts(operating_states=config, changes=[permanent(), test]).record_labels()
    inside = ((labels.index >= at(1)) & (labels.index < at(2)) & (labels[COLS.turbine] == "T2")).to_numpy()
    assert (labels.loc[inside, STATE_COL] == "controller test").all()
    assert not labels.loc[inside, VALID_UPLIFT_COL].any()
    assert labels.loc[~inside, VALID_UPLIFT_COL].all()


def test_each_turbine_is_labelled_at_its_own_rated_power() -> None:
    frame = records()
    frame.loc[frame.index == INDEX[4], COLS.active_power] = 4500.0  # out of range at 2000 kW, in range at 3000 kW
    table = turbine_table(rated_power_kw=[2000.0, 3000.0, 2000.0, 3000.0])
    labels = facts(frame, turbines=table).record_labels()
    at_spike = labels[labels.index == INDEX[4]].set_index(COLS.turbine)[STATE_COL]
    assert at_spike.to_dict() == {"T1": MISSING, "T2": NORMAL_OPERATION, "T3": MISSING, "T4": NORMAL_OPERATION}
    assert labels[VALID_UPLIFT_COL].dtype == bool
    assert labels[COLS.turbine].iloc[:4].tolist() == list(NAMES)


def test_without_an_availability_counter_the_states_follow_power_alone() -> None:
    frame = records().drop(columns=COLS.availability)
    frame.loc[(frame[COLS.turbine] == "T1") & (frame.index == INDEX[2]), COLS.active_power] = np.nan
    labels = facts(frame, columns=dataclasses.replace(COLS, availability=None)).record_labels()
    assert of(labels, "T1")[STATE_COL].iloc[2] == MISSING
    assert (labels[STATE_COL] != MISSING).sum() == 36 * 4 - 1
    assert set(labels[STATE_COL]) == {MISSING, NORMAL_OPERATION}


def test_each_upgrade_has_its_state_on_every_record() -> None:
    control = Change(name="control", kind="modification", turbines=["T2", "T3"], timing=toggle_frame(block=3, first=6))
    labels = facts(changes=[permanent(), control]).record_labels()
    assert of(labels, "T1")[change_state_column("blades")].tolist() == [OFF] * 18 + [ON] * 18
    assert of(labels, "T2")[change_state_column("blades")].tolist() == [OFF] * 36
    assert of(labels, "T3")[change_state_column("control")].tolist()[:12] == [OFF] * 9 + [ON] * 3
    assert of(labels, "T1")[change_state_column("control")].tolist() == [OFF] * 36


def test_an_analyst_label_is_carried_under_its_name_and_changes_nothing_by_default() -> None:
    frame = records().assign(in_sector=False)
    frame.loc[frame.index < at(1), "in_sector"] = True
    labels = facts(frame, labels=[Label(name="in sector", column="in_sector")]).record_labels()
    assert labels["in sector"].tolist() == [True] * 24 + [False] * 120
    assert labels["in sector"].dtype == bool
    assert labels[VALID_UPLIFT_COL].all()
    assert labels[VALID_NORTHING_COL].all()


def test_an_analyst_label_is_false_on_a_record_never_supplied() -> None:
    frame = records().assign(in_sector=True)
    kept = ~((frame[COLS.turbine] == "T2") & (frame.index == INDEX[5]))
    labels = of(facts(frame[kept], labels=[Label(name="in sector", column="in_sector")]).record_labels(), "T2")
    assert not labels["in sector"].iloc[5]
    assert labels["in sector"].sum() == 35


def test_a_label_withholding_uplift_leaves_the_operating_and_waking_states_alone() -> None:
    frame = records().assign(curtailed=False)
    frame.loc[(frame[COLS.turbine] == "T1") & (frame.index < at(1)), "curtailed"] = True
    label = Label(name="temporary curtailment", column="curtailed", withholds=frozenset({UPLIFT}))
    labels = of(facts(frame, labels=[label]).record_labels(), "T1")
    assert labels[VALID_UPLIFT_COL].tolist() == [False] * 6 + [True] * 30
    assert labels[UPLIFT_REASON_COL].tolist() == ["temporary curtailment"] * 6 + [""] * 30
    assert (labels[STATE_COL] == NORMAL_OPERATION).all()
    assert (labels[WAKING_STATE_COL] == "waking").all()
    assert labels[VALID_NORTHING_COL].all()


def test_the_reason_names_the_state_and_every_withholding_label() -> None:
    frame = records().assign(a=True, b=True)
    frame.loc[frame[COLS.turbine] == "T1", [COLS.availability, COLS.active_power]] = 0.0
    kinds = [
        Label(name="a", column="a", withholds=frozenset({UPLIFT, NORTHING})),
        Label(name="b", column="b", withholds=frozenset({UPLIFT})),
    ]
    labels = facts(frame, labels=kinds).record_labels()
    assert (of(labels, "T1")[UPLIFT_REASON_COL] == f"{FULL_DOWNTIME}; a; b").all()
    assert (of(labels, "T2")[UPLIFT_REASON_COL] == "a; b").all()
    assert (of(labels, "T2")[NORTHING_REASON_COL] == "a").all()
    assert not labels[VALID_NORTHING_COL].any()


# ---- WindFarmFacts: analyses --------------------------------------------------------------------


def sides(made: WindFarmFacts, analysis: AnalysisSpec, turbine: str = "T1") -> list[str]:
    labels = made.record_labels()
    side = made.comparison_sides(analysis, record_labels=labels)
    assert side.name == SIDE_COL
    return side[(labels[COLS.turbine] == turbine).to_numpy()].tolist()


def test_with_an_open_period_every_record_of_a_subject_is_compared() -> None:
    made = facts()
    analysis = AnalysisSpec(name="blades on T1", changes="blades")
    assert sides(made, analysis) == [OFF] * 18 + [ON] * 18
    assert sides(made, analysis, "T2") == [NEITHER] * 36


def test_a_period_only_restricts_the_records_compared() -> None:
    analysis = AnalysisSpec(name="short", changes="blades", period=(at(2), at(4)))
    assert sides(facts(), analysis) == [NEITHER] * 12 + [OFF] * 6 + [ON] * 6 + [NEITHER] * 12
    assert (
        sides(facts(), AnalysisSpec(name="late", changes="blades", period=(at(4), None))) == [NEITHER] * 24 + [ON] * 12
    )
    assert (
        sides(facts(), AnalysisSpec(name="early", changes="blades", period=(None, at(1)))) == [OFF] * 6 + [NEITHER] * 30
    )


def test_a_toggle_compares_only_the_records_within_its_signal() -> None:
    frame = toggle_frame(n=30, block=3, first=6)
    control = Change(
        kind="modification", name="control", turbines=["T1", "T2"], timing=frame, settling_time=5 * MINUTES
    )
    got = sides(facts(changes=[control]), AnalysisSpec(name="control", changes="control"))
    assert got[:15] == [NEITHER] * 6 + [OFF] * 3 + [ON] * 3 + [OFF] * 3
    assert got[29] in {ON, OFF}
    assert got[30:] == [NEITHER] * 6


def test_a_turbine_in_a_phase_of_neither_state_is_on_no_side() -> None:
    frame = toggle_frame(block=3, first=0)
    control = Change(
        kind="modification",
        name="control",
        turbines=["T1", "T2"],
        timing={"T1": frame, "T2": [(at(0), NEITHER), (at(3), frame)]},
    )
    made = facts(changes=[control])
    analysis = AnalysisSpec(name="control", changes="control")
    assert sides(made, analysis, "T2")[:19] == [NEITHER] * 18 + [OFF]
    assert sides(made, analysis, "T1")[:6] == [OFF] * 3 + [ON] * 3


def test_an_include_label_keeps_only_the_records_holding_it() -> None:
    frame = records().assign(in_sector=False)
    frame.loc[(frame.index >= at(2)) & (frame.index < at(4)), "in_sector"] = True
    made = facts(frame, labels=[Label(name="in sector", column="in_sector")])
    analysis = AnalysisSpec(name="steer", changes="blades", include_labels=["in sector"])
    assert sides(made, analysis) == [NEITHER] * 12 + [OFF] * 6 + [ON] * 6 + [NEITHER] * 12


def test_an_exclude_label_drops_the_records_holding_it() -> None:
    frame = records().assign(in_sector=False)
    frame.loc[(frame.index >= at(2)) & (frame.index < at(4)), "in_sector"] = True
    made = facts(frame, labels=[Label(name="in sector", column="in_sector")])
    analysis = AnalysisSpec(name="not steering", changes="blades", exclude_labels=["in sector"])
    assert sides(made, analysis) == [OFF] * 12 + [NEITHER] * 12 + [ON] * 12


def test_only_the_named_subjects_are_compared() -> None:
    made = facts(changes=[permanent(turbines=("T1", "T2"))])
    analysis = AnalysisSpec(name="one", changes="blades", subjects=["T2"])
    assert made.subjects_of(analysis) == ["T2"]
    assert sides(made, analysis, "T1") == [NEITHER] * 36
    assert sides(made, analysis, "T2") == [OFF] * 18 + [ON] * 18
    assert made.subjects_of(AnalysisSpec(name="all", changes="blades")) == ["T1", "T2"]


def test_an_analysis_names_what_the_facts_hold() -> None:
    frame = records().assign(a=True)
    made = facts(frame, changes=[permanent(turbines=("T1", "T2"))], labels=[Label(name="a", column="a")])
    made.check(AnalysisSpec(name="fine", changes="blades", subjects=["T1"], references=["T3"], include_labels=["a"]))
    with pytest.raises(KeyError, match="no change is called 'paint'"):
        made.check(AnalysisSpec(name="x", changes="paint"))
    with pytest.raises(ValueError, match=r"\['T9'\]"):
        made.check(AnalysisSpec(name="x", changes="blades", references=["T9"]))
    with pytest.raises(ValueError, match="which 'blades' does not affect"):
        made.check(AnalysisSpec(name="x", changes="blades", subjects=["T3"]))
    with pytest.raises(ValueError, match="both subject and reference"):
        made.check(AnalysisSpec(name="x", changes="blades", references=["T2", "T3"]))
    with pytest.raises(ValueError, match=r"names the labels \['b'\]"):
        made.check(AnalysisSpec(name="x", changes="blades", exclude_labels=["b"]))


def test_the_named_references_are_the_candidates() -> None:
    analysis = AnalysisSpec(name="x", changes="blades", references=["T4", "T3"])
    assert facts().references_of(analysis) == ["T4", "T3"]


def test_by_default_every_unchanged_turbine_is_a_candidate_reference() -> None:
    assert facts().references_of(AnalysisSpec(name="x", changes="blades")) == ["T2", "T3", "T4"]


def test_a_turbine_upgraded_long_before_can_be_a_reference() -> None:
    earlier = Change(name="aero", kind="modification", turbines=["T2"], timing=START - pd.Timedelta(days=400))
    during = Change(name="paint", kind="modification", turbines=["T3"], timing=at(2))
    made = facts(changes=[permanent(), earlier, during])
    assert made.references_of(AnalysisSpec(name="x", changes="blades")) == ["T2", "T4"]


def test_a_turbine_in_neither_state_is_not_a_default_reference() -> None:
    paused = modification("pause", turbines=["T4"], timing=[(at(1), NEITHER), (at(2), OFF)])
    made = facts(changes=[permanent(), paused])
    assert made.references_of(AnalysisSpec(name="x", changes="blades")) == ["T2", "T3"]


def test_a_change_outside_the_period_does_not_rule_a_reference_out() -> None:
    during = Change(name="paint", kind="modification", turbines=["T3"], timing=at(2))
    made = facts(changes=[permanent(), during])
    analysis = AnalysisSpec(name="x", changes="blades", period=(at(2.5), at(5)))
    assert made.references_of(analysis) == ["T2", "T3", "T4"]


# ---- WindFarmFacts: changed turbines ------------------------------------------------------------

SPAN = (at(0), at(6))
EVERYWHERE = (ChangedInterval(None, None, None),)


def changed(made: WindFarmFacts, *, subject: str = "T1", near: pd.Timedelta | None = None) -> dict:
    analysis = AnalysisSpec(name="x", changes="blades")
    if near is None:
        return made.changed_turbines(analysis, subject=subject, span=SPAN)
    return made.changed_turbines(analysis, subject=subject, span=SPAN, near=near)


def test_the_subject_counts_as_changed_throughout() -> None:
    assert changed(facts()) == {"T1": EVERYWHERE}


def test_a_change_near_the_subjects_counts_throughout() -> None:
    made = facts(changes=[permanent(), Change(name="paint", kind="modification", turbines=["T3"], timing=at(2))])
    assert changed(made) == {"T1": EVERYWHERE, "T3": EVERYWHERE}


def test_a_change_far_from_the_subjects_counts_from_its_start_or_until_its_end() -> None:
    later = Change(name="paint", kind="modification", turbines=["T3"], timing=at(5))
    earlier = Change(name="seal", kind="modification", turbines=["T4"], installation_windows={"T4": [(at(0.5), at(1))]})
    made = facts(changes=[permanent(), later, earlier])
    got = changed(made, near=pd.Timedelta(hours=1))
    assert got["T3"] == (ChangedInterval(at(5), None, None),)
    assert got["T4"] == (ChangedInterval(None, at(1), None),)


def test_a_change_outside_the_span_does_not_count() -> None:
    made = facts(changes=[permanent(), Change(name="aero", kind="modification", turbines=["T2"], timing=at(-48))])
    assert changed(made) == {"T1": EVERYWHERE}


def test_a_turbine_in_neither_state_counts_as_changed_only_while_it_is() -> None:
    paused = modification(
        "pause",
        turbines=["T4", "T2"],
        timing={"T4": [(at(1), NEITHER), (at(2), OFF)], "T2": [(at(7), NEITHER), (at(8), OFF)]},
    )
    got = changed(facts(changes=[permanent(), paused]))
    assert got == {"T1": EVERYWHERE, "T4": (ChangedInterval(at(1), at(2), None),)}


def test_a_switch_to_on_or_off_is_a_change_window() -> None:
    trial = modification("trial", turbines=["T3"], timing=[(at(4), ON), (at(5), OFF)])
    got = changed(facts(changes=[permanent(), trial]), near=pd.Timedelta(minutes=30))
    assert got["T3"] == (ChangedInterval(at(4), None, None), ChangedInterval(at(5), None, None))


def test_a_change_counts_only_upwind_of_the_turbines_within_its_reach() -> None:
    paint = Change(name="paint", kind="modification", turbines=["T3"], timing=at(2), wake_reach_d=6.0)
    held = permanent(wake_reach_d=6.0)
    paused = modification("pause", turbines=["T4"], timing=[(at(1), NEITHER), (at(2), OFF)], wake_reach_d=6.0)
    got = changed(facts(changes=[held, paint, paused]))
    assert got["T1"] == (ChangedInterval(None, None, frozenset({"T2"})),)
    assert got["T3"] == (ChangedInterval(None, None, frozenset({"T2", "T4"})),)
    assert got["T4"] == (ChangedInterval(at(1), at(2), frozenset({"T3"})),)


def test_another_subject_of_a_toggle_counts_throughout() -> None:
    control = Change(name="blades", kind="modification", turbines=["T1", "T2"], timing=toggle_frame(block=3, first=6))
    assert changed(facts(changes=[control])) == {"T1": EVERYWHERE, "T2": EVERYWHERE}


def test_a_schedule_without_a_start_changes_at_the_first_record() -> None:
    schedule = ToggleSchedule(period=pd.Timedelta(hours=1))
    control = Change(name="blades", kind="modification", turbines=["T1", "T2"], timing=schedule)
    assert control.change_windows("T2", first_record=at(0)) == [(at(0), at(0))]
    assert changed(facts(changes=[control])) == {"T1": EVERYWHERE, "T2": EVERYWHERE}


def test_the_change_windows_hold_the_changeover_and_the_other_installation_windows() -> None:
    upgrade = permanent(installation_windows={"T1": [(at(0.5), at(1)), (at(2.5), at(3.5))]})
    assert upgrade.change_windows("T1", first_record=at(0)) == [(at(0.5), at(1)), (at(2.5), at(3.5))]
    assert upgrade.change_windows("T2", first_record=at(0)) == []


def test_only_a_turbine_that_received_the_upgrade_can_be_measured() -> None:
    with pytest.raises(ValueError, match="'blades' does not affect 'T2'"):
        changed(facts(), subject="T2")


def test_each_subject_is_compared_within_its_own_span() -> None:
    late = toggle_frame(first=6)
    late.iloc[:12] = False
    upgrade = Change(
        kind="modification", name="control", turbines=["T1", "T2"], timing={"T1": toggle_frame(first=6), "T2": late}
    )
    made = facts(changes=[upgrade])
    analysis = AnalysisSpec(name="a", changes="control", references=["T3", "T4"])
    assert sides(made, analysis, "T1")[6:9] == [OFF] * 3
    assert sides(made, analysis, "T2")[:12] == [NEITHER] * 12
    assert sides(made, analysis, "T2")[12:15] == [OFF] * 3


# ---- WindFarmFacts: placebo timing --------------------------------------------------------------


def placebo_facts() -> WindFarmFacts:
    return facts(changes=[Change(name="control", kind="modification", turbines=["T1"], timing=toggle_frame())])


def test_a_placebo_turbines_side_follows_its_placebo_timing() -> None:
    made = placebo_facts()
    reversed_order = toggle_frame().rename(columns={"toggle_on": "toggle_off", "toggle_off": "toggle_on"})
    analysis = AnalysisSpec(name="a", changes="control", placebo_timing={"T3": reversed_order})
    assert sides(made, analysis, "T1")[6:12] == [OFF] * 3 + [ON] * 3
    assert sides(made, analysis, "T3")[:12] == [NEITHER] * 6 + [ON] * 3 + [OFF] * 3
    assert sides(made, analysis, "T2") == [NEITHER] * 36
    placebo = made.placebo_change(analysis, turbine="T3")
    assert placebo.turbines == ("T3",)
    assert placebo.cycle == made.change("control").cycle


def test_a_placebo_turbine_counts_its_own_toggle_start_as_its_change() -> None:
    made = placebo_facts()
    analysis = AnalysisSpec(name="a", changes="control", placebo_timing={"T3": toggle_frame()})
    changed = made.changed_turbines(analysis, subject="T3", span=(at(0), at(6)))
    assert "T3" in changed


@pytest.mark.parametrize(
    ("upgrade", "analysis", "match"),
    [
        (permanent(), AnalysisSpec(name="a", changes="blades", placebo_timing={"T3": toggle_frame()}), "for a toggle"),
        (
            Change(name="control", kind="modification", turbines=["T1"], timing=toggle_frame()),
            AnalysisSpec(
                name="a", changes="control", subjects=["T1"], references=["T2"], placebo_timing={"T3": toggle_frame()}
            ),
            "not among its turbine references",
        ),
        (
            Change(name="control", kind="modification", turbines=["T1", "T3"], timing=toggle_frame()),
            AnalysisSpec(name="a", changes="control", subjects=["T1"], placebo_timing={"T3": toggle_frame()}),
            "which 'control' affects",
        ),
    ],
)
def test_a_placebo_must_be_a_reference_of_a_toggle_it_did_not_receive(
    upgrade: Change, analysis: AnalysisSpec, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        facts(changes=[upgrade]).check(analysis)


def test_a_placebo_cannot_be_a_non_turbine_measurement() -> None:
    lidar = NonTurbineMeasurement(name="LiDAR", latitude=57.5, longitude=-3.0, records=pd.DataFrame())
    given = facts(
        changes=[Change(name="control", kind="modification", turbines=["T1"], timing=toggle_frame())],
        non_turbine_measurements=[lidar],
    )
    analysis = AnalysisSpec(
        name="a",
        changes="control",
        subjects=["T1"],
        references=["T2", "LiDAR"],
        placebo_timing={"LiDAR": toggle_frame()},
    )
    with pytest.raises(ValueError, match=r"\['LiDAR'\], which are not among its turbine references"):
        given.check(analysis)


def test_a_frame_without_a_cycle_or_without_switches_gives_no_warning() -> None:
    assert (
        Change(name="control", kind="modification", turbines=["T1"], timing=toggle_frame(block=40, first=6)).warnings()
        == ()
    )
    stuck = toggle_frame()
    stuck["toggle_on"], stuck["toggle_off"] = True, False
    upgrade = Change(
        kind="modification", name="control", turbines=["T1"], timing=stuck, toggle_cycle=pd.Timedelta(hours=1)
    )
    assert upgrade.warnings() == ()


def test_a_data_issue_withholding_northing_leaves_its_records_valid_for_uplift() -> None:
    yaw = data_issue(name="yaw spikes", turbines=["T2"], timing=(at(1), at(2)), withholds="northing")
    labels = of(facts(changes=[permanent(), yaw]).record_labels(), "T2")
    inside = (labels.index >= at(1)) & (labels.index < at(2))
    assert labels[VALID_UPLIFT_COL].all()
    assert not labels.loc[inside, VALID_NORTHING_COL].any()
    assert labels.loc[~inside, VALID_NORTHING_COL].all()
    assert set(labels.loc[inside, NORTHING_REASON_COL]) == {"yaw spikes"}
    assert set(labels[STATE_COL]) == {NORMAL_OPERATION}


def test_a_data_issue_withholding_everything_reads_as_missing() -> None:
    labels = of(facts(changes=[permanent(), data_issue(turbines=["T2"], timing=(at(1), at(2)))]).record_labels(), "T2")
    inside = (labels.index >= at(1)) & (labels.index < at(2))
    assert set(labels.loc[inside, STATE_COL]) == {MISSING}
    assert labels.loc[~inside, VALID_UPLIFT_COL].all()
    assert set(labels.loc[inside, UPLIFT_REASON_COL]) == {f"{MISSING}; bad data"}
    assert set(labels.loc[inside, NORTHING_REASON_COL]) == {f"{MISSING}; bad data"}


def test_an_operating_conditions_records_take_its_state_and_its_validity() -> None:
    config = OperatingStateConfig(
        site_state_column="site",
        site_states={"curtailed": StateValidity(northing=True, waking="part waking", uplift=False)},
    )
    curtailed = condition(turbines=["T3"], timing=(at(1), at(2)), state="curtailed")
    made = facts(records().assign(site=None), operating_states=config, changes=[permanent(), curtailed])
    labels = of(made.record_labels(), "T3")
    inside = (labels.index >= at(1)) & (labels.index < at(2))
    assert set(labels.loc[inside, STATE_COL]) == {"curtailed"}
    assert not labels.loc[inside, VALID_UPLIFT_COL].any()
    assert labels.loc[inside, VALID_NORTHING_COL].all()
    assert set(labels.loc[inside, UPLIFT_REASON_COL]) == {"curtailed"}
