"""Tests for the changes: modifications, operating conditions and data issues."""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from wind_up.change import EPOCH, Change, TimelineEntry
from wind_up.labels import (
    NEITHER,
    OFF,
    ON,
)
from wind_up.toggle import ToggleSchedule

from .facts_fixtures import (
    COLS,
    START,
    TIMEBASE,
    at,
    condition,
    data_issue,
    facts,
    modification,
    permanent,
    toggle_frame,
)

INDEX = pd.date_range(START, periods=36, freq=TIMEBASE, tz="UTC")
MINUTES = pd.Timedelta(minutes=1)


def states(upgrade: Change, turbine: str = "T1", index: pd.DatetimeIndex = INDEX) -> list[str]:
    return list(upgrade.states(index, turbine=turbine))


def of(labels: pd.DataFrame, turbine: str) -> pd.DataFrame:
    return labels[labels[COLS.turbine] == turbine]


# ---- Change: declaration -----------------------------------------------------------------------


def test_an_upgrade_needs_a_name() -> None:
    with pytest.raises(ValueError, match="needs a name"):
        permanent(name=" ")


@pytest.mark.parametrize("turbines", [(), ("T1", "T1")])
def test_an_upgrade_needs_turbines_each_named_once(turbines: tuple[str, ...]) -> None:
    with pytest.raises(ValueError, match="at least one turbine"):
        permanent(turbines=turbines)


def test_an_upgrade_declares_at_most_one_of_expected_uplift_and_reach() -> None:
    with pytest.raises(ValueError, match="at most one"):
        permanent(expected_uplift=0.03, wake_reach_d=8.0)


def test_the_reach_is_declared_or_follows_from_the_expected_uplift() -> None:
    assert permanent().reach_d is None
    assert permanent(wake_reach_d=6.0).reach_d == 6.0
    assert permanent(expected_uplift=0.05).reach_d == pytest.approx(12.0)


def test_an_installation_window_belongs_to_a_turbine_of_the_upgrade() -> None:
    with pytest.raises(ValueError, match="which it does not affect"):
        permanent(installation_windows={"T2": [(at(1), at(2))]})


def test_a_window_cannot_end_before_it_starts() -> None:
    with pytest.raises(ValueError, match="ends before it starts"):
        permanent(installation_windows={"T1": [(at(2), at(1))]})
    with pytest.raises(ValueError, match="ends before it starts"):
        Change(name="ice", kind="operating_condition", turbines=["T1"], timing=(at(2), at(1)), operating_state="icing")


def test_installation_windows_of_a_turbine_do_not_overlap() -> None:
    with pytest.raises(ValueError, match="overlapping installation windows"):
        permanent(installation_windows={"T1": [(at(1), at(3)), (at(2), at(4))]})


def test_a_phase_names_a_modification_state_or_a_toggle() -> None:
    with pytest.raises(ValueError, match="a phase's state is one of"):
        modification(timing=[(at(1), "paused")])


def test_settling_is_for_a_toggle_and_never_negative() -> None:
    with pytest.raises(ValueError, match="settling_time"):
        permanent(settling_time=5 * MINUTES)
    with pytest.raises(ValueError, match="settling_time"):
        Change(name="control", kind="modification", turbines=["T1"], timing=toggle_frame(), settling_time=-MINUTES)


def test_every_turbine_of_a_modification_needs_a_timing_or_an_installation_window() -> None:
    with pytest.raises(ValueError, match=r"gives a timing for \['T1'\], not its turbines"):
        Change(name="blades", kind="modification", turbines=["T1", "T2"], timing={"T1": at(3)})
    with pytest.raises(ValueError, match="no date, phases or installation window for 'T2'"):
        Change(name="blades", kind="modification", turbines=["T1", "T2"], installation_windows={"T1": [(at(1), at(2))]})


def test_a_toggle_frame_needs_its_two_columns() -> None:
    with pytest.raises(ValueError, match="toggle_df must have columns"):
        Change(name="control", kind="modification", turbines=["T1"], timing=toggle_frame().drop(columns="toggle_off"))


def test_the_mode_follows_the_timing() -> None:
    assert permanent().mode == "prepost"
    assert Change(name="control", kind="modification", turbines=["T1"], timing=toggle_frame()).mode == "toggle"
    assert (
        Change(
            kind="modification", name="control", turbines=["T1"], timing=ToggleSchedule(period=pd.Timedelta(hours=1))
        ).mode
        == "toggle"
    )


# ---- Change: changeover and span ---------------------------------------------------------------


def test_the_changeover_of_a_dated_upgrade_is_its_date() -> None:
    assert permanent().changeover("T1") == (at(3), at(3))
    per_turbine = Change(name="blades", kind="modification", turbines=["T1", "T2"], timing={"T1": at(2), "T2": at(4)})
    assert per_turbine.changeover("T2") == (at(4), at(4))


def test_the_changeover_widens_to_the_installation_window_holding_the_date() -> None:
    upgrade = permanent(installation_windows={"T1": [(at(0.5), at(1)), (at(2.5), at(3.5))]})
    assert upgrade.changeover("T1") == (at(2.5), at(3.5))


def test_the_changeover_of_an_undated_upgrade_is_the_envelope_of_its_windows() -> None:
    upgrade = Change(
        kind="modification",
        name="blades",
        turbines=["T1"],
        installation_windows={"T1": [(at(1), at(2)), (at(3), at(4))]},
    )
    assert upgrade.changeover("T1") == (at(1), at(4))


def test_a_toggle_or_another_turbine_has_no_changeover() -> None:
    with pytest.raises(ValueError, match="no single changeover"):
        permanent().changeover("T2")
    with pytest.raises(ValueError, match="no single changeover"):
        Change(name="control", kind="modification", turbines=["T1"], timing=toggle_frame()).changeover("T1")


def test_the_signal_span_of_a_frame_runs_from_its_first_to_its_last_stated_record() -> None:
    frame = toggle_frame()
    frame.iloc[-2:] = False
    assert Change(name="control", kind="modification", turbines=["T1"], timing=frame).signal_span() == (
        INDEX[6],
        INDEX[-3],
    )


def test_the_signal_span_of_a_schedule_starts_at_its_start_and_stays_open() -> None:
    schedule = ToggleSchedule(period=pd.Timedelta(hours=1), start=at(1))
    assert Change(name="control", kind="modification", turbines=["T1"], timing=schedule).signal_span() == (at(1), None)


def test_a_frame_that_never_states_on_or_off_has_an_open_span() -> None:
    frame = toggle_frame()
    frame[:] = False
    assert Change(name="control", kind="modification", turbines=["T1"], timing=frame).signal_span() == (None, None)


def test_a_permanent_upgrade_has_no_signal_span() -> None:
    with pytest.raises(ValueError, match="not a toggle"):
        permanent().signal_span()


# ---- Change: states ----------------------------------------------------------------------------


def test_a_permanent_upgrade_is_off_before_its_date_and_on_from_it() -> None:
    assert states(permanent()) == [OFF] * 18 + [ON] * 18


def test_a_turbine_that_did_not_receive_the_upgrade_is_off() -> None:
    assert states(permanent(), "T2") == [OFF] * 36


def test_an_installation_window_is_in_neither_state() -> None:
    upgrade = permanent(installation_windows={"T1": [(at(2.5), at(3.5))]})
    assert states(upgrade) == [OFF] * 15 + [NEITHER] * 6 + [ON] * 15


def test_an_undated_upgrade_is_in_neither_state_from_its_first_window_to_its_last() -> None:
    upgrade = Change(
        kind="modification",
        name="blades",
        turbines=["T1"],
        installation_windows={"T1": [(at(1), at(2)), (at(3), at(4))]},
    )
    assert states(upgrade) == [OFF] * 6 + [NEITHER] * 18 + [ON] * 12


def test_each_phase_holds_its_state_until_the_next() -> None:
    paused = modification(timing=[(at(3), ON), (at(4), NEITHER), (at(5), ON)])
    assert states(paused) == [OFF] * 18 + [ON] * 6 + [NEITHER] * 6 + [ON] * 6


def test_phases_given_per_turbine() -> None:
    upgrade = modification(turbines=["T1", "T2"], timing={"T1": at(3), "T2": [(at(0), NEITHER), (at(1), OFF)]})
    assert states(upgrade) == [OFF] * 18 + [ON] * 18
    assert states(upgrade, "T2") == [NEITHER] * 6 + [OFF] * 30


def test_a_toggle_frame_is_off_before_it_starts_then_follows_the_signal() -> None:
    upgrade = Change(name="control", kind="modification", turbines=["T1"], timing=toggle_frame(block=3, first=6))
    assert states(upgrade)[:15] == [OFF] * 6 + [OFF] * 3 + [ON] * 3 + [OFF] * 3
    assert states(upgrade, "T2") == [OFF] * 36


def test_a_toggle_frame_is_in_neither_state_where_it_states_none_or_has_no_record() -> None:
    frame = toggle_frame(n=24)
    frame.iloc[12:15] = False
    upgrade = Change(name="control", kind="modification", turbines=["T1"], timing=frame)
    got = states(upgrade)
    assert got[12:15] == [NEITHER] * 3
    assert got[24:] == [NEITHER] * 12
    earlier = pd.date_range(START - pd.Timedelta(hours=1), periods=3, freq=TIMEBASE, tz="UTC")
    assert states(upgrade, index=earlier) == [OFF] * 3


def test_a_toggle_frame_that_never_states_on_or_off_is_in_neither_state() -> None:
    frame = toggle_frame()
    frame[:] = False
    assert states(Change(name="control", kind="modification", turbines=["T1"], timing=frame)) == [NEITHER] * 36


def settling(upgrade: Change, turbine: str = "T1", index: pd.DatetimeIndex = INDEX) -> list[bool]:
    return [bool(v) for v in upgrade.settling(index, turbine=turbine)]


def test_settling_marks_the_records_after_each_change_and_leaves_their_state() -> None:
    frame = toggle_frame(block=3, first=6)
    short = Change(name="control", kind="modification", turbines=["T1"], timing=frame, settling_time=5 * MINUTES)
    longer = Change(name="control", kind="modification", turbines=["T1"], timing=frame, settling_time=15 * MINUTES)
    # the first change is off to on at record 9; the start of the signal at record 6 is not a change
    assert settling(short)[6:15] == [False] * 3 + [True, False, False] + [True, False, False]
    assert settling(longer)[6:15] == [False] * 3 + [True, True, False] + [True, True, False]
    assert states(longer)[6:15] == [OFF] * 3 + [ON] * 3 + [OFF] * 3


def test_settling_follows_a_change_between_adjacent_records_only() -> None:
    frame = toggle_frame(block=3, first=6)
    frame.iloc[9] = False  # the first on record states neither, so on is reached from neither
    upgrade = Change(name="control", kind="modification", turbines=["T1"], timing=frame, settling_time=5 * MINUTES)
    assert settling(upgrade)[6:13] == [False] * 3 + [False, False, False] + [True]
    assert states(upgrade)[6:13] == [OFF] * 3 + [NEITHER, ON, ON] + [OFF]


def test_settling_is_only_on_the_upgrades_turbines() -> None:
    frame = toggle_frame(block=3, first=6)
    upgrade = Change(name="control", kind="modification", turbines=["T1"], timing=frame, settling_time=5 * MINUTES)
    assert not any(settling(upgrade, "T2"))
    assert not any(settling(Change(name="control", kind="modification", turbines=["T1"], timing=frame)))
    assert not any(settling(permanent()))


def test_a_schedule_is_off_before_its_start_then_alternates() -> None:
    schedule = ToggleSchedule(period=pd.Timedelta(hours=1), start=at(1))
    upgrade = Change(name="control", kind="modification", turbines=["T1"], timing=schedule)
    assert states(upgrade)[:18] == [OFF] * 6 + [OFF] * 3 + [ON] * 3 + [OFF] * 3 + [ON] * 3


def test_settling_on_a_schedule_follows_each_change_after_the_first_block() -> None:
    schedule = ToggleSchedule(period=pd.Timedelta(hours=1), start=at(1))
    upgrade = Change(name="control", kind="modification", turbines=["T1"], timing=schedule, settling_time=10 * MINUTES)
    assert settling(upgrade)[:18] == [False] * 9 + [True, False, False] * 3
    assert states(upgrade)[:18] == [OFF] * 9 + [ON] * 3 + [OFF] * 3 + [ON] * 3


def test_a_schedule_without_a_start_alternates_from_the_first_timestamp() -> None:
    schedule = ToggleSchedule(period=pd.Timedelta(hours=1))
    upgrade = Change(name="control", kind="modification", turbines=["T1"], timing=schedule, settling_time=10 * MINUTES)
    assert states(upgrade)[:9] == [OFF] * 3 + [ON] * 3 + [OFF] * 3
    assert settling(upgrade)[:9] == [False] * 3 + [True, False, False] * 2
    assert states(upgrade, index=INDEX[:0]) == []
    assert settling(upgrade, index=INDEX[:0]) == []


def test_settling_changes_nothing_on_a_signal_that_never_changes() -> None:
    frame = toggle_frame(block=40, first=6)
    upgrade = Change(name="control", kind="modification", turbines=["T1"], timing=frame, settling_time=5 * MINUTES)
    assert states(upgrade) == [OFF] * 36
    assert not any(settling(upgrade))


# ---- Change: toggle cycle and datum ------------------------------------------------------------


def test_a_schedules_cycle_and_datum_are_its_period_and_start() -> None:
    schedule = ToggleSchedule(period=pd.Timedelta(hours=1), start=at(1))
    upgrade = Change(name="control", kind="modification", turbines=["T1"], timing=schedule)
    assert upgrade.cycle == pd.Timedelta(hours=1)
    assert upgrade.datum(first_record=at(0)) == at(1)
    open_ended = Change(
        kind="modification", name="control", turbines=["T1"], timing=ToggleSchedule(period=pd.Timedelta(hours=1))
    )
    assert open_ended.datum(first_record=at(0)) == at(0)


def test_a_frames_cycle_is_inferred_from_its_runs_and_its_datum_is_the_unix_epoch() -> None:
    upgrade = Change(name="control", kind="modification", turbines=["T1"], timing=toggle_frame(block=3, first=6))
    assert upgrade.cycle == pd.Timedelta(hours=1)
    assert upgrade.datum(first_record=at(0)) == EPOCH.tz_localize("UTC")
    naive = toggle_frame(block=3, first=6).tz_localize(None)
    assert Change(name="control", kind="modification", turbines=["T1"], timing=naive).datum(first_record=at(0)) == EPOCH


def test_a_declared_cycle_and_datum_are_used_as_given() -> None:
    upgrade = Change(
        kind="modification",
        name="control",
        turbines=["T1"],
        timing=toggle_frame(block=3, first=6),
        toggle_cycle=pd.Timedelta(hours=1),
        toggle_datum=at(-0.5),
    )
    assert upgrade.cycle == pd.Timedelta(hours=1)
    assert upgrade.datum(first_record=at(0)) == at(-0.5)


def test_a_declared_cycle_that_disagrees_with_a_schedule_raises() -> None:
    with pytest.raises(ValueError, match="disagrees with the toggle schedule"):
        Change(
            kind="modification",
            name="control",
            turbines=["T1"],
            timing=ToggleSchedule(period=pd.Timedelta(hours=1)),
            toggle_cycle=pd.Timedelta(hours=2),
        )


def shuffled_frame(orders: str) -> pd.DataFrame:
    """A toggle frame of half-hour slots from ``START``: each character a slot, ``1`` on and ``0`` off."""
    states = np.repeat([c == "1" for c in orders], 3)
    index = pd.date_range(START, periods=len(states), freq=TIMEBASE, tz="UTC")
    return pd.DataFrame({"toggle_on": states, "toggle_off": ~states}, index=index)


def cycle_warnings(upgrade: Change) -> list[str]:
    return [w.message for w in upgrade.warnings()]


def test_a_declared_cycle_wins_over_the_frames_runs() -> None:
    frame = shuffled_frame("100110011001")
    inferred = Change(name="control", kind="modification", turbines=["T1"], timing=frame)
    assert inferred.cycle == pd.Timedelta(hours=2)
    declared = Change(
        kind="modification", name="control", turbines=["T1"], timing=frame, toggle_cycle=pd.Timedelta(hours=1)
    )
    assert declared.cycle == pd.Timedelta(hours=1)
    assert cycle_warnings(declared) == []


def test_switches_on_the_half_cycle_grid_give_no_warning() -> None:
    assert cycle_warnings(Change(name="control", kind="modification", turbines=["T1"], timing=toggle_frame())) == []


def test_a_stuck_signal_gives_no_warning() -> None:
    frame = shuffled_frame("101111101010")
    upgrade = Change(
        kind="modification", name="control", turbines=["T1"], timing=frame, toggle_cycle=pd.Timedelta(hours=1)
    )
    assert cycle_warnings(upgrade) == []


def test_a_cycle_or_datum_that_misses_the_switches_is_a_medium_warning() -> None:
    frame = shuffled_frame("100110011001")
    (inferred,) = Change(name="control", kind="modification", turbines=["T1"], timing=frame).warnings()
    assert inferred.severity == "medium"
    assert "6 of 6 switches" in inferred.message
    assert "half-cycle grid of its 0 days 02:00:00 cycle" in inferred.message
    shifted = Change(
        kind="modification",
        name="control",
        turbines=["T1"],
        timing=toggle_frame(),
        toggle_cycle=pd.Timedelta(hours=1),
        toggle_datum=at(1 / 6),
    )
    assert any("declare toggle_cycle and toggle_datum" in m for m in cycle_warnings(shifted))


def test_a_few_switches_off_the_grid_give_no_warning() -> None:
    frame = shuffled_frame("10" * 120)
    early = frame.index[2]
    frame.loc[early, ["toggle_on", "toggle_off"]] = [False, True]
    assert cycle_warnings(Change(name="control", kind="modification", turbines=["T1"], timing=frame)) == []
    for early in frame.index[[8, 14, 20]]:
        frame.loc[early, ["toggle_on", "toggle_off"]] = [False, True]
    assert len(cycle_warnings(Change(name="control", kind="modification", turbines=["T1"], timing=frame))) == 1


def test_the_facts_carry_each_upgrades_warnings() -> None:
    upgrade = Change(name="control", kind="modification", turbines=["T1"], timing=shuffled_frame("100110011001"))
    found = facts(changes=[upgrade]).warnings()
    assert any("switches between on and off" in w.message for w in found)


def test_a_cycle_is_positive() -> None:
    with pytest.raises(ValueError, match="must be positive"):
        Change(
            kind="modification",
            name="control",
            turbines=["T1"],
            timing=toggle_frame(),
            toggle_cycle=-pd.Timedelta(hours=1),
        )


def test_a_permanent_upgrade_has_no_cycle() -> None:
    with pytest.raises(ValueError, match="are for a toggle"):
        permanent(toggle_cycle=pd.Timedelta(hours=1))
    with pytest.raises(ValueError, match="not a toggle"):
        _ = permanent().cycle


def test_neither_gaps_at_the_start_of_each_on_run_do_not_shorten_its_cycle() -> None:
    frame = toggle_frame(block=3, first=6)
    starts = frame["toggle_on"] & ~frame["toggle_on"].shift(fill_value=False)
    frame.loc[starts, ["toggle_on", "toggle_off"]] = False
    upgrade = Change(
        kind="modification", name="control", turbines=["T1"], timing=frame, toggle_cycle=pd.Timedelta(hours=1)
    )
    assert upgrade.cycle == pd.Timedelta(hours=1)


def test_a_frame_with_fewer_than_two_on_runs_states_no_cycle() -> None:
    frame = toggle_frame(block=40, first=6)
    with pytest.raises(ValueError, match="no toggle frame has two on runs"):
        _ = Change(name="control", kind="modification", turbines=["T1"], timing=frame).cycle


# ---- Change: a toggle frame per turbine --------------------------------------------------------


def per_turbine() -> Change:
    """T1 toggles from the first hour, T2 from the second with the order reversed."""
    t2 = shuffled_frame("10" * 6).shift(6, fill_value=False)
    return Change(
        kind="modification", name="control", turbines=["T1", "T2"], timing={"T1": toggle_frame(first=6), "T2": t2}
    )


def test_each_turbine_follows_its_own_frame() -> None:
    upgrade = per_turbine()
    assert upgrade.mode == "toggle"
    assert upgrade.per_turbine
    assert states(upgrade, "T1")[6:12] == [OFF] * 3 + [ON] * 3
    assert states(upgrade, "T2")[:6] == [OFF] * 6
    assert states(upgrade, "T2")[6:12] == [ON] * 3 + [OFF] * 3
    assert states(upgrade, "T3") == [OFF] * 36
    assert upgrade.toggle_timing("T2") is upgrade.timing["T2"]  # type: ignore[index]


def test_each_turbine_has_its_own_span_and_settling() -> None:
    upgrade = dataclasses.replace(per_turbine(), settling_time=pd.Timedelta(minutes=10))
    assert upgrade.signal_span(turbine="T1") == (at(1), INDEX[-1])
    assert upgrade.signal_span(turbine="T2")[0] == at(1)
    assert upgrade.signal_span() == (at(1), INDEX[-1])
    assert list(np.flatnonzero(upgrade.settling(INDEX, turbine="T1")))[:2] == [9, 12]
    assert list(np.flatnonzero(upgrade.settling(INDEX, turbine="T2")))[:2] == [9, 12]


def test_frames_per_turbine_pool_their_cycle_and_check_each_frame() -> None:
    upgrade = per_turbine()
    assert upgrade.cycle == pd.Timedelta(hours=1)
    assert upgrade.datum(first_record=at(0)) == EPOCH.tz_localize("UTC")
    assert upgrade.warnings() == ()
    late = shuffled_frame("10" * 6).shift(1, fill_value=False)
    shifted = Change(
        kind="modification", name="control", turbines=["T1", "T2"], timing={"T1": toggle_frame(), "T2": late}
    )
    (warning,) = shifted.warnings()
    assert warning.turbine == "T2"


@pytest.mark.parametrize(
    ("timing", "match"),
    [
        ({"T1": toggle_frame()}, "not its turbines"),
        ({"T1": toggle_frame(), "T2": toggle_frame(), "T3": toggle_frame()}, "not its turbines"),
    ],
)
def test_frames_per_turbine_name_exactly_the_upgrades_turbines(timing: object, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        Change(name="control", kind="modification", turbines=["T1", "T2"], timing=timing)  # type: ignore[arg-type]


def test_a_turbine_the_upgrade_does_not_toggle_has_no_toggle_timing() -> None:
    with pytest.raises(ValueError, match="does not toggle 'T3'"):
        per_turbine().toggle_timing("T3")


# ---- Change: kinds and phases -------------------------------------------------------------------


def test_a_kind_is_one_of_the_three() -> None:
    with pytest.raises(ValueError, match="a kind is one of"):
        Change(name="x", kind="upgrade", turbines=["T1"], timing=at(1))  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("kind", "fields", "match"),
    [
        ("modification", {"operating_state": "icing"}, "operating_state"),
        ("modification", {"withholds": "all"}, "withholds"),
        ("operating_condition", {"operating_state": "icing", "settling_time": MINUTES}, "settling_time"),
        ("operating_condition", {"operating_state": "icing", "withholds": "uplift"}, "withholds"),
        ("data_issue", {"withholds": "all", "installation_windows": {"T1": [(at(0), at(1))]}}, "installation_windows"),
        ("data_issue", {"withholds": "all", "operating_state": "icing"}, "operating_state"),
    ],
)
def test_a_change_takes_only_its_kinds_fields(kind: str, fields: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        Change(
            name="x", kind=kind, turbines=["T1"], timing=(at(1), at(2)) if kind != "modification" else at(1), **fields
        )  # type: ignore[arg-type]


def test_only_an_operating_condition_or_a_data_issue_applies_to_every_turbine() -> None:
    assert data_issue(timing=(at(1), at(2))).affects("T4")
    with pytest.raises(ValueError, match="turbines=None"):
        Change(name="x", kind="modification", timing=at(1))


def test_an_operating_condition_needs_its_state_and_a_data_issue_what_it_withholds() -> None:
    with pytest.raises(ValueError, match="needs an operating_state"):
        Change(name="x", kind="operating_condition", timing=(at(1), at(2)))
    with pytest.raises(ValueError, match="needs withholds"):
        Change(name="x", kind="data_issue", timing=(at(1), at(2)))
    with pytest.raises(ValueError, match="withholds is 'all' or some of"):
        data_issue(timing=(at(1), at(2)), withholds=["all", "uplift"])
    assert data_issue(timing=(at(1), at(2))).missing
    assert not data_issue(timing=(at(1), at(2)), withholds="northing").missing


def test_windows_are_one_a_sequence_or_one_per_turbine() -> None:
    assert data_issue(timing=(at(1), at(2))).windows("T3") == ((at(1), at(2)),)
    two = data_issue(turbines=["T1"], timing=[(at(3), at(4)), (at(1), at(2))])
    assert two.windows("T1") == ((at(1), at(2)), (at(3), at(4)))
    assert two.windows("T2") == ()
    each = data_issue(turbines=["T1", "T2"], timing={"T1": (at(1), at(2)), "T2": [(at(3), at(4))]})
    assert each.declared_windows() == [("T1", at(1), at(2)), ("T2", at(3), at(4))]
    with pytest.raises(ValueError, match="not its turbines"):
        data_issue(timing={"T1": (at(1), at(2))})
    with pytest.raises(ValueError, match="needs a timing"):
        data_issue()
    with pytest.raises(ValueError, match="a window is"):
        data_issue(timing=[at(1)])


def test_phases_are_in_date_order_and_never_repeat_a_state() -> None:
    with pytest.raises(ValueError, match="in date order"):
        modification(timing=[(at(2), ON), (at(1), OFF)])
    with pytest.raises(ValueError, match="repeats the state before it"):
        modification(timing=[(at(1), ON), (at(2), ON)])
    with pytest.raises(ValueError, match="repeats the state before it"):
        modification(timing=[(at(1), OFF)])
    with pytest.raises(ValueError, match="no phase"):
        modification(timing=[])
    with pytest.raises(ValueError, match=r"is \(from, state\)"):
        modification(timing=[(at(1), ON, "extra")])


def test_a_toggle_trial_then_a_rollout() -> None:
    schedule = ToggleSchedule(period=pd.Timedelta(hours=1))
    trial = modification(name="control", timing=[(at(1), schedule), (at(3), ON)])
    assert trial.mode == "toggle"
    assert states(trial) == [OFF] * 6 + [OFF] * 3 + [ON] * 3 + [OFF] * 3 + [ON] * 3 + [ON] * 18
    assert trial.signal_span() == (at(1), at(3) - pd.Timedelta(1, unit="ns"))
    assert trial.toggle_timing("T1") == dataclasses.replace(schedule, start=at(1))
    assert trial.change_windows("T1", first_record=at(0)) == [(at(1), at(1)), (at(3), at(3))]


def test_a_rollback() -> None:
    rolled_back = modification(timing=[(at(1), ON), (at(4), OFF)])
    assert states(rolled_back) == [OFF] * 6 + [ON] * 18 + [OFF] * 12
    assert rolled_back.change_windows("T1", first_record=at(0)) == [(at(1), at(1)), (at(4), at(4))]
    with pytest.raises(ValueError, match="no single changeover"):
        rolled_back.changeover("T1")


def test_a_short_test_in_neither_state_is_a_spell_not_a_change() -> None:
    tested = modification(timing=[(at(1), ON), (at(2), NEITHER), (at(3), ON)])
    assert tested.neither_windows("T1") == [(at(2), at(3))]
    assert tested.change_windows("T1", first_record=at(0)) == [(at(1), at(1))]
    assert tested.changeover("T1") == (at(1), at(1))


def test_a_spell_in_neither_state_between_two_states_is_the_changeover() -> None:
    staged = modification(timing=[(at(1), NEITHER), (at(3), ON)])
    assert staged.changeover("T1") == (at(1), at(3))
    assert staged.neither_windows("T1") == []


def test_an_installation_window_that_is_the_changeover_is_one_timeline_entry() -> None:
    fitted = modification(installation_windows={"T1": [(at(3), at(4))]})
    assert fitted.timeline("T1") == [
        TimelineEntry("blades", "modification", at(3), at(4), NEITHER),
        TimelineEntry("blades", "modification", at(4), None, ON),
    ]


def test_a_trailing_spell_in_neither_state_stays_open() -> None:
    broken = modification(timing=[(at(1), ON), (at(2), NEITHER)])
    ((start, end),) = broken.neither_windows("T1")
    assert start == at(2)
    assert end > at(10_000)


def test_the_timeline_of_each_kind() -> None:
    schedule = ToggleSchedule(period=pd.Timedelta(hours=1))
    trial = modification(
        name="control", timing=[(at(1), schedule), (at(3), ON)], installation_windows={"T1": [(at(3), at(4))]}
    )
    assert trial.timeline("T1") == [
        TimelineEntry("control", "modification", at(1), at(3), "toggle"),
        TimelineEntry("control", "modification", at(3), None, ON),
        TimelineEntry("control", "modification", at(3), at(4), NEITHER),
    ]
    assert trial.timeline("T2") == []
    iced = condition(name="ice", turbines=["T1"], timing=(at(1), at(2)), state="icing")
    assert iced.timeline("T1") == [TimelineEntry("ice", "operating_condition", at(1), at(2), "icing")]
    yaw = data_issue(name="yaw", timing=(at(1), at(2)), withholds="northing")
    assert yaw.timeline("T2") == [TimelineEntry("yaw", "data_issue", at(1), at(2), "northing")]
    assert data_issue(timing=(at(1), at(2))).timeline("T2")[0].state == "missing"


def test_a_modification_has_phases_not_windows() -> None:
    with pytest.raises(ValueError, match="phases, not windows"):
        permanent().windows("T1")
    with pytest.raises(ValueError, match="phases, not windows"):
        permanent().declared_windows()
    assert data_issue(timing=(at(1), at(2))).change_windows("T1", first_record=at(0)) == []
    assert data_issue(timing=(at(1), at(2))).states(INDEX, turbine="T1").tolist() == [OFF] * 36


def test_a_timing_of_another_type_is_refused() -> None:
    with pytest.raises(TypeError, match="is not a timing"):
        modification(timing=3.0)
    with pytest.raises(TypeError, match="a timing is a"):
        data_issue(timing=3.0)


def test_settling_applies_within_a_toggle_phase_only() -> None:
    schedule = ToggleSchedule(period=pd.Timedelta(hours=1))
    trial = modification(name="control", timing=[(at(1), schedule), (at(3), ON)], settling_time=10 * MINUTES)
    assert settling(trial)[:24] == [False] * 9 + [True, False, False] * 3 + [False] * 6
    assert not any(settling(trial, index=INDEX[20:]))


def test_a_schedule_started_before_its_phase_signals_from_the_phase_on() -> None:
    schedule = ToggleSchedule(period=pd.Timedelta(hours=1), start=at(0))
    trial = modification(name="control", timing=[(at(2), schedule), (at(4), ON)])
    assert trial.signal_span() == (at(2), at(4) - pd.Timedelta(1, unit="ns"))
    assert trial.change_windows("T1", first_record=at(0)) == [(at(2), at(2)), (at(4), at(4))]
    assert trial.datum(first_record=at(0)) == at(0)


# ---- Change: the switch an analysis measures ----------------------------------------------------


def test_the_transition_of_a_date_is_the_date_widened_to_its_installation_window() -> None:
    assert permanent().transition("T1") == (at(3), at(3))
    fitted = permanent(installation_windows={"T1": [(at(2.5), at(3.5))]})
    assert fitted.transition("T1") == (at(2.5), at(3.5))


def test_the_transition_runs_from_the_last_off_to_the_first_on() -> None:
    staged = modification(timing=[(at(1), NEITHER), (at(2), OFF), (at(3), NEITHER), (at(4), ON)])
    assert staged.transition("T1") == (at(3), at(4))


def test_a_trial_is_part_of_the_rollouts_transition() -> None:
    schedule = ToggleSchedule(period=pd.Timedelta(hours=1))
    trial = modification(name="control", timing=[(at(1), schedule), (at(3), ON)])
    assert trial.transition("T1") == (at(1), at(3))


def test_more_than_one_transition_asks_for_a_period() -> None:
    rolled_back = modification(timing=[(at(1), ON), (at(2), OFF), (at(3), ON)])
    with pytest.raises(ValueError, match="switches 'T1' 3 times; give the analysis a period"):
        rolled_back.transition("T1")
    assert rolled_back.transition("T1", within=(at(2.5), None)) == (at(3), at(3))
    assert rolled_back.transition("T1", within=(None, at(1.5))) == (at(1), at(1))


def test_no_transition_within_the_period_raises() -> None:
    with pytest.raises(ValueError, match=r"does not switch 'T1' from off to on within"):
        permanent().transition("T1", within=(at(4), None))
    with pytest.raises(ValueError, match="does not switch 'T2' from off to on"):
        permanent().transition("T2")
    with pytest.raises(ValueError, match="switches 'T1' 2 times"):
        modification(timing=[(at(1), ON), (at(2), OFF)]).transition("T1")


def test_the_toggle_window_runs_from_the_signals_start_to_the_phases_end() -> None:
    schedule = ToggleSchedule(period=pd.Timedelta(hours=1))
    trial = modification(name="control", timing=[(at(1), schedule), (at(3), ON)])
    assert trial.toggle_window("T1") == (at(1), at(3))
    assert trial.toggle_window("T1", within=(at(2), None)) == (at(2), at(3))
    frame = Change(name="control", kind="modification", turbines=["T1"], timing=toggle_frame(first=6))
    assert frame.toggle_window("T1") == (INDEX[6], INDEX[-1] + pd.Timedelta(1, unit="ns"))
    with pytest.raises(ValueError, match="in one phase"):
        permanent().toggle_window("T1")
    with pytest.raises(ValueError, match="states no on or off record"):
        frame.toggle_window("T1", within=(None, at(0.5)))


def test_a_spell_in_neither_state_then_a_trial_is_one_transition() -> None:
    schedule = ToggleSchedule(period=pd.Timedelta(hours=1))
    staged = modification(timing=[(at(1), NEITHER), (at(2), schedule), (at(3), ON)])
    assert staged.transition("T1") == (at(1), at(3))


def test_a_transition_widens_to_installation_windows_beyond_a_trial() -> None:
    schedule = ToggleSchedule(period=pd.Timedelta(hours=1))
    trial = modification(timing=[(at(1), schedule), (at(3), ON)], installation_windows={"T1": [(at(3), at(4))]})
    assert trial.transition("T1") == (at(1), at(4))


def test_the_toggle_window_counts_only_trials_within_the_period() -> None:
    schedule = ToggleSchedule(period=pd.Timedelta(hours=1))
    twice = modification(timing=[(at(1), schedule), (at(2), OFF), (at(3), schedule), (at(4), ON)])
    with pytest.raises(ValueError, match="it has 2"):
        twice.toggle_window("T1")
    assert twice.toggle_window("T1", within=(at(2.5), None)) == (at(3), at(4))
    assert twice.toggle_phases("T1", first_record=at(0)) == [(at(1), at(2)), (at(3), at(4))]
    assert permanent().toggle_phases("T2", first_record=at(0)) == []
