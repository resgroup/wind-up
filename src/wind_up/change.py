"""What happened to the turbines, and when: modifications, operating conditions and data issues.

A modification redefines what normal means for a turbine. An operating condition is an abnormal
operating state. A data issue means the data is wrong. :class:`Change` declares one of them;
:class:`~wind_up.facts.WindFarmFacts` holds them all.
"""

from __future__ import annotations

import dataclasses
import datetime as dt
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from typing import TYPE_CHECKING, Literal, NamedTuple, TypeAlias

import numpy as np
import pandas as pd

from wind_up.analysis_warnings import AnalysisWarning
from wind_up.labels import ALL_USES, CHANGE_STATES, NEITHER, OFF, ON, USES
from wind_up.toggle import ToggleSchedule, is_toggle, treated_mask, validate_toggle_df
from wind_up.wake_reach import reach_from_uplift

if TYPE_CHECKING:
    from collections.abc import Iterable

    import numpy.typing as npt

MODIFICATION: Literal["modification"] = "modification"
OPERATING_CONDITION: Literal["operating_condition"] = "operating_condition"
DATA_ISSUE: Literal["data_issue"] = "data_issue"
KINDS = (MODIFICATION, OPERATING_CONDITION, DATA_ISSUE)

# The timeline state of a toggle phase.
TOGGLE = "toggle"
# The timeline state of a data issue withholding every use: its records read as missing.
MISSING_DATA = "missing"

# The step of the method the labels belong to, for the warnings register.
LABELS_STEP = 2

NO_TIME = pd.Timedelta(0)
# The default boundary of a toggle frame's cycle grid.
EPOCH = pd.Timestamp("1970-01-01")
# The share of a toggle frame's switches that may fall off its half-cycle grid without a warning.
OFF_GRID_SHARE = 0.01
# The end of a phase in neither state that nothing follows.
OPEN_END = "2262-01-01"
# Half a record of no length: an inclusive end just before an exclusive one.
TICK = pd.Timedelta(1, unit="ns")

Window = tuple[pd.Timestamp, pd.Timestamp]
Period = tuple[pd.Timestamp | None, pd.Timestamp | None]
Toggle: TypeAlias = ToggleSchedule | pd.DataFrame
PhaseState: TypeAlias = str | Toggle
# A phase from a time, or from the first record for None, to the next phase.
Phase = tuple[pd.Timestamp | None, PhaseState]
Timing: TypeAlias = object


class TimelineEntry(NamedTuple):
    """One entry of a turbine's timeline.

    :param change: the change's name
    :param kind: the change's kind, from :data:`KINDS`
    :param start: where the entry starts; None from the first record
    :param end: where it ends, exclusive; None when open
    :param state: a modification's state (``on``, ``off``, ``neither`` or ``toggle``), an
        operating condition's operating state, or what a data issue withholds (``missing`` or
        the uses joined by ``", "``)
    """

    change: str
    kind: str
    start: pd.Timestamp | None
    end: pd.Timestamp | None
    state: str


@dataclass(frozen=True, eq=False)
class Change:
    """A modification, an operating condition or a data issue, on some turbines over some time.

    :param name: unique among the facts' changes; analyses, warnings and report titles use it
    :param kind: one of :data:`KINDS`
    :param turbines: the turbines affected, each once; None for every turbine, for an operating
        condition or a data issue only
    :param timing: for a modification, per turbine or shared: a date (off before, on from it);
        None (installation windows only: off before the first, neither until the end of the last,
        on after); a toggle schedule or a toggle frame with boolean ``toggle_on`` and
        ``toggle_off`` columns on a time index; or phases, a sequence of ``(from, state)`` with
        ``state`` one of ``on``, ``off``, ``neither``, a toggle schedule or a toggle frame, the
        turbine being off before its first phase. A mapping of turbine to any of these gives each
        turbine its own. For an operating condition or a data issue: a ``(start, end)`` window, a
        sequence of them, or a mapping of turbine to either; end exclusive.
    :param installation_windows: modification only: per turbine, the windows ``[start, end)`` of
        fitting. Their records are in neither state; a date inside one widens it to the window.
    :param operating_state: operating condition only: the state of the facts' operating states its
        records take
    :param withholds: data issue only: ``"all"`` (its records read as missing), or a use or uses
        of :data:`~wind_up.labels.USES` its records are not valid for
    :param settling_time: toggle only. Records from each switch between on and off until this long
        after it keep their state and are not valid for uplift or northing.
    :param toggle_cycle: toggle only: one on and off cycle of the controller, an equal time in each
        state. A toggle schedule's period, which it must equal when given; for toggle frames, the
        median gap between their on runs when omitted. See :meth:`warnings` for the frames' check.
    :param toggle_datum: toggle only: any boundary of the controller's cycle grid. A toggle
        schedule's start when omitted; for a toggle frame, the Unix epoch in the frame's time zone.
    :param expected_uplift: modification only: the uplift expected, a fraction, from which the reach
        of its wake change follows; at most one of this and ``wake_reach_d``
    :param wake_reach_d: modification only: the reach of its wake change, in rotor diameters
    """

    name: str
    kind: Literal["modification", "operating_condition", "data_issue"]
    turbines: Sequence[str] | None = None
    timing: Timing = None
    installation_windows: Mapping[str, Sequence[Window]] = field(default_factory=dict)
    operating_state: str | None = None
    withholds: Iterable[str] | str = field(default_factory=frozenset)
    settling_time: pd.Timedelta = NO_TIME
    toggle_cycle: pd.Timedelta | None = None
    toggle_datum: pd.Timestamp | None = None
    expected_uplift: float | None = None
    wake_reach_d: float | None = None
    _phases: Mapping[str, tuple[Phase, ...]] = field(init=False, repr=False, default_factory=dict)
    _windows: Mapping[str | None, tuple[Window, ...]] = field(init=False, repr=False, default_factory=dict)
    _per_turbine: bool = field(init=False, repr=False, default=False)

    def __post_init__(self) -> None:
        """Freeze the collections, resolve the timing and reject a declaration that contradicts itself."""
        if not self.name.strip():
            msg = "a change needs a name"
            raise ValueError(msg)
        if self.kind not in KINDS:
            msg = f"change {self.name!r} is of kind {self.kind!r}; a kind is one of {list(KINDS)}"
            raise ValueError(msg)
        if self.turbines is not None:
            object.__setattr__(self, "turbines", tuple(str(t) for t in self.turbines))
            if not self.turbines or len(set(self.turbines)) != len(self.turbines):
                msg = f"change {self.name!r} needs at least one turbine, each named once; got {list(self.turbines)}"
                raise ValueError(msg)
        object.__setattr__(self, "withholds", _withholds(self.withholds, name=self.name))
        self._check_fields()
        if self.kind == MODIFICATION:
            self._resolve_modification()
        else:
            self._resolve_windows()

    def _check_fields(self) -> None:
        """Reject a field another kind of change carries."""
        given = {
            "turbines": self.turbines is None,
            "installation_windows": bool(self.installation_windows),
            "operating_state": self.operating_state is not None,
            "withholds": bool(self.withholds),
            "settling_time": self.settling_time != NO_TIME,
            "toggle_cycle": self.toggle_cycle is not None,
            "toggle_datum": self.toggle_datum is not None,
            "expected_uplift": self.expected_uplift is not None,
            "wake_reach_d": self.wake_reach_d is not None,
        }
        allowed = {
            MODIFICATION: {
                "installation_windows",
                "settling_time",
                "toggle_cycle",
                "toggle_datum",
                "expected_uplift",
                "wake_reach_d",
            },
            OPERATING_CONDITION: {"turbines", "operating_state"},
            DATA_ISSUE: {"turbines", "withholds"},
        }[self.kind]
        stray = sorted(name for name, present in given.items() if present and name not in allowed)
        if stray:
            what = ["turbines=None" if name == "turbines" else name for name in stray]
            msg = f"{self.kind} {self.name!r} gives {what}, which a {self.kind} does not take"
            raise ValueError(msg)
        if self.kind == OPERATING_CONDITION and self.operating_state is None:
            msg = f"operating condition {self.name!r} needs an operating_state"
            raise ValueError(msg)
        if self.kind == DATA_ISSUE and not self.withholds:
            msg = f"data issue {self.name!r} needs withholds: {ALL_USES!r} or some of {list(USES)}"
            raise ValueError(msg)
        if self.expected_uplift is not None and self.wake_reach_d is not None:
            msg = f"modification {self.name!r} declares both expected_uplift and wake_reach_d; give at most one"
            raise ValueError(msg)

    def _resolve_windows(self) -> None:
        """Resolve an operating condition's or a data issue's timing into windows per turbine."""
        if self.timing is None:
            msg = f"{self.kind} {self.name!r} needs a timing: a window, windows or windows per turbine"
            raise ValueError(msg)
        if isinstance(self.timing, Mapping):
            named: dict[str | None, tuple[Window, ...]] = {
                str(t): _as_windows(w, name=self.name) for t, w in self.timing.items()
            }
            if self.turbines is None or set(named) != set(self.turbines):
                given = sorted(str(t) for t in named)
                msg = f"{self.kind} {self.name!r} gives windows for {given}, not its turbines {self.turbines}"
                raise ValueError(msg)
            resolved = named
        else:
            resolved = {None: _as_windows(self.timing, name=self.name)}
        object.__setattr__(self, "_windows", resolved)

    def _resolve_modification(self) -> None:
        """Resolve a modification's timing into phases per turbine and check them."""
        turbines = tuple(self.turbines or ())
        object.__setattr__(
            self,
            "installation_windows",
            {
                str(t): tuple(sorted((pd.Timestamp(a), pd.Timestamp(b)) for a, b in w))
                for t, w in self.installation_windows.items()
            },
        )
        self._check_installation_windows()
        timing = self.timing
        if isinstance(timing, Mapping):
            named = {str(t): value for t, value in timing.items()}
            if set(named) != set(turbines):
                msg = (
                    f"modification {self.name!r} gives a timing for {sorted(named)}, not its turbines {list(turbines)}"
                )
                raise ValueError(msg)
            phases = {t: self._phases_of(named[t], turbine=t) for t in turbines}
            object.__setattr__(self, "_per_turbine", True)
        else:
            phases = {t: self._phases_of(timing, turbine=t) for t in turbines}
        object.__setattr__(self, "_phases", phases)
        self._check_toggle_fields()

    def _check_installation_windows(self) -> None:
        """Reject a window of a turbine the modification leaves alone, a window ending before it starts, an overlap."""
        stray = sorted(set(self.installation_windows) - set(self.turbines or ()))
        if stray:
            msg = f"modification {self.name!r} has installation windows for {stray}, which it does not affect"
            raise ValueError(msg)
        for turbine, windows in self.installation_windows.items():
            backwards = [(a, b) for a, b in windows if b < a]
            if backwards:
                msg = f"modification {self.name!r} has a window that ends before it starts: {backwards[0]}"
                raise ValueError(msg)
            overlapping = [(w, v) for w, v in pairwise(windows) if v[0] < w[1]]
            if overlapping:
                msg = (
                    f"modification {self.name!r} has overlapping installation windows of {turbine!r}: {overlapping[0]}"
                )
                raise ValueError(msg)

    def _phases_of(self, value: object, *, turbine: str) -> tuple[Phase, ...]:
        """Return the phases one timing value gives ``turbine``."""
        if value is None:
            windows = self.installation_windows.get(turbine, ())
            if not windows:
                msg = f"modification {self.name!r} gives no date, phases or installation window for {turbine!r}"
                raise ValueError(msg)
            return ((windows[0][0], NEITHER), (max(b for _, b in windows), ON))
        if is_toggle(value):
            return ((None, _checked_state(value, name=self.name)),)
        if _is_time(value):
            return ((pd.Timestamp(value), ON),)  # type: ignore[arg-type]
        if isinstance(value, Sequence) and not isinstance(value, str):
            return self._checked_phases(value, turbine=turbine)
        msg = f"modification {self.name!r}: {type(value).__name__} is not a timing of {turbine!r}"
        raise TypeError(msg)

    def _checked_phases(self, value: Sequence[object], *, turbine: str) -> tuple[Phase, ...]:
        """Return declared phases resolved, rejecting phases out of date order or a state repeated."""
        phases: list[Phase] = []
        for entry in value:
            if not isinstance(entry, Sequence) or isinstance(entry, str) or len(entry) != 2 or not _is_time(entry[0]):  # noqa: PLR2004
                msg = f"modification {self.name!r}: a phase of {turbine!r} is (from, state), got {entry!r}"
                raise ValueError(msg)
            start = pd.Timestamp(entry[0])  # type: ignore[arg-type]
            state = _checked_state(entry[1], name=self.name)
            if isinstance(state, ToggleSchedule) and state.start is None:
                state = dataclasses.replace(state, start=start)
            phases.append((start, state))
        if not phases:
            msg = f"modification {self.name!r} gives {turbine!r} no phase"
            raise ValueError(msg)
        starts = [start for start, _ in phases]
        if any(b <= a for a, b in pairwise(starts)):  # type: ignore[operator]
            msg = f"modification {self.name!r}: the phases of {turbine!r} must be in date order, got {starts}"
            raise ValueError(msg)
        states = [OFF, *(state for _, state in phases)]
        if any(_same_state(a, b) for a, b in pairwise(states)):
            msg = (
                f"modification {self.name!r}: a phase of {turbine!r} repeats the state before it (off before the "
                "first phase)"
            )
            raise ValueError(msg)
        return tuple(phases)

    def _check_toggle_fields(self) -> None:
        """Reject settling or a cycle outside a toggle, and a cycle that disagrees with a schedule."""
        if self.settling_time < NO_TIME or (self.settling_time > NO_TIME and self.mode != "toggle"):
            msg = f"modification {self.name!r}: settling_time is for a toggle and cannot be negative"
            raise ValueError(msg)
        if self.mode != "toggle":
            if self.toggle_cycle is not None or self.toggle_datum is not None:
                msg = f"modification {self.name!r}: toggle_cycle and toggle_datum are for a toggle"
                raise ValueError(msg)
            return
        if self.toggle_cycle is None:
            return
        if self.toggle_cycle <= NO_TIME:
            msg = f"modification {self.name!r}: toggle_cycle must be positive, got {self.toggle_cycle}"
            raise ValueError(msg)
        for _, _, timing in self._toggle_phases():
            if isinstance(timing, ToggleSchedule) and timing.period != self.toggle_cycle:
                msg = (
                    f"modification {self.name!r}: toggle_cycle {self.toggle_cycle} disagrees with the toggle "
                    f"schedule, whose period is {timing.period}"
                )
                raise ValueError(msg)

    def affects(self, turbine: str) -> bool:
        """Return whether the change affects ``turbine``."""
        return self.turbines is None or turbine in self.turbines

    @property
    def missing(self) -> bool:
        """Return whether a data issue's records read as missing."""
        return self.withholds == frozenset([ALL_USES])

    def windows(self, turbine: str) -> tuple[Window, ...]:
        """Return an operating condition's or a data issue's windows ``[start, end)`` of ``turbine``."""
        if self.kind == MODIFICATION:
            msg = f"modification {self.name!r} has phases, not windows"
            raise ValueError(msg)
        if not self.affects(turbine):
            return ()
        return self._windows.get(turbine, self._windows.get(None, ()))

    def declared_windows(self) -> list[tuple[str | None, pd.Timestamp, pd.Timestamp]]:
        """Return an operating condition's or a data issue's windows as ``(turbine, start, end)``.

        The turbine is None for a window of every turbine.
        """
        if self.kind == MODIFICATION:
            msg = f"modification {self.name!r} has phases, not windows"
            raise ValueError(msg)
        if self.turbines is None:
            return [(None, a, b) for a, b in self._windows[None]]
        return [(t, a, b) for t in self.turbines for a, b in self.windows(t)]

    def phases(self, turbine: str) -> tuple[Phase, ...]:
        """Return a modification's phases of ``turbine``, none for a turbine it leaves alone."""
        return self._phases.get(turbine, ())

    def _bounded_phases(self, turbine: str) -> list[tuple[pd.Timestamp | None, pd.Timestamp | None, PhaseState]]:
        """Return ``turbine``'s phases as ``(start, end, state)``, a side None for open."""
        phases = self.phases(turbine)
        ends: list[pd.Timestamp | None] = [start for start, _ in phases[1:]]
        ends += [None] if phases else []
        return [(start, end, state) for (start, state), end in zip(phases, ends, strict=True)]

    def _toggle_phases(
        self, turbine: str | None = None
    ) -> list[tuple[pd.Timestamp | None, pd.Timestamp | None, Toggle]]:
        """Return the toggle phases of ``turbine``, or of every turbine, as ``(start, end, timing)``."""
        turbines = list(self._phases) if turbine is None else [turbine]
        return [
            (start, end, state)  # type: ignore[misc]
            for t in turbines
            for start, end, state in self._bounded_phases(t)
            if is_toggle(state)
        ]

    @property
    def mode(self) -> Literal["prepost", "toggle"]:
        """Return ``"toggle"`` for a modification with a toggle phase, ``"prepost"`` otherwise."""
        return "toggle" if self._toggle_phases() else "prepost"

    @property
    def per_turbine(self) -> bool:
        """Return whether a toggle's timing was given per turbine."""
        return self._per_turbine and self.mode == "toggle"

    def toggle_timing(self, turbine: str) -> Toggle:
        """Return the schedule or frame ``turbine`` toggles by. Raises unless it has exactly one toggle phase."""
        toggles = self._toggle_phases(turbine) if self.affects(turbine) and self.kind == MODIFICATION else []
        if len(toggles) != 1:
            msg = f"modification {self.name!r} does not toggle {turbine!r} in one phase; it has {len(toggles)}"
            raise ValueError(msg)
        return toggles[0][2]

    def _frames(self) -> list[tuple[str, pd.DataFrame]]:
        """Return each toggle frame with the turbine it belongs to, ``"all"`` for one the turbines share."""
        found: dict[int, tuple[str, pd.DataFrame]] = {}
        for turbine in self._phases:
            for _, _, timing in self._toggle_phases(turbine):
                if isinstance(timing, pd.DataFrame):
                    found.setdefault(id(timing), (turbine if self._per_turbine else "all", timing))
        return list(found.values())

    @property
    def cycle(self) -> pd.Timedelta:
        """Return a toggle's cycle: declared, a schedule's period, or the frames' median gap between on runs."""
        if self.mode != "toggle":
            msg = f"modification {self.name!r} is not a toggle"
            raise ValueError(msg)
        if self.toggle_cycle is not None:
            return self.toggle_cycle
        return self._timing_cycle()

    def _timing_cycle(self) -> pd.Timedelta:
        """Return the cycle the timing states: a schedule's period, or the frames' median gap between on runs.

        An on run starts at an on record whose previous record is not on, so records in neither state
        between the runs do not shorten the cycle. The frames pool their gaps.
        """
        for _, _, timing in self._toggle_phases():
            if isinstance(timing, ToggleSchedule):
                return timing.period
        gaps = [pd.Series(_on_run_starts(frame)).diff().dropna() for _, frame in self._frames()]
        pooled = pd.concat(gaps) if gaps else pd.Series(dtype="timedelta64[ns]")
        if pooled.empty:
            msg = f"modification {self.name!r}: no toggle frame has two on runs, so the timing states no cycle"
            raise ValueError(msg)
        return pd.Timedelta(pooled.median())

    def datum(self, *, first_record: pd.Timestamp) -> pd.Timestamp:
        """Return a boundary of a toggle's cycle grid: declared, a schedule's start, or the Unix epoch for a frame.

        :param first_record: where a toggle schedule without a start begins
        """
        if self.toggle_datum is not None:
            return pd.Timestamp(self.toggle_datum)
        frames = self._frames()
        if frames:
            return EPOCH.tz_localize(pd.DatetimeIndex(frames[0][1].index).tz)
        starts = [t.start for _, _, t in self._toggle_phases() if isinstance(t, ToggleSchedule) and t.start is not None]
        return min(starts) if starts else first_record

    def warnings(self) -> tuple[AnalysisWarning, ...]:
        """Return a medium warning for each toggle frame whose switches do not fit the cycle and datum.

        A switch is a change between on and off from one record of a frame to the next. More than
        :data:`OFF_GRID_SHARE` of them away from the datum plus a whole number of half cycles is
        the warning, against the frame's turbine, or ``"all"`` for a frame the turbines share.
        Timing that states no cycle gives none.
        """
        frames = self._frames()
        if not frames:
            return ()
        try:
            half = self.cycle / 2
        except ValueError:
            return ()
        found = []
        for turbine, frame in frames:
            switches = _switches(frame)
            if not len(switches):
                continue
            datum = self.datum(first_record=switches[0])
            off_grid = int(((switches - datum) % half != NO_TIME).sum())
            if off_grid <= OFF_GRID_SHARE * len(switches):
                continue
            message = (
                f"modification {self.name!r}: {off_grid} of {len(switches)} switches between on and off fall off "
                f"the half-cycle grid of its {self.cycle} cycle from {datum}; declare toggle_cycle and toggle_datum"
            )
            found.append(AnalysisWarning(severity="medium", step=LABELS_STEP, turbine=turbine, message=message))
        return tuple(found)

    @property
    def reach_d(self) -> float | None:
        """Return the declared reach of the wake change in rotor diameters, None when neither field is given."""
        if self.wake_reach_d is not None:
            return self.wake_reach_d
        return None if self.expected_uplift is None else reach_from_uplift(self.expected_uplift)

    def _transitions(self, turbine: str, *, first_record: pd.Timestamp | None) -> tuple[list[Window], list[Window]]:
        """Return ``turbine``'s switches between states, and its spells in neither state between two equal states.

        A switch is a window ``[start, end)``: a switch into a toggle is its signal's start, a window of
        no length, left out when the signal starts at ``first_record`` and that is None; a switch
        between on and off is its date widened to the installation windows that hold it, or the
        spell in neither state before it.
        """
        switches: list[Window] = []
        spells: list[Window] = []
        previous: PhaseState = OFF
        pending: pd.Timestamp | None = None
        for start, end, state in self._bounded_phases(turbine):
            if _same_state(state, NEITHER):
                pending = start
                continue
            if is_toggle(state):
                span = _signal_span(start, end, timing=state)  # type: ignore[arg-type]
                begins = span[0] if span is not None and span[0] is not None else first_record
                if begins is not None:
                    switches.append((pending, begins) if pending is not None else (begins, begins))
            elif _same_state(state, previous):
                if pending is not None:
                    spells.append((pending, start))  # type: ignore[arg-type]
            else:
                switches.append((pending, start) if pending is not None else self._widened(turbine, at=start))  # type: ignore[arg-type]
            previous, pending = state, None
        if pending is not None:
            spells.append((pending, pd.Timestamp(OPEN_END, tz=pending.tz)))
        return switches, spells

    def _widened(self, turbine: str, *, at: pd.Timestamp) -> Window:
        """Return a switch at ``at`` widened to the installation windows of ``turbine`` that hold it."""
        holding = [(a, b) for a, b in self.installation_windows.get(turbine, ()) if a <= at <= b]
        return (min(a for a, _ in holding), max(b for _, b in holding)) if holding else (at, at)

    def changeover(self, turbine: str) -> Window:
        """Return ``turbine``'s changeover ``[start, end)``: off before it, on from its end.

        Raises unless the modification switches ``turbine`` once, from off to on, with no toggle.
        """
        switches, _ = self._transitions(turbine, first_record=None) if self.mode != "toggle" else ([], [])
        final = [state for _, state in self.phases(turbine) if not _same_state(state, NEITHER)]
        if len(switches) != 1 or final[-1:] != [ON]:
            msg = f"modification {self.name!r} has no single changeover from off to on for {turbine!r}"
            raise ValueError(msg)
        return switches[0]

    def transition(self, turbine: str, *, within: Period = (None, None)) -> Window:
        """Return ``turbine``'s switch from off to on within ``within``, as ``[start, end)``.

        Phases are cut to ``within``; a toggle phase counts as neither state. The switch runs from the
        end of the off phase to the start of the on phase, widened to the installation windows that
        touch it. Raises unless the turbine is off and then on, once.
        """
        segments: list[tuple[pd.Timestamp | None, pd.Timestamp | None, str]] = []
        bounded = self._bounded_phases(turbine) if self.kind == MODIFICATION and self.affects(turbine) else []
        if not bounded:
            bounded = [(None, None, OFF)]
        elif bounded[0][0] is not None:
            bounded = [(None, bounded[0][0], OFF), *bounded]
        for phase_start, phase_end, state in bounded:
            start, end = _clipped(phase_start, phase_end, within=within)
            if start is not None and end is not None and end <= start:
                continue
            label = NEITHER if is_toggle(state) else str(state)
            if segments and segments[-1][2] == label:
                segments[-1] = (segments[-1][0], end, label)
            else:
                segments.append((start, end, label))
        definite = [state for _, _, state in segments if state != NEITHER]
        states = [state for i, state in enumerate(definite) if i == 0 or state != definite[i - 1]]
        where = _where(within)
        if states != [OFF, ON]:
            switches = sum(a != b for a, b in pairwise(states))
            if switches > 1:
                msg = (
                    f"modification {self.name!r} switches {turbine!r} {switches} times{where}; give the analysis a "
                    "period holding one switch from off to on"
                )
            else:
                msg = f"modification {self.name!r} does not switch {turbine!r} from off to on{where}"
            raise ValueError(msg)
        on_start = next(start for start, _, state in segments if state == ON)
        off_end: pd.Timestamp = [e for _, e, state in segments if state == OFF][-1]  # type: ignore[assignment]
        on_at: pd.Timestamp = on_start  # type: ignore[assignment]
        windows = self.installation_windows.get(turbine, ())
        touching = [(a, b) for a, b in windows if a <= on_at and b >= off_end]
        return min([off_end, *(a for a, _ in touching)]), max([on_at, *(b for _, b in touching)])

    def toggles_within(self, turbine: str, *, within: Period = (None, None)) -> bool:
        """Return whether ``turbine`` has a toggle phase overlapping ``within``."""
        for start, end in (_clipped(s, e, within=within) for s, e, _ in self._toggle_phases(turbine)):
            if start is None or end is None or start < end:
                return True
        return False

    def toggle_window(self, turbine: str, *, within: Period = (None, None)) -> Window:
        """Return ``turbine``'s toggle phase within ``within``, from its signal's start to the phase's end.

        A phase with no end, and no end to ``within``, ends one tick after its last stated record.
        Raises unless ``turbine`` has one toggle phase overlapping ``within``, with a stated record in it.
        """
        toggles = self._toggle_phases(turbine) if self.kind == MODIFICATION and self.affects(turbine) else []
        clipped = [(*_clipped(a, b, within=within), timing) for a, b, timing in toggles]
        clipped = [(a, b, timing) for a, b, timing in clipped if a is None or b is None or a < b]
        if len(clipped) != 1:
            msg = (
                f"modification {self.name!r} does not toggle {turbine!r} in one phase{_where(within)}; "
                f"it has {len(clipped)}"
            )
            raise ValueError(msg)
        start, end, timing = clipped[0]
        span = _signal_span(start, end, timing=timing)
        if span is None or span[0] is None or (end is None and span[1] is None):
            msg = f"modification {self.name!r} states no on or off record of {turbine!r}{_where(within)}"
            raise ValueError(msg)
        return span[0], end if end is not None else span[1] + TICK  # type: ignore[operator]

    def toggle_phases(self, turbine: str, *, first_record: pd.Timestamp) -> list[Window]:
        """Return the toggle phases of ``turbine``, ``[start, end)``; open at ``first_record`` and far off."""
        if self.kind != MODIFICATION or not self.affects(turbine):
            return []
        ahead = pd.Timestamp(OPEN_END, tz=first_record.tz)
        return [
            (first_record if a is None else a, ahead if b is None else b) for a, b, _ in self._toggle_phases(turbine)
        ]

    def change_windows(self, turbine: str, *, first_record: pd.Timestamp) -> list[Window]:
        """Return the windows ``[start, end)`` over which ``turbine`` changed under this modification.

        Each switch between states (see :meth:`_transitions`) and each installation window. A spell
        in neither state between two equal states is not a change window: the turbine counts as
        changed only while it lasts (:meth:`neither_windows`).

        :param first_record: where a toggle schedule without a start begins
        """
        if self.kind != MODIFICATION or not self.affects(turbine):
            return []
        switches, _ = self._transitions(turbine, first_record=first_record)
        return sorted({*switches, *self.installation_windows.get(turbine, ())})

    def neither_windows(self, turbine: str) -> list[Window]:
        """Return the spells in neither state of ``turbine`` that return it to the state before."""
        if self.kind != MODIFICATION or not self.affects(turbine):
            return []
        return self._transitions(turbine, first_record=None)[1]

    def signal_span(self, *, turbine: str | None = None) -> Period:
        """Return a toggle's span, from its first record in the on or off state to its last; None is open.

        :param turbine: the span of this turbine's toggle phases; of every turbine's together when None
        """
        if self.mode != "toggle":
            msg = f"modification {self.name!r} is not a toggle"
            raise ValueError(msg)
        found = [_signal_span(start, end, timing=timing) for start, end, timing in self._toggle_phases(turbine)]
        spans = [span for span in found if span is not None]
        if not spans:
            return None, None
        starts = [s for s, _ in spans]
        ends = [e for _, e in spans]
        first = None if any(s is None for s in starts) else min(starts)  # type: ignore[type-var]
        last = None if any(e is None for e in ends) else max(ends)  # type: ignore[type-var]
        return first, last

    def states(self, index: pd.DatetimeIndex, *, turbine: str) -> npt.NDArray[np.object_]:
        """Return ``turbine``'s state under the modification at each timestamp of ``index``.

        A turbine it leaves alone is off. Each phase gives its state from its start to the next
        phase's: a toggle frame its own state at each record, neither where it is in neither or
        missing and off before its first record in either state; a toggle schedule its on and off
        blocks. Installation windows are in neither state.
        """
        index = pd.DatetimeIndex(index)
        state: npt.NDArray[np.object_] = np.full(len(index), OFF, dtype=object)
        if self.kind != MODIFICATION or not self.affects(turbine):
            return state
        for start, end, phase in self._bounded_phases(turbine):
            inside = _between(index, start, end)
            if is_toggle(phase):
                state[inside] = _toggle_states(index[inside], timing=phase)  # type: ignore[arg-type]
            else:
                state[inside] = phase
        for start, end in self.installation_windows.get(turbine, ()):
            state[_between(index, start, end)] = NEITHER
        return state

    def settling(self, index: pd.DatetimeIndex, *, turbine: str) -> npt.NDArray[np.bool_]:
        """Return True where ``turbine``'s record at ``index`` starts within the settling time after a toggle switch.

        A switch is a change between on and off: between adjacent records of a toggle frame, or each
        half period of a schedule after its first, within a toggle phase. Always False for a turbine
        the modification leaves alone, outside a toggle phase, or with no settling time.
        """
        index = pd.DatetimeIndex(index)
        settling = np.zeros(len(index), dtype=bool)
        if self.settling_time <= NO_TIME or not len(index) or not self.affects(turbine):
            return settling
        for start, end, timing in self._toggle_phases(turbine):
            inside = _between(index, start, end)
            if not inside.any():
                continue
            within = index[inside]
            if isinstance(timing, ToggleSchedule):
                origin = timing.start if timing.start is not None else within.min()
                half = timing.period / 2
                since_origin = within - origin
                settling[inside] = np.asarray((since_origin >= half) & ((since_origin % half) < self.settling_time))
            else:
                settling[inside] = _settling(within, changes=_switches(timing), settling_time=self.settling_time)
        return settling

    def timeline(self, turbine: str) -> list[TimelineEntry]:
        """Return the change's entries on ``turbine``'s timeline, in date order.

        A modification's phases, then each installation window as a spell in neither state; an
        operating condition's or a data issue's windows.
        """
        if not self.affects(turbine):
            return []
        if self.kind == MODIFICATION:
            entries = [
                TimelineEntry(self.name, self.kind, start, end, TOGGLE if is_toggle(state) else str(state))
                for start, end, state in self._bounded_phases(turbine)
            ]
            entries += [
                TimelineEntry(self.name, self.kind, a, b, NEITHER)
                for a, b in self.installation_windows.get(turbine, ())
            ]
            return list(dict.fromkeys(entries))
        if self.kind == OPERATING_CONDITION:
            state = str(self.operating_state)
        else:
            state = MISSING_DATA if self.missing else ", ".join(sorted(self.withholds))
        return [TimelineEntry(self.name, self.kind, a, b, state) for a, b in self.windows(turbine)]


def placebo_toggle(change: Change, *, turbine: str, timing: Toggle) -> Change:
    """Return the toggle ``turbine`` never applied, with ``change``'s settling, cycle and datum, under its name."""
    return Change(
        name=change.name,
        kind=MODIFICATION,
        turbines=[turbine],
        timing=timing,
        settling_time=change.settling_time,
        toggle_cycle=change.cycle,
        toggle_datum=change.toggle_datum,
    )


def _withholds(withholds: Iterable[str] | str, *, name: str) -> frozenset[str]:
    """Return a data issue's withheld uses as a frozen set: :data:`ALL_USES` alone, or some of :data:`USES`."""
    uses = frozenset([withholds] if isinstance(withholds, str) else withholds)
    unknown = sorted(uses - {*USES, ALL_USES})
    if unknown or (ALL_USES in uses and len(uses) > 1):
        msg = f"change {name!r} withholds {sorted(uses)}; withholds is {ALL_USES!r} or some of {list(USES)}"
        raise ValueError(msg)
    return uses


def _is_time(value: object) -> bool:
    """Return whether ``value`` is a point in time."""
    return isinstance(value, (pd.Timestamp, dt.datetime, np.datetime64, str))


def _as_windows(value: object, *, name: str) -> tuple[Window, ...]:
    """Return one ``(start, end)`` window or a sequence of them as windows, rejecting one ending before it starts."""
    if isinstance(value, Sequence) and len(value) == 2 and all(_is_time(v) for v in value):  # noqa: PLR2004
        value = [value]
    if not isinstance(value, Sequence) or isinstance(value, str):
        msg = f"change {name!r}: a timing is a (start, end) window or a sequence of them, got {value!r}"
        raise TypeError(msg)
    windows = []
    for window in value:
        if not isinstance(window, Sequence) or len(window) != 2 or not all(_is_time(v) for v in window):  # noqa: PLR2004
            msg = f"change {name!r}: a window is (start, end), got {window!r}"
            raise ValueError(msg)
        start, end = pd.Timestamp(window[0]), pd.Timestamp(window[1])
        if end < start:
            msg = f"change {name!r} has a window that ends before it starts: {(start, end)}"
            raise ValueError(msg)
        windows.append((start, end))
    return tuple(sorted(windows))


def _checked_state(state: object, *, name: str) -> PhaseState:
    """Return a phase's state, rejecting one that is not a modification state or a toggle."""
    if isinstance(state, pd.DataFrame):
        validate_toggle_df(state)
        return state
    if isinstance(state, ToggleSchedule) or (isinstance(state, str) and state in CHANGE_STATES):
        return state
    msg = f"modification {name!r}: a phase's state is one of {list(CHANGE_STATES)} or a toggle, got {state!r}"
    raise ValueError(msg)


def _same_state(a: PhaseState, b: PhaseState) -> bool:
    """Return whether two phase states are the same: equal strings, or the same toggle."""
    if isinstance(a, str) and isinstance(b, str):
        return a == b
    return a is b


def _clipped(
    start: pd.Timestamp | None, end: pd.Timestamp | None, *, within: Period
) -> tuple[pd.Timestamp | None, pd.Timestamp | None]:
    """Return ``[start, end)`` cut to ``within``, a side None being open."""
    low, high = within
    if low is not None:
        start = low if start is None else max(start, low)
    if high is not None:
        end = high if end is None else min(end, high)
    return start, end


def _where(within: Period) -> str:
    """Return `` within start..end`` for a bounded ``within``, empty for an open one."""
    return "" if within == (None, None) else f" within {within[0]}..{within[1]}"


def _between(index: pd.DatetimeIndex, start: pd.Timestamp | None, end: pd.Timestamp | None) -> npt.NDArray[np.bool_]:
    """Return True at each timestamp of ``index`` in ``[start, end)``, a side None being open."""
    inside = np.ones(len(index), dtype=bool)
    if start is not None:
        inside &= np.asarray(index >= start)
    if end is not None:
        inside &= np.asarray(index < end)
    return inside


def _signal_span(start: pd.Timestamp | None, end: pd.Timestamp | None, *, timing: Toggle) -> Period | None:
    """Return a toggle phase's first and last record in the on or off state, a side None being open.

    None for a frame with no such record in the phase.
    """
    if isinstance(timing, ToggleSchedule):
        starts = [t for t in (timing.start, start) if t is not None]
        return (max(starts) if starts else None), None if end is None else end - TICK
    times = pd.DatetimeIndex(timing.index)
    flagged = times[(timing["toggle_on"] | timing["toggle_off"]).to_numpy(dtype=bool) & _between(times, start, end)]
    if not len(flagged):
        return None
    return flagged.min(), flagged.max()


def _toggle_states(index: pd.DatetimeIndex, *, timing: Toggle) -> npt.NDArray[np.object_]:
    """Return the state ``timing`` gives at each timestamp of ``index``."""
    if isinstance(timing, ToggleSchedule):
        return np.where(treated_mask(index, timing), ON, OFF).astype(object)
    on = timing["toggle_on"].to_numpy(dtype=bool)
    off = timing["toggle_off"].to_numpy(dtype=bool)
    own = np.select([on, off], [ON, OFF], default=NEITHER).astype(object)
    times = pd.DatetimeIndex(timing.index)
    state = pd.Series(own, index=times).reindex(index).to_numpy(dtype=object)
    state[pd.isna(state)] = NEITHER
    flagged = times[on | off]
    if len(flagged):
        state[np.asarray(index < flagged.min())] = OFF
    return state


def _switches(frame: pd.DataFrame) -> pd.DatetimeIndex:
    """Return the records of a toggle frame that switch between on and off from the record before."""
    on = frame["toggle_on"].to_numpy(dtype=bool)
    off = frame["toggle_off"].to_numpy(dtype=bool)
    changed = (on[1:] & off[:-1]) | (off[1:] & on[:-1])
    return pd.DatetimeIndex(frame.index)[1:][changed]


def _on_run_starts(frame: pd.DataFrame) -> pd.DatetimeIndex:
    """Return the first record of each run of on records of a toggle frame."""
    on = frame["toggle_on"].to_numpy(dtype=bool)
    return pd.DatetimeIndex(frame.index)[on & ~np.concatenate(([False], on[:-1]))]


def _settling(
    times: pd.DatetimeIndex, *, changes: pd.DatetimeIndex, settling_time: pd.Timedelta
) -> npt.NDArray[np.bool_]:
    """Return True at each of ``times`` from one of ``changes`` until ``settling_time`` after it."""
    if not len(changes):
        return np.zeros(len(times), dtype=bool)
    last = np.searchsorted(changes.to_numpy(), times.to_numpy(), side="right") - 1
    since = times - changes[np.clip(last, 0, None)]
    return (last >= 0) & np.asarray(since < settling_time)
