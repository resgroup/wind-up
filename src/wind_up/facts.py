"""The facts of a wind farm and what happened to it, as every method receives them.

:class:`WindFarmFacts` holds the records as measured, what their columns mean, the turbines, the
changes (:class:`~wind_up.change.Change`) and the analyst's declarations.
:meth:`WindFarmFacts.record_labels` labels every record with its operating state, its state under
each modification and the analyst's labels.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from wind_up.analysis_warnings import AnalysisWarning
from wind_up.change import (
    DATA_ISSUE,
    LABELS_STEP,
    MODIFICATION,
    NO_TIME,
    OPERATING_CONDITION,
    Change,
    Period,
    TimelineEntry,
    Window,
    placebo_toggle,
)
from wind_up.labels import (
    NEITHER,
    NORTHING,
    NORTHING_REASON_COL,
    REASON_SEPARATOR,
    UPLIFT,
    UPLIFT_REASON_COL,
    Label,
    change_state_column,
    settling_reason,
)
from wind_up.layout import LATITUDE_COL, LONGITUDE_COL, NAME_COL, ROTOR_DIAMETER_COL, Layout
from wind_up.operating_state import (
    STATE_COL,
    STATE_COLUMNS,
    VALID_NORTHING_COL,
    VALID_UPLIFT_COL,
    OperatingStateConfig,
    apply_declarations,
    declared_records,
    fill_grid,
    label_operating_states,
    signal_columns,
)
from wind_up.planning import Plans, plan_subjects
from wind_up.record_selection import NEAR_CHANGEOVER, ChangedInterval, changed_times, turbines_within_reach
from wind_up.schema import ROLE_RANGES, ROLE_RANGES_RATED, ROLE_UNITS
from wind_up.wake_reach import MAX_REACH_D

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import numpy.typing as npt

    from wind_up.analysis import AnalysisSpec
    from wind_up.record_selection import ChangedTimes, ChangeWindow
    from wind_up.schema import ColumnSchema

logger = logging.getLogger(__name__)

RATED_POWER_COL = "rated_power_kw"
TIMELINE_CSV = "timeline.csv"
TIMELINE_COLUMNS = ("turbine", *TimelineEntry._fields)
VALIDITY_CSV = "validity.csv"
VALIDITY_COLUMNS = ("name", "kind", "northing", "waking", "uplift")
HUB_HEIGHT_COL = "hub_height_m"
REQUIRED_TURBINE_COLUMNS = (NAME_COL, LATITUDE_COL, LONGITUDE_COL, RATED_POWER_COL)

# The record-label column an analysis's comparison is written to.
SIDE_COL = "side"

NorthOffset = tuple[str, pd.Timestamp, float]


@dataclass(frozen=True)
class NonTurbineMeasurement:
    """A mast or LiDAR: where it stands, what it measured and what its columns mean.

    :param name: its name, distinct from every turbine's
    :param latitude: degrees north
    :param longitude: degrees east
    :param records: its measurements on a time index
    :param columns: the role of each column a method may read, role to column name
    """

    name: str
    latitude: float
    longitude: float
    records: pd.DataFrame
    columns: Mapping[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class Reanalysis:
    """One reanalysis node: where it is and its records.

    :param name: the node's name
    :param latitude: degrees north
    :param longitude: degrees east
    :param records: the reanalysis records on a time index
    """

    name: str
    latitude: float
    longitude: float
    records: pd.DataFrame


@dataclass(frozen=True)
class WindFarmFacts:
    """What is true of a wind farm and what happened to it.

    :param records: long-format SCADA as measured, on a time index: every year supplied, nothing
        dropped; a value outside its role's range (:data:`~wind_up.schema.ROLE_RANGES`,
        :data:`~wind_up.schema.ROLE_RANGES_RATED`) is blanked with a warning
    :param columns: what the columns of ``records`` mean
    :param timebase: the records' period
    :param turbines: one row per turbine: ``name``, ``latitude``, ``longitude`` and
        ``rated_power_kw``; ``rotor_diameter_m`` and ``hub_height_m`` when a method needs them
    :param changes: the modifications, at least one, the operating conditions and the data issues
    :param operating_states: the site's operating states; the generic rules alone when omitted
    :param labels: the analyst's own labels
    :param north_offsets: the declared northing, ``(turbine, from, offset in degrees)``
    :param non_turbine_measurements: masts and LiDARs
    :param reanalysis: reanalysis nodes
    """

    records: pd.DataFrame
    columns: ColumnSchema
    timebase: pd.Timedelta
    turbines: pd.DataFrame
    changes: Sequence[Change]
    operating_states: OperatingStateConfig = field(default_factory=OperatingStateConfig)
    labels: Sequence[Label] = ()
    north_offsets: Sequence[NorthOffset] = ()
    non_turbine_measurements: Sequence[NonTurbineMeasurement] = ()
    reanalysis: Sequence[Reanalysis] = ()

    def __post_init__(self) -> None:
        """Freeze the collections and reject facts that contradict each other."""
        for name in (
            "changes",
            "labels",
            "north_offsets",
            "non_turbine_measurements",
            "reanalysis",
        ):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        self._check_records()
        self._check_turbines()
        rated = dict(zip(self.turbine_names, self.turbines[RATED_POWER_COL].astype(float), strict=True))
        object.__setattr__(self, "records", _blank_out_of_range(self.records, columns=self.columns, rated_kw=rated))
        self._check_changes()
        self._check_declarations()

    def _check_records(self) -> None:
        """Reject records without a time index, a required or named column, or a label not true or false."""
        if not isinstance(self.records.index, pd.DatetimeIndex):
            msg = "the records need a time index"
            raise TypeError(msg)
        if self.timebase <= NO_TIME:
            msg = f"the timebase must be positive, got {self.timebase}"
            raise ValueError(msg)
        self.columns.require_roles(["turbine", "active_power"])
        named = {
            "turbine": self.columns.turbine,
            "active_power": self.columns.active_power,
            **({} if self.columns.availability is None else {"availability": self.columns.availability}),
            **{f"label {label.name!r}": label.column for label in self.labels},
        }
        absent = {what: column for what, column in named.items() if column not in self.records.columns}
        if absent:
            msg = f"the records lack the column(s) {absent}"
            raise ValueError(msg)
        names = [label.name for label in self.labels]
        if len(set(names)) != len(names):
            msg = f"each label needs its own name; got {names}"
            raise ValueError(msg)
        for label in self.labels:
            values = self.records[label.column]
            if values.isna().any() or not values.isin([True, False]).all():
                msg = f"label {label.name!r}: column {label.column!r} must be true or false on every record, never NaN"
                raise ValueError(msg)

    def _check_turbines(self) -> None:
        """Reject a turbine table without its required columns, or records of a turbine it does not hold."""
        absent = [c for c in REQUIRED_TURBINE_COLUMNS if c not in self.turbines.columns]
        if absent:
            msg = f"the turbine table lacks {absent}; it carries {list(self.turbines.columns)}"
            raise ValueError(msg)
        names = self.turbine_names
        if len(set(names)) != len(names):
            msg = f"the turbine table names a turbine more than once: {names}"
            raise ValueError(msg)
        rated = self.turbines[RATED_POWER_COL].to_numpy(dtype=float)
        if not (np.isfinite(rated) & (rated > 0)).all():
            msg = "every turbine needs a rated power that is positive and finite"
            raise ValueError(msg)
        unknown = sorted({str(t) for t in self.records[self.columns.turbine].unique()} - set(names))
        if unknown:
            msg = f"the records hold {unknown}, which the turbine table does not"
            raise ValueError(msg)

    def _check_changes(self) -> None:
        """Reject no modification, two changes of one name, a change of an unknown turbine or operating state."""
        if not self.modifications:
            msg = "the facts need at least one modification"
            raise ValueError(msg)
        names = [c.name for c in self.changes]
        if len(set(names)) != len(names):
            msg = f"each change needs its own name; got {names}"
            raise ValueError(msg)
        known = set(self.turbine_names)
        states = self.operating_states.validity()
        for change in self.changes:
            unknown = sorted(set(change.turbines or ()) - known)
            if unknown:
                msg = f"change {change.name!r} names {unknown}, which the turbine table does not hold"
                raise ValueError(msg)
            if change.kind == OPERATING_CONDITION and change.operating_state not in states:
                msg = (
                    f"operating condition {change.name!r} takes the state {change.operating_state!r}, which is "
                    f"neither a declared site state nor a generic state"
                )
                raise ValueError(msg)

    def _check_declarations(self) -> None:
        """Reject north offsets naming an unknown turbine, and a measurement named like a turbine."""
        known = set(self.turbine_names)
        unknown = sorted({str(who) for who, *_ in self.north_offsets} - known)
        if unknown:
            msg = f"the north offsets name {unknown}, which the turbine table does not hold"
            raise ValueError(msg)
        clash = sorted({m.name for m in self.non_turbine_measurements} & known)
        if clash:
            msg = f"the non-turbine measurements {clash} carry a turbine's name"
            raise ValueError(msg)

    @property
    def turbine_names(self) -> list[str]:
        """Return every turbine's name, in the turbine table's order."""
        return [str(n) for n in self.turbines[NAME_COL]]

    @property
    def measurement_names(self) -> list[str]:
        """Return every non-turbine measurement's name, in declaration order."""
        return [m.name for m in self.non_turbine_measurements]

    def measurement_references(self, analysis: AnalysisSpec) -> list[str]:
        """Return the non-turbine measurements ``analysis`` names as references, in its order."""
        return [r for r in analysis.references or () if r in self.measurement_names]

    def turbine_references(self, analysis: AnalysisSpec) -> list[str]:
        """Return the analysis's candidate references that are turbines, in its order."""
        return [r for r in self.references_of(analysis) if r not in self.measurement_names]

    @property
    def layout(self) -> Layout:
        """Return the farm layout. Raises when the turbine table has no rotor diameter."""
        if ROTOR_DIAMETER_COL not in self.turbines.columns:
            msg = f"the turbine table has no {ROTOR_DIAMETER_COL!r} column, which a layout needs"
            raise ValueError(msg)
        return Layout.from_frame(self.turbines)

    def rated_power_kw(self, turbine: str) -> float:
        """Return ``turbine``'s rated power in kW."""
        return float(self._turbine_row(turbine)[RATED_POWER_COL])

    @property
    def modifications(self) -> tuple[Change, ...]:
        """Return the modifications, in declaration order."""
        return tuple(c for c in self.changes if c.kind == MODIFICATION)

    def change(self, name: str) -> Change:
        """Return the change called ``name``."""
        for change in self.changes:
            if change.name == name:
                return change
        msg = f"no change is called {name!r}; the facts hold {[c.name for c in self.changes]}"
        raise KeyError(msg)

    def modification(self, name: str) -> Change:
        """Return the modification called ``name``."""
        change = self.change(name)
        if change.kind != MODIFICATION:
            msg = f"change {name!r} is a {change.kind}, not a modification"
            raise ValueError(msg)
        return change

    def measured(self, analysis: AnalysisSpec) -> Change:
        """Return the modification ``analysis`` measures. Raises when it names more than one."""
        if len(analysis.changes) != 1:
            msg = f"analysis {analysis.name!r} measures {list(analysis.changes)}; a method measures one modification"
            raise ValueError(msg)
        return self.modification(analysis.changes[0])

    def timeline(self, turbine: str) -> list[TimelineEntry]:
        """Return ``turbine``'s entries of every change, by start, those from the first record first.

        Each entry is ``(change, kind, start, end, state)``: see :class:`~wind_up.change.TimelineEntry`.
        """
        if turbine not in self.turbine_names:
            msg = f"the turbine table does not hold {turbine!r}"
            raise KeyError(msg)
        entries = [entry for change in self.changes for entry in change.timeline(turbine)]
        return sorted(entries, key=lambda e: (e.start is not None, e.start if e.start is not None else 0))

    def timeline_table(self) -> pd.DataFrame:
        """One row per timeline entry of every turbine, in the turbine table's order, with :data:`TIMELINE_COLUMNS`."""
        rows = [(turbine, *entry) for turbine in self.turbine_names for entry in self.timeline(turbine)]
        return pd.DataFrame(rows, columns=list(TIMELINE_COLUMNS))

    def write_timeline(self, out_dir: str | Path) -> Path:
        """Write :meth:`timeline_table` to ``out_dir`` as :data:`TIMELINE_CSV` and return its path."""
        path = Path(out_dir) / TIMELINE_CSV
        path.parent.mkdir(parents=True, exist_ok=True)
        self.timeline_table().to_csv(path, index=False)
        return path

    def validity_table(self) -> pd.DataFrame:
        """One row per operating state and per label, with :data:`VALIDITY_COLUMNS`.

        ``northing`` and ``uplift`` say whether its records are valid for that use. ``waking`` is a
        state's waking state; it is empty for a label, which leaves the waking state as it is.
        """
        site = self.operating_states.site_states
        rows: list[tuple[object, ...]] = [
            (name, "site state" if name in site else "generic state", v.northing, v.waking, v.uplift)
            for name, v in self.operating_states.validity().items()
        ]
        rows += [
            (label.name, "label", NORTHING not in label.withholds, None, UPLIFT not in label.withholds)
            for label in self.labels
        ]
        return pd.DataFrame(rows, columns=list(VALIDITY_COLUMNS))

    def write_validity(self, out_dir: str | Path) -> Path:
        """Write :meth:`validity_table` to ``out_dir`` as :data:`VALIDITY_CSV` and return its path."""
        path = Path(out_dir) / VALIDITY_CSV
        path.parent.mkdir(parents=True, exist_ok=True)
        self.validity_table().to_csv(path, index=False)
        return path

    def _missing_windows(self) -> list[tuple[str | None, pd.Timestamp, pd.Timestamp]]:
        """Return the windows of the data issues whose records read as missing."""
        return [w for c in self.changes if c.kind == DATA_ISSUE and c.missing for w in c.declared_windows()]

    def _condition_windows(self) -> list[tuple[str | None, pd.Timestamp, pd.Timestamp, str]]:
        """Return the operating conditions' windows with their operating states."""
        return [
            (*w, str(c.operating_state))
            for c in self.changes
            if c.kind == OPERATING_CONDITION
            for w in c.declared_windows()
        ]

    def warnings(self) -> tuple[AnalysisWarning, ...]:
        """Return what the facts cannot support, for the warnings register."""
        found = tuple(w for modification in self.modifications for w in modification.warnings())
        if self.columns.availability is not None:
            return found
        message = "the records have no availability counter, so downtime could not be labelled"
        return (*found, AnalysisWarning(severity="medium", step=LABELS_STEP, turbine="all", message=message))

    def record_labels(self) -> pd.DataFrame:
        """Return the labels of every turbine's record at every timestamp, ordered by timestamp then turbine.

        One row per turbine and timestamp of the full grid, a record never supplied reading as
        missing. An operating condition's records take its operating state; a data issue
        withholding every use reads as missing. Columns: the turbine, the operating state and its
        three uses, the state under each modification (:func:`~wind_up.labels.change_state_column`),
        each analyst label under its name, and why a record is not valid for uplift or for
        northing. A record is valid for a use when its operating state allows it and no label or
        data issue on it withholds it; a record settling after a toggle switch is not valid for
        uplift or northing.

        Computed on each call; a caller that needs it more than once keeps the frame.
        """
        turbine_col = self.columns.turbine
        wanted = [turbine_col, *signal_columns(self.records, columns=self.columns)]
        wanted += [self.operating_states.site_state_column or turbine_col, *(label.column for label in self.labels)]
        grid = fill_grid(self.records[list(dict.fromkeys(wanted))], turbine_col=turbine_col, timebase=self.timebase)
        labelled = apply_declarations(
            self._generic_states(grid),
            turbine_col=turbine_col,
            config=self.operating_states,
            exclusions=self._missing_windows(),
            overrides=self._condition_windows(),
        )
        out = labelled[[turbine_col, *STATE_COLUMNS]].copy()
        index = pd.DatetimeIndex(out.index)
        turbines = out[turbine_col].astype(str).to_numpy()
        members = {name: turbines == name for name in pd.unique(turbines)}
        for modification in self.modifications:
            state = np.empty(len(out), dtype=object)
            for name, mine in members.items():
                state[mine] = modification.states(index[mine], turbine=name)
            out[change_state_column(modification.name)] = state
        held = {label.name: grid[label.column].eq(True).to_numpy(dtype=bool) for label in self.labels}  # noqa: FBT003
        for name, values in held.items():
            out[name] = values
        settling: dict[str, npt.NDArray[np.bool_]] = {}
        for modification in self.modifications:
            mask = np.zeros(len(out), dtype=bool)
            for name, mine in members.items():
                mask[mine] = modification.settling(index[mine], turbine=name)
            if mask.any():
                settling[settling_reason(modification.name)] = mask
        issues = [c for c in self.changes if c.kind == DATA_ISSUE]
        issue_masks = {
            c.name: declared_records(out, turbine_col=turbine_col, windows=c.declared_windows()) for c in issues
        }
        for use, valid_col, reason_col in (
            (UPLIFT, VALID_UPLIFT_COL, UPLIFT_REASON_COL),
            (NORTHING, VALID_NORTHING_COL, NORTHING_REASON_COL),
        ):
            withheld_by = {label.name: held[label.name] for label in self.labels if use in label.withholds}
            withheld_by |= {c.name: issue_masks[c.name] for c in issues if c.missing or use in c.withholds}
            withheld_by |= settling
            valid, reason = _validity(
                state=out[STATE_COL].to_numpy(dtype=object),
                state_valid=out[valid_col].to_numpy(dtype=bool),
                withheld_by=withheld_by,
            )
            out[valid_col] = valid
            out[reason_col] = reason
        return out

    def comparison_sides(self, analysis: AnalysisSpec, *, record_labels: pd.DataFrame) -> pd.Series:
        """Return the side of ``analysis``'s comparison each record is on: on, off or neither.

        A subject's record is on the side of its state under the measured modification when it lies
        within the analysis's period, within its own signal's span for a toggle, holds every include
        label and no exclude label. A placebo turbine's record is on the side its placebo timing
        gives, by the same rules. Every other record is on neither side. Validity for uplift is not applied.

        :param record_labels: the frame :meth:`record_labels` returned
        """
        modification = self.measured(analysis)
        self.check(analysis)
        index = pd.DatetimeIndex(record_labels.index)
        turbines = record_labels[self.columns.turbine].astype(str)
        compared = turbines.isin(self.subjects_of(analysis)).to_numpy(dtype=bool).copy()
        compared &= _within(index, analysis.period, end_inclusive=False)
        if modification.mode == "toggle":
            for subject in self.subjects_of(analysis):
                mine = (turbines == subject).to_numpy()
                outside = ~_within(index, modification.signal_span(turbine=subject), end_inclusive=True)
                compared[mine & outside] = False
        state = record_labels[change_state_column(modification.name)].to_numpy(dtype=object).copy()
        for turbine in analysis.placebo_timing:
            placebo = self.placebo_change(analysis, turbine=turbine)
            mine = (turbines == turbine).to_numpy()
            compared[mine] = _within(index[mine], analysis.period, end_inclusive=False) & _within(
                index[mine], placebo.signal_span(turbine=turbine), end_inclusive=True
            )
            state[mine] = placebo.states(index[mine], turbine=turbine)
        for name in analysis.include_labels:
            compared &= record_labels[name].to_numpy(dtype=bool)
        for name in analysis.exclude_labels:
            compared &= ~record_labels[name].to_numpy(dtype=bool)
        return pd.Series(np.where(compared, state, NEITHER), index=record_labels.index, name=SIDE_COL)

    def placebo_change(self, analysis: AnalysisSpec, *, turbine: str) -> Change:
        """Return the toggle ``turbine`` never applied in ``analysis``, with the modification's settling, cycle, datum.

        Its name is the modification's; its only turbine is ``turbine``.
        """
        return placebo_toggle(self.measured(analysis), turbine=turbine, timing=analysis.placebo_timing[turbine])

    def check(self, analysis: AnalysisSpec) -> None:
        """Raise when ``analysis`` names a modification, a turbine, a measurement or a label the facts do not hold.

        A subject is a turbine every measured modification affects; a reference is a turbine or a
        non-turbine measurement. Placebo timing is for an analysis of one toggled modification.
        """
        measured = [self.modification(name) for name in analysis.changes]
        known = set(self.turbine_names)
        named = [*(analysis.subjects or ()), *(r for r in analysis.references or () if r not in self.measurement_names)]
        unknown = sorted(set(named) - known)
        if unknown:
            msg = f"analysis {analysis.name!r} names {unknown}, which the turbine table does not hold"
            raise ValueError(msg)
        for modification in measured:
            outside = sorted(set(analysis.subjects or ()) - set(modification.turbines or ()))
            if outside:
                msg = f"analysis {analysis.name!r} has subjects {outside}, which {modification.name!r} does not affect"
                raise ValueError(msg)
        both = sorted(set(self.subjects_of(analysis)) & set(analysis.references or ()))
        if both:
            msg = f"analysis {analysis.name!r} names {both} as both subject and reference"
            raise ValueError(msg)
        labels = {label.name for label in self.labels}
        stray = sorted({*analysis.include_labels, *analysis.exclude_labels} - labels)
        if stray:
            msg = f"analysis {analysis.name!r} names the labels {stray}; the facts hold {sorted(labels)}"
            raise ValueError(msg)
        if analysis.placebo_timing:
            self._check_placebo(analysis, modification=self.measured(analysis))

    def _check_placebo(self, analysis: AnalysisSpec, *, modification: Change) -> None:
        """Raise unless each placebo is a turbine reference of ``analysis`` its toggle leaves alone."""
        if modification.mode != "toggle":
            msg = (
                f"analysis {analysis.name!r} gives placebo timing, which is for a toggle; "
                f"{modification.name!r} is not one"
            )
            raise ValueError(msg)
        placebos = set(analysis.placebo_timing)
        received = sorted(placebos & set(modification.turbines or ()))
        if received:
            msg = f"analysis {analysis.name!r} gives placebo timing to {received}, which {modification.name!r} affects"
            raise ValueError(msg)
        missing = sorted(placebos - set(self.turbine_references(analysis)))
        if missing:
            msg = (
                f"analysis {analysis.name!r} gives placebo timing to {missing}, which are not among its turbine"
                " references"
            )
            raise ValueError(msg)

    def subjects_of(self, analysis: AnalysisSpec) -> list[str]:
        """Return the analysis's subjects: those it names, or every turbine every measured modification affects."""
        if analysis.subjects is not None:
            return list(analysis.subjects)
        measured = [self.modification(name) for name in analysis.changes]
        return [t for t in measured[0].turbines or () if all(m.affects(t) for m in measured[1:])]

    def references_of(self, analysis: AnalysisSpec) -> list[str]:
        """Return the analysis's candidate references: those it names, or every turbine unchanged over its period.

        Those it names may include non-turbine measurements. A turbine is unchanged when, over the
        period, its state under every modification is one constant state of on or off. A turbine
        modified before the period starts is unchanged.
        """
        if analysis.references is not None:
            return list(analysis.references)
        subjects = set(self.subjects_of(analysis))
        index = pd.DatetimeIndex(self.records.index.unique()).sort_values()
        index = index[_within(index, analysis.period, end_inclusive=False)]
        return [t for t in self.turbine_names if t not in subjects and self._unchanged(t, index=index)]

    def plan(
        self,
        analysis: AnalysisSpec,
        *,
        spans: Mapping[str, Window] | None = None,
        force_references: bool = False,
        record_labels: pd.DataFrame | None = None,
    ) -> Plans:
        """Return each subject's span and power references for ``analysis``, from the change timelines.

        The mode is ``analysis.mode``, or toggle when a measured modification toggles a subject within the
        period. Only a subject's records holding the analysis's include labels and none of its exclude
        labels count towards its sides. A prepost subject's changeover runs from its last record with every
        measured modification off to its first with all on, within the period; a subject with no such
        switch, or more than one, cannot be planned. Its span is chosen around the changeover by
        ``analysis.plan_settings``, inside the period and between the nearest switches of the subject's
        other modifications. A toggled subject's span is its toggle phase within the period, cut to the
        longest stretch between other switches, and every eligible candidate is a power reference; it may
        have none when the analysis names a mast or LiDAR as a reference. A candidate is every other
        turbine, or the analysis's turbine references; it is eligible when no modification switches it
        inside the span and it is valid for uplift over ``reference_share`` of the subject's valid records in it.

        Raises when the turbine table has no ``rotor_diameter_m``: distances are in rotor diameters.

        :param analysis: the analysis to plan
        :param spans: per subject, a span used as given, as the YAML campaign runner declares one: it
            brackets the subject's changeover (a toggle's start), and the power references are ranked
            and cut to ``plan_settings.k`` as for a prepost plan
        :param force_references: over a given span, use every candidate that is valid for uplift
            over enough of it as a power reference even when a change of its overlaps the span
        :param record_labels: the frame :meth:`record_labels` returned, when the caller has it
        """
        return plan_subjects(
            self, analysis, spans=spans, force_references=force_references, record_labels=record_labels
        )

    def changed_turbines(
        self,
        analysis: AnalysisSpec,
        *,
        subject: str,
        span: Window,
        near: pd.Timedelta = NEAR_CHANGEOVER,
    ) -> ChangedTimes:
        """Return the times each turbine counts as changed while ``subject`` is measured over ``span``.

        The subject counts as changed throughout; a placebo turbine's own change is its placebo
        toggle's start. Every other turbine's change windows under every
        modification follow :func:`~wind_up.record_selection.changed_times` against the subject's own
        change under the measured modification; a turbine in a spell of neither state counts as
        changed while it is. A change counts only upwind of the turbines within its modification's reach.

        :param analysis: the analysis the subject belongs to
        :param subject: the turbine measured
        :param span: ``[start, end)`` of the records the measurement uses
        :param near: how close to the subject's change another change counts as changed throughout
        """
        start, end = span
        first_record = pd.DatetimeIndex(self.records.index).min()
        modification = self.measured(analysis)
        if subject in analysis.placebo_timing:
            modification = self.placebo_change(analysis, turbine=subject)
        own = modification.change_windows(subject, first_record=first_record)
        if not modification.affects(subject) or not own:
            msg = f"{modification.name!r} does not affect {subject!r}, so it is not a subject of {analysis.name!r}"
            raise ValueError(msg)
        changeover = own[0] if modification.mode == "toggle" else modification.changeover(subject)
        reaches = {u.name: MAX_REACH_D if u.reach_d is None else u.reach_d for u in self.modifications}
        change_windows: dict[str, list[ChangeWindow]] = {}
        for other in self.modifications:
            for turbine in self.turbine_names:
                windows = other.change_windows(turbine, first_record=first_record)
                change_windows.setdefault(turbine, []).extend((a, b, reaches[other.name]) for a, b in windows)
        layout = self.layout if min(reaches.values()) < MAX_REACH_D else None
        changed = changed_times(
            test_wtg=subject,
            change_windows={t: sorted(set(w)) for t, w in change_windows.items() if w},
            changeover=changeover,
            start=start,
            end=end,
            near=near,
            test_reach_d=reaches[modification.name],
            layout=layout,
        )
        for other in self.modifications:
            for turbine in self.turbine_names:
                intervals = tuple(
                    ChangedInterval(a, b, turbines_within_reach(layout, waker=turbine, reach_d=reaches[other.name]))
                    for a, b in other.neither_windows(turbine)
                    if a < end and b > start and turbine != subject
                )
                if intervals:
                    changed[turbine] = (*changed.get(turbine, ()), *intervals)
        return changed

    def _unchanged(self, turbine: str, *, index: pd.DatetimeIndex) -> bool:
        """Return whether ``turbine`` holds one on or off state under every modification over ``index``."""
        for modification in self.modifications:
            states = set(modification.states(index, turbine=turbine))
            if len(states) > 1 or NEITHER in states:
                return False
        return True

    def _turbine_row(self, turbine: str) -> pd.Series:
        """Return ``turbine``'s row of the turbine table."""
        rows = self.turbines[self.turbines[NAME_COL].astype(str) == turbine]
        if rows.empty:
            msg = f"the turbine table does not hold {turbine!r}"
            raise KeyError(msg)
        return rows.iloc[0]

    def _generic_states(self, grid: pd.DataFrame) -> pd.DataFrame:
        """Return ``grid`` with each record's operating state by wind-up's rules and the site's states."""
        turbines = grid[self.columns.turbine].astype(str)
        rated = turbines.map(dict(zip(self.turbine_names, self.turbines[RATED_POWER_COL].astype(float), strict=True)))
        ratings = pd.unique(rated.to_numpy())
        if len(ratings) <= 1:
            return self._label(grid, rated_power_kw=float(ratings[0]) if len(ratings) else 1.0)
        out = grid.copy()
        for column in STATE_COLUMNS:
            out[column] = None
        for rating in ratings:
            mine = (rated == rating).to_numpy()
            part = self._label(grid[mine], rated_power_kw=float(rating))
            for column in STATE_COLUMNS:
                out.loc[mine, column] = part[column].to_numpy()
        return out.astype({VALID_NORTHING_COL: bool, VALID_UPLIFT_COL: bool})

    def _label(self, records: pd.DataFrame, *, rated_power_kw: float) -> pd.DataFrame:
        """Return ``records`` labelled with their operating states at one rated power."""
        return label_operating_states(
            records,
            columns=self.columns,
            config=self.operating_states,
            timebase=self.timebase,
            rated_power_kw=rated_power_kw,
        )


def _blank_out_of_range(records: pd.DataFrame, *, columns: ColumnSchema, rated_kw: dict[str, float]) -> pd.DataFrame:
    """Return ``records`` with each role's values outside its inclusive range set to NaN, logging a warning per column.

    Returns ``records`` itself when nothing is blanked, a copy otherwise.

    :param rated_kw: each turbine's rated power, for the ranges in multiples of it
    """
    turbines = records[columns.turbine].astype(str)
    blanked: dict[str, np.ndarray] = {}
    for role, (low, high), rated in [
        *((role, bounds, False) for role, bounds in ROLE_RANGES.items()),
        *((role, bounds, True) for role, bounds in ROLE_RANGES_RATED.items()),
    ]:
        column = getattr(columns, role)
        if column is None or column not in records.columns:
            continue
        values = records[column].to_numpy(dtype=float)
        scale = turbines.map(rated_kw).to_numpy(dtype=float) if rated else 1.0
        with np.errstate(invalid="ignore"):
            outside = (values < low * scale) | (values > high * scale)
        if not outside.any():
            continue
        counts = pd.Series(turbines.to_numpy()[outside]).value_counts().sort_index()
        unit = ROLE_UNITS[role]
        bad = values[outside]
        found = f"value {bad[0]:g}" if len(bad) == 1 else f"values {bad.min():g} to {bad.max():g}"
        logger.warning(
            "blanked %s in %d record(s) of column %r, outside [%g, %g] %s; %s %s: %s",
            role,
            int(outside.sum()),
            column,
            low,
            high,
            f"x rated {unit}" if rated else unit,
            found,
            unit,
            ", ".join(f"{name} {count}" for name, count in counts.items()),
        )
        blanked[column] = np.where(outside, np.nan, values)
    return records.assign(**blanked) if blanked else records


def _within(index: pd.DatetimeIndex, period: Period, *, end_inclusive: bool) -> npt.NDArray[np.bool_]:
    """Return True at each timestamp of ``index`` inside ``period``, a side of None being open."""
    start, end = period
    inside = np.ones(len(index), dtype=bool)
    if start is not None:
        inside &= np.asarray(index >= start)
    if end is not None:
        inside &= np.asarray(index <= end) if end_inclusive else np.asarray(index < end)
    return inside


def _validity(
    *,
    state: npt.NDArray[np.object_],
    state_valid: npt.NDArray[np.bool_],
    withheld_by: Mapping[str, npt.NDArray[np.bool_]],
) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.object_]]:
    """Return each record's validity for a use and, where it is not valid, the state and labels that say so."""
    valid = state_valid.copy()
    reason = np.where(state_valid, "", state).astype(object)
    for name, withheld in withheld_by.items():
        valid &= ~withheld
        joined = np.where(reason == "", name, reason + REASON_SEPARATOR + name)
        reason = np.where(withheld, joined, reason).astype(object)
    return valid, reason
