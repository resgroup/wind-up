"""Plan each subject of an analysis from the facts' change timelines.

:func:`plan_subjects` gives each subject its span and power references with the search and ranking of
:mod:`wind_up.analysis_period`. A prepost subject's changeover is its switch from off to on under
every measured modification; a toggled subject's span is its toggle phase. Every switch of another
modification of the subject bounds its span, and ``AnalysisSpec.period`` bounds every span.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from wind_up.analysis import PREPOST, TOGGLE
from wind_up.analysis_period import AnalysisPlan, plan_analysis, plan_toggle
from wind_up.analysis_warnings import AnalysisWarning
from wind_up.operating_state import VALID_UPLIFT_COL

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from wind_up.analysis import AnalysisSpec
    from wind_up.change import Change, Window
    from wind_up.facts import WindFarmFacts

# The step of the method that plans each subject's periods, for the warnings register.
PLAN_STEP = 7

PLANS_CSV = "plans.csv"
PLANS_COLUMNS = (
    "turbine",
    "planned",
    "pre_start",
    "pre_end",
    "post_start",
    "post_end",
    "pre_days",
    "post_days",
    "power_references",
    "reserves",
    "forced",
    "declared",
    "pool_rule_met",
    "reason",
)


@dataclass(frozen=True)
class Plans:
    """Each subject's plan, the subjects that could not be planned, and what planning warns of.

    :param plans: subject to its plan, in the analysis's order of subjects
    :param unplanned: subject to why it could not be planned
    :param warnings: a high warning per unplanned subject, and a medium one per toggle cut short by
        another modification's switch
    """

    plans: dict[str, AnalysisPlan] = field(default_factory=dict)
    unplanned: dict[str, str] = field(default_factory=dict)
    warnings: tuple[AnalysisWarning, ...] = ()

    def table(self) -> pd.DataFrame:
        """One row per subject, the planned ones first, with :data:`PLANS_COLUMNS`.

        ``pre_start`` and ``pre_end`` are empty for a subject with no before period, as in a toggle.
        Turbine lists are joined by ``;``. ``reason`` is why the pool rule does not hold, or why the
        subject could not be planned.
        """
        day = pd.Timedelta(days=1)
        rows: list[dict[str, object]] = [
            {
                "turbine": subject,
                "planned": True,
                "pre_start": plan.before[0] if plan.before[0] < plan.before[1] else pd.NaT,
                "pre_end": plan.before[1] if plan.before[0] < plan.before[1] else pd.NaT,
                "post_start": plan.after[0],
                "post_end": plan.after[1],
                "pre_days": round(plan.pre / day, 2),
                "post_days": round(plan.post / day, 2),
                "power_references": ";".join(plan.power_references),
                "reserves": ";".join(plan.reserves),
                "forced": ";".join(plan.forced),
                "declared": plan.declared,
                "pool_rule_met": plan.pool_rule_met,
                "reason": plan.pool_rule_reason,
            }
            for subject, plan in self.plans.items()
        ]
        rows += [{"turbine": subject, "planned": False, "reason": reason} for subject, reason in self.unplanned.items()]
        return pd.DataFrame(rows, columns=list(PLANS_COLUMNS))

    def write(self, out_dir: str | Path, *, analysis: str | None = None) -> Path:
        """Write :meth:`table` to ``out_dir`` and return its path.

        :param analysis: the analysis's name, which prefixes :data:`PLANS_CSV` when given
        """
        path = Path(out_dir) / (PLANS_CSV if analysis is None else f"{analysis}_{PLANS_CSV}")
        path.parent.mkdir(parents=True, exist_ok=True)
        self.table().to_csv(path, index=False)
        return path


def write_for_inspection(
    facts: WindFarmFacts, plans: Plans, *, analysis: AnalysisSpec, out_dir: str | Path | None
) -> None:
    """Write the facts' timeline and validity table and ``analysis``'s plans to ``out_dir``; nothing when ``None``."""
    if out_dir is None:
        return
    facts.write_timeline(out_dir)
    facts.write_validity(out_dir)
    plans.write(out_dir, analysis=analysis.name)


def mode_of(facts: WindFarmFacts, analysis: AnalysisSpec) -> str:
    """Return the analysis's mode: as given, or toggle when a measured modification toggles a subject in its period."""
    if analysis.mode is not None:
        return analysis.mode
    measured = [facts.modification(name) for name in analysis.changes]
    toggled = any(
        m.toggles_within(subject, within=analysis.period) for m in measured for subject in facts.subjects_of(analysis)
    )
    return TOGGLE if toggled else PREPOST


def uplift_validity(record_labels: pd.DataFrame, *, turbine_col: str) -> pd.DataFrame:
    """Return timestamps x turbines, True where a record is valid for uplift; a turbine without a record is False."""
    index = pd.DatetimeIndex(pd.unique(record_labels.index)).sort_values()
    rows = record_labels[[turbine_col, VALID_UPLIFT_COL]]
    rows = rows[~pd.MultiIndex.from_arrays([rows.index, rows[turbine_col].astype(str)]).duplicated()]
    wide = rows.pivot_table(index=rows.index, columns=turbine_col, values=VALID_UPLIFT_COL, aggfunc="first")
    return wide.reindex(index).fillna(value=False).astype(bool).rename(columns=str)


def plan_subjects(
    facts: WindFarmFacts,
    analysis: AnalysisSpec,
    *,
    spans: Mapping[str, Window] | None = None,
    force_references: bool = False,
    record_labels: pd.DataFrame | None = None,
) -> Plans:
    """Return each subject's plan of ``analysis``; see :meth:`~wind_up.facts.WindFarmFacts.plan`."""
    facts.check(analysis)
    layout = facts.layout
    mode = mode_of(facts, analysis)
    if mode == TOGGLE and len(analysis.changes) != 1:
        msg = (
            f"analysis {analysis.name!r} toggles {list(analysis.changes)}; a toggle analysis measures one modification"
        )
        raise ValueError(msg)
    labels = facts.record_labels() if record_labels is None else record_labels
    valid = uplift_validity(labels, turbine_col=facts.columns.turbine)
    valid = valid[_inside(pd.DatetimeIndex(valid.index), analysis.period)]
    times = pd.DatetimeIndex(facts.records.index)
    first_record, record_end = times.min(), times.max() + facts.timebase
    within = (
        first_record if analysis.period[0] is None else max(analysis.period[0], first_record),
        record_end if analysis.period[1] is None else min(analysis.period[1], record_end),
    )
    measured = [facts.modification(name) for name in analysis.changes]
    others = [m for m in facts.modifications if m.name not in analysis.changes]
    change_windows = {t: _change_windows(facts, turbine=t, first_record=first_record) for t in facts.turbine_names}
    selected = _selected(labels, analysis=analysis, turbine_col=facts.columns.turbine, index=valid.index)
    plans: dict[str, AnalysisPlan] = {}
    unplanned: dict[str, str] = {}
    warnings: list[AnalysisWarning] = []
    searched: dict[str, tuple[pd.Series, Callable[..., AnalysisPlan]]] = {}
    for subject in facts.subjects_of(analysis):
        candidates = _candidates(facts, analysis, subject=subject)
        switches = sorted(
            {
                w
                for m in others
                for w in (
                    *m.change_windows(subject, first_record=first_record),
                    *m.toggle_phases(subject, first_record=first_record),
                    *m.neither_windows(subject),
                )
            }
        )
        own_valid = valid
        if selected is not None and subject in valid.columns:
            own_valid = valid.copy()
            own_valid[subject] &= selected[subject].to_numpy() if subject in selected else False
        span = None if spans is None else spans.get(subject)
        try:
            if mode == TOGGLE:
                window = measured[0].toggle_window(subject, within=within)
                changeover = (window[0], window[0])
            else:
                window = None
                changeover = _changeover(measured, subject=subject, within=analysis.period)
            if span is not None or window is None:
                search = partial(
                    plan_analysis,
                    layout,
                    turbine=subject,
                    change_windows={**change_windows, subject: [changeover]},
                    valid=_bounded(own_valid, subject=subject, changeover=changeover, switches=switches),
                    candidates=candidates,
                    settings=analysis.plan_settings,
                )
                plans[subject] = search(
                    span=span, allow_change_overlap=candidates if span is not None and force_references else ()
                )
                if span is None and subject in own_valid.columns:
                    searched[subject] = (own_valid[subject], search)
            else:
                stretch, left_out = _longest_stretch(window, switches=switches)
                if left_out:
                    message = (
                        f"{subject}'s toggle {window[0]}..{window[1]} is cut to {stretch[0]}..{stretch[1]} by other "
                        f"changes: {', '.join(f'{a}..{b}' for a, b in left_out)}"
                    )
                    warnings.append(
                        AnalysisWarning(severity="medium", step=PLAN_STEP, turbine=subject, message=message)
                    )
                plans[subject] = plan_toggle(
                    layout,
                    turbine=subject,
                    span=stretch,
                    change_windows=change_windows,
                    valid=own_valid,
                    candidates=candidates,
                    settings=analysis.plan_settings,
                    references_required=not facts.measurement_references(analysis),
                )
        except ValueError as error:
            unplanned[subject] = str(error)
            message = f"{subject} could not be planned: {error}"
            warnings.append(AnalysisWarning(severity="high", step=PLAN_STEP, turbine=subject, message=message))
    plans = _sharing_spans(plans, searched=searched)
    if analysis.period[1] is not None:
        plans = {t: replace(p, end=min(p.end, analysis.period[1])) for t, p in plans.items()}
    return Plans(plans=plans, unplanned=unplanned, warnings=tuple(warnings))


def _sharing_spans(
    plans: dict[str, AnalysisPlan],
    *,
    searched: Mapping[str, tuple[pd.Series, Callable[..., AnalysisPlan]]],
) -> dict[str, AnalysisPlan]:
    """Return ``plans`` with one span for those sharing a changeover and power references, where it costs nothing.

    Among such plans, one's start moves to the earliest and its end to the latest when its subject has no
    record valid for uplift in between and the wider span gives it the same power references and valid
    time. Only the subjects in ``searched`` are moved: each with its valid records by timestamp, and
    what plans it over a span.
    """
    sharing: dict[tuple, list[str]] = {}
    for subject, plan in plans.items():
        if subject in searched:
            sharing.setdefault((plan.changeover, frozenset(plan.power_references)), []).append(subject)
    out = dict(plans)
    for members in sharing.values():
        start = min(plans[m].start for m in members)
        end = max(plans[m].end for m in members)
        for member in members:
            plan, (own, plan_over) = plans[member], searched[member]
            times = pd.DatetimeIndex(own.index)
            start_for = plan.start if own[(times >= start) & (times < plan.start)].any() else start
            end_for = plan.end if own[(times >= plan.end) & (times < end)].any() else end
            if (start_for, end_for) == (plan.start, plan.end):
                continue
            try:
                wider = replace(plan_over(span=(start_for, end_for)), declared=False)
            except ValueError:
                continue
            if (wider.power_references, wider.pre, wider.post) == (plan.power_references, plan.pre, plan.post):
                out[member] = wider
    return out


def _change_windows(facts: WindFarmFacts, *, turbine: str, first_record: pd.Timestamp) -> list[Window]:
    """Return ``turbine``'s change windows, toggle phases and spells in neither state under every modification."""
    windows = {
        w
        for m in facts.modifications
        for w in (
            *m.change_windows(turbine, first_record=first_record),
            *m.toggle_phases(turbine, first_record=first_record),
            *m.neither_windows(turbine),
        )
    }
    return sorted(windows)


def _selected(
    labels: pd.DataFrame, *, analysis: AnalysisSpec, turbine_col: str, index: pd.Index
) -> pd.DataFrame | None:
    """Return timestamps x turbines, True where a record holds every include label and no exclude label.

    None when the analysis selects by no label.
    """
    if not analysis.include_labels and not analysis.exclude_labels:
        return None
    kept = np.ones(len(labels), dtype=bool)
    for name in analysis.include_labels:
        kept &= labels[name].to_numpy(dtype=bool)
    for name in analysis.exclude_labels:
        kept &= ~labels[name].to_numpy(dtype=bool)
    rows = pd.DataFrame({turbine_col: labels[turbine_col].astype(str).to_numpy(), "kept": kept}, index=labels.index)
    rows = rows[~pd.MultiIndex.from_arrays([rows.index, rows[turbine_col]]).duplicated()]
    wide = rows.pivot_table(index=rows.index, columns=turbine_col, values="kept", aggfunc="first")
    return wide.reindex(index).fillna(value=False).astype(bool)


def _candidates(facts: WindFarmFacts, analysis: AnalysisSpec, *, subject: str) -> list[str]:
    """Return the turbines that may be ``subject``'s power references: those named, or every other turbine."""
    if analysis.references is not None:
        return [r for r in facts.turbine_references(analysis) if r != subject]
    return [t for t in facts.turbine_names if t != subject]


def _changeover(measured: Sequence[Change], *, subject: str, within: tuple) -> Window:
    """Return the span from the last record with every measured modification off to the first with all on."""
    switches = [m.transition(subject, within=within) for m in measured]
    return min(a for a, _ in switches), max(b for _, b in switches)


def _bounded(valid: pd.DataFrame, *, subject: str, changeover: Window, switches: Sequence[Window]) -> pd.DataFrame:
    """Return ``valid`` with ``subject``'s records cut to between its nearest other switches around ``changeover``.

    A switch ending at or before the changeover starts bounds the start; one starting at or after it
    ends bounds the end; one overlapping the changeover bounds neither.
    """
    if subject not in valid.columns:
        return valid
    first = max((b for _, b in switches if b <= changeover[0]), default=None)
    last = min((a for a, _ in switches if a >= changeover[1]), default=None)
    if first is None and last is None:
        return valid
    out = valid.copy()
    out[subject] &= _inside(pd.DatetimeIndex(valid.index), (first, last))
    return out


def _longest_stretch(window: Window, *, switches: Sequence[Window]) -> tuple[Window, list[Window]]:
    """Return the longest part of ``window`` clear of the ``switches``, and the switches inside it.

    Raises when the switches leave no part clear.
    """
    start, end = window
    inside = sorted((max(a, start), min(b, end)) for a, b in switches if a < end and b > start)
    if not inside:
        return window, []
    stretches = []
    cursor = start
    for a, b in inside:
        if a > cursor:
            stretches.append((cursor, a))
        cursor = max(cursor, b)
    if cursor < end:
        stretches.append((cursor, end))
    if not stretches:
        msg = f"other changes cover the whole toggle {start}..{end}"
        raise ValueError(msg)
    return max(stretches, key=lambda s: (s[1] - s[0], -s[0].value)), inside


def _inside(index: pd.DatetimeIndex, period: tuple) -> np.ndarray:
    """Return True at each timestamp of ``index`` in ``[start, end)``, a side None being open."""
    start, end = period
    inside = np.ones(len(index), dtype=bool)
    if start is not None:
        inside &= np.asarray(index >= start)
    if end is not None:
        inside &= np.asarray(index < end)
    return inside
