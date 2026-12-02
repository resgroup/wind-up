"""Plan each subject of an analysis from the facts' change timelines.

:func:`plan_subjects` gives each subject its span and power references with the search and ranking of
:mod:`wind_up.analysis_period`. A prepost subject's changeover is its switch from off to on under
every measured modification; a toggled subject's span is its toggle phase. Every switch of another
modification of the subject bounds its span, and ``AnalysisSpec.period`` bounds every span.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from wind_up.analysis import PREPOST, TOGGLE
from wind_up.analysis_period import AnalysisPlan, plan_analysis, plan_toggle
from wind_up.analysis_warnings import AnalysisWarning
from wind_up.operating_state import VALID_UPLIFT_COL

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from wind_up.analysis import AnalysisSpec
    from wind_up.change import Change, Window
    from wind_up.facts import WindFarmFacts

# The step of the method that plans each subject's periods, for the warnings register.
PLAN_STEP = 7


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
    mode = mode_of(facts, analysis)
    if mode == TOGGLE and len(analysis.changes) != 1:
        msg = (
            f"analysis {analysis.name!r} toggles {list(analysis.changes)}; a toggle analysis measures one modification"
        )
        raise ValueError(msg)
    labels = facts.record_labels() if record_labels is None else record_labels
    valid = uplift_validity(labels, turbine_col=facts.columns.turbine)
    valid = valid[_inside(pd.DatetimeIndex(valid.index), analysis.period)]
    first_record = pd.DatetimeIndex(facts.records.index).min()
    period_end = analysis.period[1]
    if period_end is None:
        period_end = pd.DatetimeIndex(facts.records.index).max() + facts.timebase
    measured = [facts.modification(name) for name in analysis.changes]
    others = [m for m in facts.modifications if m.name not in analysis.changes]
    works = {t: _works(facts, turbine=t, first_record=first_record) for t in facts.turbine_names}
    plans: dict[str, AnalysisPlan] = {}
    unplanned: dict[str, str] = {}
    warnings: list[AnalysisWarning] = []
    for subject in facts.subjects_of(analysis):
        candidates = _candidates(facts, analysis, subject=subject)
        switches = sorted({w for m in others for w in m.change_windows(subject, first_record=first_record)})
        span = None if spans is None else spans.get(subject)
        try:
            if mode == TOGGLE:
                window = measured[0].toggle_window(subject, within=(analysis.period[0], period_end))
                changeover = (window[0], window[0])
            else:
                window = None
                changeover = _changeover(measured, subject=subject, within=analysis.period)
            if span is not None or window is None:
                plans[subject] = plan_analysis(
                    facts.layout,
                    turbine=subject,
                    works={**works, subject: [changeover]},
                    valid=_bounded(valid, subject=subject, changeover=changeover, switches=switches),
                    candidates=candidates,
                    span=span,
                    allow_works_overlap=candidates if span is not None and force_references else (),
                    settings=analysis.plan_settings,
                )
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
                    facts.layout,
                    turbine=subject,
                    span=stretch,
                    works=works,
                    valid=valid,
                    candidates=candidates,
                    settings=analysis.plan_settings,
                )
        except ValueError as error:
            unplanned[subject] = str(error)
            message = f"{subject} could not be planned: {error}"
            warnings.append(AnalysisWarning(severity="high", step=PLAN_STEP, turbine=subject, message=message))
    return Plans(plans=plans, unplanned=unplanned, warnings=tuple(warnings))


def _works(facts: WindFarmFacts, *, turbine: str, first_record: pd.Timestamp) -> list[Window]:
    """Return ``turbine``'s change windows and spells in neither state under every modification."""
    windows = {
        w
        for m in facts.modifications
        for w in (*m.change_windows(turbine, first_record=first_record), *m.neither_windows(turbine))
    }
    return sorted(windows)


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
    """Return the longest part of ``window`` between the ``switches`` inside it, and the switches inside it."""
    start, end = window
    inside = sorted((max(a, start), min(b, end)) for a, b in switches if a < end and b > start)
    if not inside:
        return window, []
    edges = [start, *(edge for a, b in inside for edge in (a, b)), end]
    stretches = [(edges[i], edges[i + 1]) for i in range(0, len(edges), 2)]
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
