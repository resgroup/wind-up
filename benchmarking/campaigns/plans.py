"""Resolve an analysis plan per upgraded turbine from a campaign's public facts and its SCADA."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from benchmarking.campaigns.context import campaign_facts, upgrade_of
from benchmarking.harness.wind_rose import era5_rose, rose_label
from benchmarking.synthetic import treated_mask
from wind_up.analysis import AnalysisSpec
from wind_up.analysis_period import DEFAULT_PLAN_SETTINGS, AnalysisPlan, PlanSettings, valid_extents
from wind_up.operating_state import (
    VALID_UPLIFT_COL,
    OperatingStateConfig,
    apply_declarations,
    label_operating_states,
)
from wind_up.planning import uplift_validity

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import numpy.typing as npt

    from benchmarking.campaigns.declaration import CampaignSpec, Window
    from benchmarking.synthetic import ColumnSchema, ToggleSchedule
    from wind_up.record_selection import ChangeWindow

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CampaignPlans:
    """Each upgraded turbine's plan, and every turbine the selector could not plan with its reason.

    :param plans: upgraded turbine to its analysis plan
    :param unplanned: upgraded turbine to the selector's reason for giving up on it
    :param change_windows: the change windows the plans were chosen from, the upgraded turbines' included
    :param extents: each turbine's first to last record valid for uplift
    :param warnings: per upgraded turbine, the turbines with an indicator of an undeclared change
        inside its periods (itself included), each with the warning
    """

    plans: dict[str, AnalysisPlan] = field(default_factory=dict)
    unplanned: dict[str, str] = field(default_factory=dict)
    change_windows: dict[str, list[Window]] = field(default_factory=dict)
    extents: dict[str, Window] = field(default_factory=dict)
    warnings: dict[str, dict[str, str]] = field(default_factory=dict)


def with_wake_ranking(
    settings: PlanSettings, *, spec: CampaignSpec, era5_df: pd.DataFrame, source: str
) -> PlanSettings:
    """Return ``settings`` ranking references with the campaign's wake reach and the rose of ``era5_df``.

    :param settings: the period selector's settings
    :param spec: the campaign, for its reach
    :param era5_df: the reanalysis the rose is built from, over the campaign's data
    :param source: what the reanalysis is, for the reports
    """
    return replace(
        settings,
        wake_reach_d=spec.wake_reach_d,
        rose=era5_rose(era5_df),
        rose_source=rose_label(era5_df, source=source),
    )


def labelled_scada(spec: CampaignSpec, frame: pd.DataFrame, *, columns: ColumnSchema) -> pd.DataFrame:
    """Return ``frame`` with the step 2 labels: as given when it has them, else the generic states.

    A frame that has the labels is used as given, so it must already carry the campaign's operating state overrides and
    exclusions, as :func:`~benchmarking.campaigns.preparation.prepare_data` returns it. A frame labelled here
    takes them too.
    """
    if VALID_UPLIFT_COL in frame.columns:
        return frame
    index = pd.DatetimeIndex(frame.index.unique()).sort_values()
    timebase = pd.Timedelta(np.median(np.diff(index.to_numpy()))) if len(index) > 1 else pd.Timedelta(minutes=10)
    config = OperatingStateConfig()
    labelled = label_operating_states(
        frame, columns=columns, config=config, timebase=timebase, rated_power_kw=spec.rated_power_kw
    )
    return apply_declarations(
        labelled,
        turbine_col=spec.turbine_col,
        config=config,
        exclusions=spec.exclusions,
        overrides=spec.operating_state_overrides,
    )


def campaign_change_windows(spec: CampaignSpec) -> dict[str, list[Window]]:
    """Every turbine's installation windows, each upgraded turbine given one.

    A shared changeover is a window of no length at the changeover; a toggle campaign's is at the
    start of toggling.
    """
    windows = {t: list(w) for t, w in spec.installation_windows.items()}
    if spec.mode == "toggle":
        start = spec.treatment_start
        windows.update({t: [(start, start)] for t in spec.upgraded_turbines})
    else:
        windows.update({t: [spec.changeover_window(t)] for t in spec.upgraded_turbines})
    return windows


def change_windows_with_reach(spec: CampaignSpec) -> dict[str, list[ChangeWindow]]:
    """Every turbine's installation windows as the changed-upwind rule sees them, each with its reach.

    Every declared window and each upgrade.
    """
    windows = {t: list(w) for t, w in spec.installation_windows.items()}
    for turbine in spec.upgraded_turbines:
        windows[turbine] = sorted({*windows.get(turbine, []), *campaign_change_windows(spec)[turbine]})
    return {t: [(w0, w1, spec.reach_of(t, (w0, w1))) for w0, w1 in own] for t, own in windows.items()}


def other_windows(spec: CampaignSpec, turbine: str) -> list[Window]:
    """Return an upgraded turbine's declared installation windows other than its upgrade.

    A staggered campaign's only installation window is its upgrade. Under a shared changeover the upgrade
    is any window that contains the changeover, and every window of a toggle campaign is another change.
    """
    windows = list(spec.installation_windows.get(turbine, []))
    if spec.mode == "toggle":
        return windows
    if spec.upgrade_timing is None:
        return []
    changeover = pd.Timestamp(spec.upgrade_timing)  # type: ignore[arg-type]
    return [(w0, w1) for w0, w1 in windows if not w0 <= changeover <= w1]


def plans_for(
    spec: CampaignSpec,
    scada_df: pd.DataFrame,
    *,
    columns: ColumnSchema,
    settings: PlanSettings = DEFAULT_PLAN_SETTINGS,
    possible_changes: Mapping[str, Sequence[pd.Timestamp]] | None = None,
) -> CampaignPlans:
    """Return each upgraded turbine's plan, and the turbines no span could be found for.

    A turbine the selector cannot plan is reported with its reason rather than stopping the
    campaign, so the others are still analysed.

    Declared references are the candidates; otherwise every turbine not excluded is, the other
    upgraded turbines included. Under a declared span, declared references are forced in even when
    their change windows overlap it.

    :param spec: the campaign's public facts
    :param scada_df: long-format SCADA with the step 2 labels and the campaign's declarations applied, or
        labelled here with the generic states (see :func:`labelled_scada`); each side's length and each
        reference's coverage are read from its records valid for uplift
    :param columns: the schema ``scada_df`` is keyed by
    :param settings: how spans and references are chosen
    :param possible_changes: each turbine's indicators of an undeclared change; one inside a plan's
        periods is reported as a warning against that turbine
    """
    labelled = labelled_scada(spec, scada_df, columns=columns)
    valid = uplift_validity(labelled, turbine_col=spec.turbine_col)
    extents = valid_extents(valid)
    record = _record(valid)
    windows = campaign_change_windows(spec)
    excluded = set(spec.excluded_turbines)
    if spec.references_declared:
        candidates = [r for r in spec.candidate_references if r not in excluded]
    else:
        candidates = [
            r for r in dict.fromkeys([*spec.candidate_references, *spec.upgraded_turbines]) if r not in excluded
        ]
    facts = campaign_facts(spec, labelled, columns=columns)
    known = set(facts.turbine_names)

    plans: dict[str, AnalysisPlan] = {}
    unplanned: dict[str, str] = {}
    warnings: dict[str, dict[str, str]] = {}
    for turbine in sorted(spec.upgraded_turbines):
        span = _within_record(spec.period_for(turbine), record=record, turbine=turbine)
        others = other_windows(spec, turbine)
        analysis = AnalysisSpec(
            name=turbine,
            changes=upgrade_of(spec, turbine),
            subjects=[turbine],
            references=[r for r in candidates if r != turbine and r in known],
            mode=spec.mode,
            plan_settings=settings,
        )
        planned = facts.plan(
            analysis,
            spans=None if span is None else {turbine: span},
            force_references=spec.references_declared,
            record_labels=labelled,
        )
        if turbine in planned.unplanned:
            logger.warning("%s is not analysed: %s", turbine, planned.unplanned[turbine])
            unplanned[turbine] = planned.unplanned[turbine]
            continue
        plan = planned.plans[turbine]
        for reference in plan.forced:
            logger.warning(
                "%s: declared reference %s is used although its change windows overlap the span", turbine, reference
            )
        logger.info(
            "%s: analysis span %s..%s (%s), before %.0f days, after %.0f days, power references %s, pool rule %s",
            turbine,
            plan.start,
            plan.end,
            "declared" if plan.declared else "chosen",
            plan.pre / pd.Timedelta(days=1),
            plan.post / pd.Timedelta(days=1),
            list(plan.power_references),
            "met" if plan.pool_rule_met else f"NOT met: {plan.pool_rule_reason}",
        )
        plans[turbine] = plan
        warnings[turbine] = plan_warnings(plan, possible_changes=possible_changes or {})
        warnings[turbine].update({w.turbine: w.message for w in planned.warnings})
        inside = [(w0, w1) for w0, w1 in others if w0 < plan.end and w1 > plan.start]
        if inside:
            days = ", ".join(f"{w0:%Y-%m-%d}..{w1:%Y-%m-%d}" for w0, w1 in inside)
            warnings[turbine][turbine] = f"declared installation windows {days} inside the declared span"
        for other, warning in warnings[turbine].items():
            logger.warning("%s: %s: %s", turbine, other, warning)
    return CampaignPlans(plans=plans, unplanned=unplanned, change_windows=windows, extents=extents, warnings=warnings)


def _record(valid: pd.DataFrame) -> Window | None:
    """Return the SCADA record's first timestamp and the end of its last, one timebase after it."""
    index = pd.DatetimeIndex(valid.index)
    if index.empty:
        return None
    timebase = pd.Timedelta(np.median(np.diff(index.to_numpy()))) if len(index) > 1 else pd.Timedelta(minutes=10)
    return index[0], index[-1] + timebase


def _within_record(span: Window | None, *, record: Window | None, turbine: str) -> Window | None:
    """Return a declared span cut to the SCADA record, warning when it reached beyond it.

    No turbine has data beyond the record, so a span reaching past it would leave every turbine
    short of data over the whole span, and none a power reference.
    """
    if span is None or record is None:
        return span
    first, last = record
    cut = (max(span[0], first), min(span[1], last))
    if cut != span:
        logger.warning(
            "%s: the declared span %s..%s reaches beyond the SCADA record %s..%s; it is cut to %s..%s",
            turbine,
            span[0],
            span[1],
            first,
            last,
            cut[0],
            cut[1],
        )
    return cut


def plan_warnings(plan: AnalysisPlan, *, possible_changes: Mapping[str, Sequence[pd.Timestamp]]) -> dict[str, str]:
    """Return the warning against each turbine of ``plan`` with a possible undeclared change inside its periods.

    The test turbine is checked over its before and after periods, each power reference and reserve
    over the whole span.
    """
    found: dict[str, str] = {}
    windows = {plan.turbine: [plan.before, plan.after]}
    windows.update({r: [(plan.start, plan.end)] for r in (*plan.power_references, *plan.reserves)})
    for turbine, periods in windows.items():
        inside = sorted(t for t in possible_changes.get(turbine, ()) if any(s <= t < e for s, e in periods if s < e))
        if inside:
            days = ", ".join(t.strftime("%Y-%m-%d") for t in inside)
            found[turbine] = f"possible undeclared change on {days}"
    return found


def treated_activity(
    index: pd.DatetimeIndex, *, timing: pd.Timestamp | ToggleSchedule, window: Window
) -> npt.NDArray[np.bool_]:
    """Return the test turbine's treated rows within ``window``, its after period."""
    start, end = window
    in_activity = np.asarray((index >= start) & (index < end))
    return treated_mask(index, timing) & in_activity
