"""v0's binned power curve method behind the v1 interface.

``BinnedPowerCurveMethod`` preprocesses the facts' whole record once with v0, whatever the analyses,
plans each analysis (:meth:`~wind_up.facts.WindFarmFacts.plan`), then compares each group of subjects
that share a plan against the plan's power references (``run_wind_up_analysis``) and combines each
subject's test-reference results with v0's ``combine_results``. The northing is the facts' declared
north offsets; :func:`wind_up.run` finds them when none are declared. Each comparison is configured
from three places:

* the facts: the turbines and their positions, the non-turbine measurements, the reanalysis
  nodes, the north offsets, the exclusions and installation windows, the modification's timing and
  settling time, and the timebase;
* the analysis and its plans: the subjects, each group's span, changeover and power references,
  and which uplift it reports (an AEP uplift turns on v0's long-term distribution, a campaign uplift
  turns it off; both come from one comparison);
* the method's own ``options``, any field of v0's ``WindUpConfig`` the facts and the analysis do
  not set, and ``turbine_type``, the fields of v0's ``TurbineType`` beyond rotor diameter and
  rated power.

v0 keeps its own filters and waking rule and reads the records as measured. A record the facts
withhold from the uplift by a label or an operating state override reaches v0 flagged in its
``exclude_row`` column, which v0 treats as it treats an excluded period. A subject's record an
analysis's labels leave out, and a timestamp at which the subject or one of its references is in a
spell of neither state of a modification, reach v0 as comparison exclusions: v0 preprocesses them
and counts them in the long-term distribution, and leaves them out of the subject's test-reference
comparisons.
"""

from __future__ import annotations

import dataclasses
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from wind_up.analysis import (
    AEP,
    CAMPAIGN,
    NET,
    PER_TURBINE_COLUMNS,
    TOGGLE,
    AnalysisOutput,
    combine_subjects,
    subjects_only,
)
from wind_up.analysis_warnings import AnalysisWarning
from wind_up.change import DATA_ISSUE, OPERATING_CONDITION
from wind_up.labels import OFF, ON, UPLIFT
from wind_up.layout import LATITUDE_COL, LONGITUDE_COL, NAME_COL, ROTOR_DIAMETER_COL
from wind_up.method import MethodConfigurationError
from wind_up.planning import mode_of, write_for_inspection
from wind_up.subject import NOT_MEASURED, PLACEBO_NOT_MEASURED
from wind_up.toggle import ToggleSchedule, build_toggle_df
from wind_up_v0.combine_results import _calculate_total_uplift_of_turbine_group, combine_results
from wind_up_v0.constants import TIMESTAMP_COL, DataColumns
from wind_up_v0.interface import AssessmentInputs, PrePostSplitter
from wind_up_v0.main_analysis import run_wind_up_analysis
from wind_up_v0.models import Asset, MastOrLidar, PlotConfig, PrePost, Turbine, TurbineType, WindUpConfig
from wind_up_v0.pp_analysis import CAMPAIGN_SUFFIX
from wind_up_v0.reanalysis_data import MastOrLiDARDataset, ReanalysisDataset
from wind_up_v0.smart_data import add_smart_lat_long_to_cfg

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from wind_up.analysis import AnalysisSpec
    from wind_up.analysis_period import AnalysisPlan
    from wind_up.change import Change
    from wind_up.facts import WindFarmFacts
    from wind_up.schema import ColumnSchema

# v0's configuration fields the facts and the analysis set.
FACT_FIELDS = frozenset(
    {
        "assessment_name",
        "timebase_s",
        "out_dir",
        "test_wtgs",
        "ref_wtgs",
        "non_wtg_ref_names",
        "upgrade_first_dt_utc_start",
        "analysis_last_dt_utc_start",
        "asset",
        "exclusion_periods_utc",
        "northing_corrections_utc",
        "optimize_northing_corrections",
        "use_lt_distribution",
        "report_campaign_uplift",
    }
)
# v0's toggle fields an option may set; the rest come from the facts.
TOGGLE_OPTIONS = frozenset(
    {"name", "detrend_data_selection", "pairing_filter_method", "pairing_filter_timedelta_seconds"}
)
# v0's turbine type fields the turbine table sets.
TURBINE_TYPE_FACTS = frozenset({"rotor_diameter_m", "rated_power_kw"})

# The column v0 reads to drop a record as it drops an excluded period.
EXCLUDE_ROW_COL = "exclude_row"

# A measurement's column roles v0 reads.
WIND_SPEED_ROLE = "wind_speed"
WIND_DIRECTION_ROLE = "wind_direction"

# v0's column for each role of the facts' column schema.
V0_COLUMN_OF_ROLE = {
    "active_power": DataColumns.active_power_mean,
    "reactive_power": DataColumns.reactive_power_mean,
    "wind_speed": DataColumns.wind_speed_mean,
    "wind_speed_sd": DataColumns.wind_speed_sd,
    "nacelle_position": DataColumns.yaw_angle_mean,
    "nacelle_position_min": DataColumns.yaw_angle_min,
    "nacelle_position_max": DataColumns.yaw_angle_max,
    "pitch": DataColumns.pitch_angle_mean,
    "gen_rpm": DataColumns.gen_rpm_mean,
    "ambient_temp": DataColumns.ambient_temp,
}

# The step of the method each warning belongs to, for the warnings register.
NORTHING_STEP = 4
MEASURE_STEP = 10
COMBINE_STEP = 16

PREPROCESSING_DIR = "preprocessing"

LT_WEEK_BEFORE_TOGGLE = pd.Timedelta(days=7)

# The per-turbine table's columns: every method's, then what v0 made each sigma from.
_COLUMNS = (*PER_TURBINE_COLUMNS, "aep_sigma_test", "aep_sigma_ref", "campaign_sigma_test", "campaign_sigma_ref")

# v0's fields that have no default and are not facts.
REQUIRED_OPTIONS = ("years_for_lt_distribution", "years_for_detrend", "ws_bin_width")


def v0_records(records: pd.DataFrame, *, columns: ColumnSchema, timebase: pd.Timedelta) -> pd.DataFrame:
    """Return ``records`` with v0's column names, the turbine column ``TurbineName`` and a ``ShutdownDuration``.

    Each role's column takes v0's name unless a column of that name is already there. Without a
    ``ShutdownDuration`` column it is the period less the availability counter, missing where the
    counter is; a ``ShutdownDuration`` column already there is kept as given.
    Raises without either.
    """
    renames = {columns.turbine: DataColumns.turbine_name}
    for role, v0_name in V0_COLUMN_OF_ROLE.items():
        column = getattr(columns, role)
        if column is not None and column != v0_name and v0_name not in records.columns:
            renames[column] = v0_name
    out = records.rename(columns=renames)
    if DataColumns.shutdown_duration not in out.columns:
        if columns.availability is None:
            msg = "v0 reads a ShutdownDuration column; the records have none and no availability role to derive it"
            raise MethodConfigurationError(msg)
        period = timebase.total_seconds()
        out[DataColumns.shutdown_duration] = period - out[columns.availability]
    return out.rename_axis(index=TIMESTAMP_COL)


@dataclass
class BinnedPowerCurveMethod:
    """v0's binned power curve method, one v0 comparison per group of subjects sharing a plan.

    Requires the turbine table's ``rotor_diameter_m``, the records' turbine and power roles and,
    when the records carry no ``ShutdownDuration`` column, the availability role, from which
    :func:`v0_records` derives it; give the records a ``ShutdownDuration`` column to keep a downtime
    definition of your own. Reads every
    non-turbine measurement the analysis names as a reference through its ``wind_speed`` and
    ``wind_direction`` column roles, and every reanalysis node by its name. Gives the uplift the
    analysis reports with v0's sigma. A group of subjects gets v0's total uplift of the group, or, when
    the analysis asks for the ``net`` combination, the net uplift of :func:`wind_up.combine_subjects`
    and no sigma; that function gives the net uplift's sigma as a range.

    :param name: method name shown in the outputs
    :param options: fields of v0's ``WindUpConfig`` the facts and the analysis do not set, by name;
        ``toggle`` holds a mapping of v0's toggle fields among ``name``, ``detrend_data_selection``,
        ``pairing_filter_method`` and ``pairing_filter_timedelta_seconds``. Dates v0 works out from
        its ``years_*`` fields when not given, as its YAML loader does.
    :param turbine_type: fields of v0's ``TurbineType`` beyond rotor diameter and rated power, given to every turbine
    :param site_name: the wind farm's name in v0's outputs
    :param auto_choose_refs: let ``combine_results`` keep only the references that agree best
    :param to_v0_records: converts the facts' records to v0's columns; :func:`v0_records` when ``None``
    :param out_dir: where each run's folder is written, named for the analysis; a temp dir when ``None``
    :param save_plots: also write v0's plots
    :param per_turbine_plots: with ``save_plots``, also write v0's preprocessing plots of each turbine
        beside those of each turbine type
    :param cache_dir: v0's cache of prepared inputs; none when ``None``
    :param turbine_wind_measurement: a declared mast or LiDAR to supply missing turbine wind speed
        and nacelle direction columns, matched by timestamp
    :param default_pitch_deg: blade pitch to use if the turbine records have no pitch column
    :param default_gen_rpm: generator speed to use if the turbine records have no generator speed column
    """

    name: str = "binned_power_curve"
    options: Mapping[str, Any] = field(default_factory=dict)
    turbine_type: Mapping[str, Any] = field(default_factory=dict)
    site_name: str = "wind farm"
    auto_choose_refs: bool = True
    to_v0_records: Callable[[pd.DataFrame], pd.DataFrame] | None = None
    out_dir: Path | None = None
    save_plots: bool = False
    per_turbine_plots: bool = True
    cache_dir: Path | None = None
    turbine_wind_measurement: str | None = None
    default_pitch_deg: float | None = None
    default_gen_rpm: float | None = None

    def __post_init__(self) -> None:
        """Reject options the facts or the analysis set and fields v0 does not have."""
        set_by_facts = sorted(set(self.options) & FACT_FIELDS)
        if set_by_facts:
            msg = f"{self.name}: options {set_by_facts} come from the facts and the analysis"
            raise MethodConfigurationError(msg)
        unknown = sorted(set(self.options) - set(WindUpConfig.model_fields))
        if unknown:
            msg = f"{self.name}: options {unknown} are not fields of v0's WindUpConfig"
            raise MethodConfigurationError(msg)
        toggle = sorted(set(self.options.get("toggle", {})) - TOGGLE_OPTIONS)
        if toggle:
            msg = f"{self.name}: toggle options {toggle} are not among {sorted(TOGGLE_OPTIONS)}"
            raise MethodConfigurationError(msg)
        turbine_type = sorted(set(self.turbine_type) - (set(TurbineType.model_fields) - TURBINE_TYPE_FACTS))
        if turbine_type:
            msg = f"{self.name}: turbine_type fields {turbine_type} are facts or not fields of v0's TurbineType"
            raise MethodConfigurationError(msg)

    def estimate(self, facts: WindFarmFacts, analyses: Sequence[AnalysisSpec]) -> list[AnalysisOutput]:
        """Answer each analysis with v0's run over its subjects, against its references.

        v0 preprocesses the whole record once, for every analysis and report. A run that fails for
        want of data leaves every subject of the analysis unmeasured. Raises when an analysis measures
        several modifications.
        """
        for analysis in analyses:
            facts.check(analysis)
            if len(analysis.changes) != 1:
                msg = (
                    f"{self.name} measures one modification; analysis {analysis.name!r} measures "
                    f"{list(analysis.changes)}"
                )
                raise MethodConfigurationError(msg)
        if ROTOR_DIAMETER_COL not in facts.turbines.columns:
            msg = f"{self.name} needs the turbine table's {ROTOR_DIAMETER_COL!r}"
            raise MethodConfigurationError(msg)
        facts.columns.require_roles(["turbine", "active_power"])
        labels = facts.record_labels() if analyses else None
        preprocessing = _Preprocessing(self, facts)
        return [
            self._answer(facts, analysis, preprocessing=preprocessing, record_labels=labels) for analysis in analyses
        ]

    def _answer(
        self,
        facts: WindFarmFacts,
        analysis: AnalysisSpec,
        *,
        preprocessing: _Preprocessing,
        record_labels: pd.DataFrame | None = None,
    ) -> AnalysisOutput:
        """Run v0 once per uplift the analysis reports, per group of subjects with one plan, and give its results.

        A subject's row is its group's result for it, with v0's ``sigma``: its own ``sigma_test``, no less
        than its group's ``sigma_ref``. Both are beside it, as ``aep_sigma_test`` and ``aep_sigma_ref`` or
        the ``campaign_`` ones. In a prepost analysis
        each reference v0 tested against the group's other references is a placebo row. In a toggle
        analysis each turbine with placebo timing is one, for every subject, from the first group v0
        tested it in; one v0 did not test, which it does only with more than one reference, stays a
        row of NaN with a medium warning. A subject that cannot be planned is a row of NaN.
        """
        planned = facts.plan(analysis, record_labels=record_labels)
        write_for_inspection(facts, planned, analysis=analysis, out_dir=self.out_dir)
        subjects = facts.subjects_of(analysis)
        groups = _groups(planned.plans, subjects=subjects)
        toggle = mode_of(facts, analysis) == TOGGLE
        warnings: list[AnalysisWarning] = [*facts.warnings(), *planned.warnings, *self._northing_warnings(facts)]
        empty = {c: np.nan for c in _COLUMNS if c not in ("turbine", "placebo", "placebo_for")}
        rows = {t: {"turbine": t, **empty, "placebo": False, "placebo_for": None} for t in subjects}
        placebo_rows: dict[tuple[str, str], dict[str, Any]] = {}
        declared_for = ", ".join(subjects)
        if toggle:
            for turbine in analysis.placebo_timing:
                placebo_rows[turbine, declared_for] = {
                    "turbine": turbine,
                    **empty,
                    "placebo": True,
                    "placebo_for": declared_for,
                }
        per_reference: list[pd.DataFrame] = []
        combined: dict[str, list[pd.DataFrame]] = {}
        reports = [r for r in (AEP, CAMPAIGN) if r in analysis.report]
        run = self._run_or_reason(facts, analysis, groups=groups, reports=reports, preprocessing=preprocessing)
        for report in reports:
            if isinstance(run, str):
                for _, members in groups:
                    for subject in members:
                        message = f"{NOT_MEASURED}{self.name} could not run for the {report} uplift: {run}"
                        warnings.append(
                            AnalysisWarning(severity="high", step=MEASURE_STEP, turbine=subject, message=message)
                        )
                continue
            for (plan, members), (trdf, tdf) in zip(groups, run[report], strict=True):
                per_reference.append(trdf.assign(report=report, plan=_plan_label(plan)))
                if isinstance(tdf, str):
                    for subject in members:
                        message = (
                            f"{NOT_MEASURED}v0 could not combine the {report} uplift's test-reference results: {tdf}"
                        )
                        warnings.append(
                            AnalysisWarning(severity="high", step=MEASURE_STEP, turbine=subject, message=message)
                        )
                    continue
                measured = tdf[tdf["test_wtg"].isin(members) & ~tdf["is_ref"]].set_index("test_wtg")
                combined.setdefault(report, []).append(measured)
                for subject in members:
                    if subject in measured.index:
                        _fill(rows[subject], report=report, result=measured.loc[subject], pairs=trdf, turbine=subject)
                _fill_placebos(
                    placebo_rows,
                    tested=tdf[tdf["is_ref"]].set_index("test_wtg"),
                    pairs=trdf,
                    report=report,
                    declared=list(analysis.placebo_timing) if toggle else None,
                    placebo_for=declared_for if toggle else ", ".join(members),
                    warnings=warnings,
                )
        per_turbine = pd.DataFrame([*rows.values(), *placebo_rows.values()], columns=list(_COLUMNS)).astype(
            {"placebo": bool}
        )
        headline = self._headline(
            analysis,
            per_turbine=per_turbine,
            combined={r: pd.concat(m) for r, m in combined.items()},
            groups=len(groups),
            warnings=warnings,
        )
        return AnalysisOutput(
            analysis=analysis,
            **headline,
            per_turbine=per_turbine,
            per_reference=pd.concat(per_reference, ignore_index=True) if per_reference else None,
            warnings=tuple(warnings),
            plans=planned.plans,
        )

    def _northing_warnings(self, facts: WindFarmFacts) -> list[AnalysisWarning]:
        """Return a medium warning when the facts declare no north offsets for the nacelle positions v0 reads."""
        if facts.north_offsets or facts.columns.nacelle_position is None:
            return []
        message = (
            f"{self.name}: the facts declare no north offsets, so v0 reads the nacelle positions as they are; "
            "wind_up.run finds the offsets before the methods run"
        )
        return [AnalysisWarning(severity="medium", step=NORTHING_STEP, turbine="all", message=message)]

    def _headline(
        self,
        analysis: AnalysisSpec,
        *,
        per_turbine: pd.DataFrame,
        combined: Mapping[str, pd.DataFrame],
        groups: int,
        warnings: list[AnalysisWarning],
    ) -> dict[str, float]:
        """Return the analysis's uplift and sigma for each report v0 combined, from its subjects' results.

        One subject gives its own. One group of several gives v0's total uplift of the group, or for a
        ``net`` combination the net uplift and no sigma, with a low warning added to ``warnings``.
        Several groups give :func:`~wind_up.analysis.combine_subjects` by the analysis's combination.
        """
        if not combined:
            return {}
        subjects = subjects_only(per_turbine)
        if len(subjects) == 1 or (groups == 1 and analysis.combination != NET):
            return {
                f"{report}_{figure}": value
                for report, measured in combined.items()
                for figure, value in zip(("uplift", "sigma"), _group_total(measured), strict=True)
            }
        result = combine_subjects(
            AnalysisOutput(analysis=analysis, per_turbine=per_turbine), combination=analysis.combination
        )
        if analysis.combination == NET:
            message = (
                f"{self.name} gives no sigma for a group's net uplift; each subject's sigma is in per_turbine, and "
                "wind_up.combine_subjects gives the group's as a range"
            )
            warnings.append(AnalysisWarning(severity="low", step=COMBINE_STEP, turbine="all", message=message))
        return {
            f"{report}_{figure}": getattr(result, f"{report}_{figure}")
            for report in combined
            for figure in ("uplift", "sigma")
        }

    def _run_or_reason(
        self,
        facts: WindFarmFacts,
        analysis: AnalysisSpec,
        *,
        groups: Sequence[tuple[AnalysisPlan, list[str]]],
        reports: Sequence[str],
        preprocessing: _Preprocessing,
    ) -> dict[str, list[tuple[pd.DataFrame, pd.DataFrame | str]]] | str:
        """Return :meth:`_run`'s results, or why v0 could not run for want of data."""
        if not groups:
            return "no subject could be planned"
        try:
            return self._run(facts, analysis, groups=groups, reports=reports, preprocessing=preprocessing)
        except MethodConfigurationError:
            raise
        except (ValueError, RuntimeError) as error:
            return str(error)

    def _run(
        self,
        facts: WindFarmFacts,
        analysis: AnalysisSpec,
        *,
        groups: Sequence[tuple[AnalysisPlan, list[str]]],
        reports: Sequence[str],
        preprocessing: _Preprocessing,
    ) -> dict[str, list[tuple[pd.DataFrame, pd.DataFrame | str]]]:
        """Return, per report, each group's v0 per test-reference results and their combination per turbine.

        v0 compares each group once with its own configuration, on the preprocessed records, and
        gives both uplifts from that comparison when both are reported. A group's combination is the
        reason instead when v0 cannot combine its results.
        """
        configs = [
            self._config(
                facts,
                analysis,
                plan=plan,
                subjects=members,
                use_lt_distribution=AEP in reports,
                report_campaign_uplift=len(reports) > 1,
                groups=len(groups),
            )
            for plan, members in groups
        ]
        modification = facts.measured(analysis)
        index = pd.DatetimeIndex(facts.records.index.unique()).sort_values()
        toggle_dfs = [
            _toggle_frame(
                modification,
                index=index,
                turbines=facts.turbine_names,
                placebo=analysis.placebo_timing,
                borrowed_from=members[0],
            )
            for _, members in groups
        ]
        inputs = preprocessing.inputs(configs[0])
        metadata = preprocessing.metadata
        left_out = _comparison_exclusions(facts, analysis)
        results: dict[str, list[tuple[pd.DataFrame, pd.DataFrame | str]]] = {r: [] for r in reports}
        for cfg, group_toggle_df in zip(configs, toggle_dfs, strict=True):
            cfg = add_smart_lat_long_to_cfg(md=metadata, cfg=cfg)  # noqa: PLW2901
            plot_cfg = self._plot_config(cfg)
            group_inputs = dataclasses.replace(
                inputs,
                wf_df=inputs.wf_df.copy(),
                cfg=cfg,
                plot_cfg=plot_cfg,
                pre_post_splitter=_BoundedSplitter(cfg=cfg, toggle_df=group_toggle_df),
                comparison_exclusions={
                    t.name: left_out[t.name].union(
                        _neither_timestamps(facts, turbines=[t.name, *(r.name for r in cfg.ref_wtgs)], index=index)
                    )
                    for t in cfg.test_wtgs
                },
            )
            pairs = run_wind_up_analysis(group_inputs)
            for report in reports:
                trdf = _report_pairs(pairs, report=report, both=len(reports) > 1)
                try:
                    tdf = combine_results(
                        trdf,
                        auto_choose_refs=self.auto_choose_refs,
                        plot_config=plot_cfg if self.save_plots and report == reports[0] else None,
                    )
                except (ValueError, KeyError) as error:
                    results[report].append((trdf, f"{type(error).__name__}: {error}"))
                    continue
                results[report].append((trdf, tdf))
        return results

    def _plot_config(self, cfg: WindUpConfig) -> PlotConfig:
        """Return v0's plot configuration for a run writing to ``cfg``'s folder."""
        return PlotConfig(
            show_plots=False,
            save_plots=self.save_plots,
            skip_per_turbine_plots=not self.per_turbine_plots,
            plots_dir=cfg.out_dir / "plots",
        )

    def _config(
        self,
        facts: WindFarmFacts,
        analysis: AnalysisSpec,
        *,
        plan: AnalysisPlan,
        subjects: Sequence[str],
        use_lt_distribution: bool,
        report_campaign_uplift: bool = False,
        groups: int = 1,
    ) -> WindUpConfig:
        """Return v0's configuration comparing ``subjects``, which share ``plan``.

        The references are the plan's power references, in the analysis's order where it names them.
        A prepost before period runs from the plan's start to its changeover, and the after period from
        the changeover's end to the plan's end. With the option ``years_offset_for_pre_period`` the
        prepost dates are 0.x's: the after period ends with the analysis's period when it has an end,
        and the before period is the after period that many years earlier; the option ``prepost``
        gives them as they are. See :meth:`_prepost`. A
        toggle's analysis runs from its subjects' first stated record within the plan to the plan's end.
        """
        modification = facts.measured(analysis)
        turbines = _turbines(facts, turbine_type=self.turbine_type)
        by_name = {t.name: t for t in turbines}
        named = facts.turbine_references(analysis) if analysis.references is not None else []
        references = [
            *(r for r in named if r in plan.power_references),
            *(r for r in plan.power_references if r not in named),
        ]
        index = pd.DatetimeIndex(facts.records.index.unique()).sort_values()
        timebase = facts.timebase
        toggle = mode_of(facts, analysis) == TOGGLE
        last = plan.end - timebase
        zero_x_dates = self.options.get("years_offset_for_pre_period") is not None or "prepost" in self.options
        if zero_x_dates and not toggle and analysis.period[1] is not None:
            last = analysis.period[1] - timebase
        if toggle:
            within = index[(index >= plan.start) & (index < plan.end)]
            first = _upgrade_first(modification, subjects=subjects, index=within, start=plan.start)
        else:
            first = plan.changeover[1]
        out_root = Path(self.out_dir) if self.out_dir is not None else Path(tempfile.mkdtemp(prefix="v0_"))
        folder = out_root / analysis.name
        if groups > 1:
            folder = folder / "_".join(subjects)
        cfg: dict[str, Any] = {
            **{k: v for k, v in self.options.items() if k != "toggle"},
            "assessment_name": analysis.name,
            "timebase_s": int(timebase.total_seconds()),
            "out_dir": folder,
            "test_wtgs": [by_name[s] for s in subjects],
            "ref_wtgs": [by_name[r] for r in references],
            "non_wtg_ref_names": facts.measurement_references(analysis),
            "upgrade_first_dt_utc_start": first,
            "analysis_last_dt_utc_start": last,
            "use_lt_distribution": use_lt_distribution,
            "report_campaign_uplift": report_campaign_uplift,
            "asset": Asset(name=self.site_name, wtgs=turbines, masts_and_lidars=_masts_and_lidars(facts)),
            "exclusion_periods_utc": _exclusion_periods(facts),
            "northing_corrections_utc": [
                (t, pd.Timestamp(when), float(offset)) for t, when, offset in facts.north_offsets
            ],
            "optimize_northing_corrections": False,
        }
        if toggle:
            cfg["toggle"] = {
                "name": modification.name,
                **self.options.get("toggle", {}),
                "toggle_file_per_turbine": _per_turbine_toggle(modification, analysis=analysis),
                "placebo_toggle_wtgs": _v0_placebo(modification, analysis=analysis, references=references),
                "toggle_filename": "not_used",
                "toggle_change_settling_filter_seconds": int(modification.settling_time.total_seconds()),
            }
        else:
            cfg["prepost"] = self._prepost(
                plan, first=first, last=last, timebase=timebase, period_start=analysis.period[0]
            )
            cfg.setdefault("years_offset_for_pre_period", 0)
        _derive_dates(cfg, use_lt_distribution=use_lt_distribution)
        cfg["out_dir"].mkdir(parents=True, exist_ok=True)
        return WindUpConfig.model_validate(cfg)

    def _prepost(
        self,
        plan: AnalysisPlan,
        *,
        first: pd.Timestamp,
        last: pd.Timestamp,
        timebase: pd.Timedelta,
        period_start: pd.Timestamp | None,
    ) -> PrePost:
        """Return v0's before and after periods: the plan's, or 0.x's from the options.

        0.x's are the option ``prepost`` as given, or with ``years_offset_for_pre_period`` the after
        period that many years earlier; either must start no earlier than the analysis's period, or
        than the plan when the period is open.
        """
        given = self.options.get("prepost")
        years = self.options.get("years_offset_for_pre_period")
        if given is not None:
            prepost = given if isinstance(given, PrePost) else PrePost.model_validate(given)
            option = "prepost"
        elif years is not None:
            prepost = PrePost(
                pre_first_dt_utc_start=first - pd.DateOffset(years=years),
                pre_last_dt_utc_start=min(last - pd.DateOffset(years=years), first - timebase),
                post_first_dt_utc_start=first,
                post_last_dt_utc_start=last,
            )
            option = "years_offset_for_pre_period"
        else:
            return PrePost(
                pre_first_dt_utc_start=plan.start,
                pre_last_dt_utc_start=plan.changeover[0] - timebase,
                post_first_dt_utc_start=first,
                post_last_dt_utc_start=last,
            )
        bound = plan.start if period_start is None else period_start
        if prepost.pre_first_dt_utc_start < bound:
            msg = (
                f"{self.name}: {option} puts {plan.turbine}'s before period from {prepost.pre_first_dt_utc_start}, "
                f"before {'its plan' if period_start is None else 'the analysis period'} starts at {bound}; widen "
                "the analysis period"
            )
            raise MethodConfigurationError(msg)
        return prepost

    def _records(self, facts: WindFarmFacts) -> pd.DataFrame:
        """Return the facts' records in v0's columns, with ``exclude_row`` flagging what v0 must leave out.

        The analyst's label columns and the site state column are left out: v0 reads them through
        ``exclude_row`` alone.
        """
        exclude = _excluded_records(facts)
        dropped = [label.column for label in facts.labels]
        if facts.operating_states.site_state_column is not None:
            dropped.append(facts.operating_states.site_state_column)
        records = facts.records.drop(columns=list(dict.fromkeys(dropped)))
        converted = (
            self.to_v0_records(records)
            if self.to_v0_records is not None
            else v0_records(records, columns=facts.columns, timebase=facts.timebase)
        )
        converted = self._with_turbine_signal_defaults(converted, facts)
        if exclude.any():
            converted = converted.assign(**{EXCLUDE_ROW_COL: exclude.astype(int)})
        return converted.rename_axis(index=TIMESTAMP_COL)

    def _with_turbine_signal_defaults(self, records: pd.DataFrame, facts: WindFarmFacts) -> pd.DataFrame:
        """Fill missing columns with the requested proxy wind signals and operating defaults."""
        defaults = {
            DataColumns.pitch_angle_mean: self.default_pitch_deg,
            DataColumns.gen_rpm_mean: self.default_gen_rpm,
        }
        additions: dict[str, Any] = {
            column: default for column, default in defaults.items() if default is not None and column not in records
        }
        if self.turbine_wind_measurement is not None:
            measurement = next(
                (m for m in facts.non_turbine_measurements if m.name == self.turbine_wind_measurement), None
            )
            if measurement is None:
                msg = f"{self.name}: unknown turbine wind measurement {self.turbine_wind_measurement!r}"
                raise MethodConfigurationError(msg)
            wind = measurement.records.reindex(records.index)
            for role, column in (
                (WIND_SPEED_ROLE, DataColumns.wind_speed_mean),
                (WIND_DIRECTION_ROLE, DataColumns.yaw_angle_mean),
            ):
                if column not in records:
                    additions[column] = wind[measurement.columns[role]].to_numpy()
        return records.assign(**additions) if additions else records


def _report_pairs(pairs: pd.DataFrame, *, report: str, both: bool) -> pd.DataFrame:
    """Return v0's test-reference results for one report, from a comparison that may hold both.

    A comparison holding both has the campaign results in columns ending :data:`CAMPAIGN_SUFFIX`; the
    campaign report takes them in place of the long-term ones, without a pair whose campaign uplift or
    uncertainty is not valid.
    """
    if not both:
        return pairs
    suffixed = [c for c in pairs.columns if c.endswith(CAMPAIGN_SUFFIX)]
    if report == AEP:
        return pairs.drop(columns=suffixed)
    renamed = {c: c.removesuffix(CAMPAIGN_SUFFIX) for c in suffixed}
    campaign = pairs.drop(columns=list(renamed.values()), errors="ignore").rename(columns=renamed)
    if not suffixed:
        return campaign
    uplift, sigma = campaign["uplift_frc"], campaign["unc_one_sigma_frc"]
    valid = np.isfinite(uplift.astype(float)) & np.isfinite(sigma.astype(float)) & (sigma.astype(float) > 0)
    return campaign[valid].reset_index(drop=True)


def _group_total(measured: pd.DataFrame) -> tuple[float, float]:
    """Return v0's uplift and sigma of the measured subjects: one subject's own, or v0's total uplift of the group."""
    if measured.empty:
        return float("nan"), float("nan")
    if len(measured) == 1:
        return float(measured["p50_uplift"].iloc[0]), float(measured["sigma"].iloc[0])
    total = _calculate_total_uplift_of_turbine_group(measured.reset_index())
    return float(total["p50_uplift"]), float(total["sigma"])


def _actual_energy(pairs: pd.DataFrame) -> float:
    """Return a subject's energy with the modification on, in kWh: its pairs' mean power times valid hours, averaged."""
    if "mean_power_post" not in pairs.columns:
        return float("nan")
    return float((pairs["mean_power_post"] * pairs["pp_valid_hours_post"]).mean())


def _turbines(facts: WindFarmFacts, *, turbine_type: Mapping[str, Any]) -> list[Turbine]:
    """Return v0's turbines from the turbine table, in its order."""
    table = facts.turbines
    type_fields = {"turbine_type": "turbine", **turbine_type}
    absent = sorted(
        name
        for name, info in TurbineType.model_fields.items()
        if info.is_required() and name not in type_fields and name not in TURBINE_TYPE_FACTS
    )
    if absent:
        msg = f"v0 needs the turbine_type field(s) {absent}"
        raise MethodConfigurationError(msg)
    return [
        Turbine(
            name=str(row[NAME_COL]),
            turbine_type=TurbineType(
                rotor_diameter_m=float(row[ROTOR_DIAMETER_COL]),
                rated_power_kw=float(row["rated_power_kw"]),
                **type_fields,
            ),
            latitude=float(row[LATITUDE_COL]),
            longitude=float(row[LONGITUDE_COL]),
        )
        for _, row in table.iterrows()
    ]


def _masts_and_lidars(facts: WindFarmFacts) -> list[MastOrLidar]:
    """Return v0's masts and LiDARs from the non-turbine measurements. Raises when one lacks a role v0 reads."""
    out = []
    for m in facts.non_turbine_measurements:
        absent = [role for role in (WIND_SPEED_ROLE, WIND_DIRECTION_ROLE) if role not in m.columns]
        if absent:
            msg = f"v0 reads the {absent} column role(s) of measurement {m.name!r}, which it does not declare"
            raise MethodConfigurationError(msg)
        out.append(
            MastOrLidar(
                name=m.name,
                latitude=m.latitude,
                longitude=m.longitude,
                wind_speed_column=m.columns[WIND_SPEED_ROLE],
                wind_direction_column=m.columns[WIND_DIRECTION_ROLE],
            )
        )
    return out


def _metadata(facts: WindFarmFacts) -> pd.DataFrame:
    """Return v0's metadata: each turbine's position, timestamps in UTC at the start of each period."""
    table = facts.turbines
    return pd.DataFrame(
        {
            "Name": table[NAME_COL].astype(str).to_numpy(),
            "Latitude": table[LATITUDE_COL].to_numpy(dtype=float),
            "Longitude": table[LONGITUDE_COL].to_numpy(dtype=float),
            "TimeZone": "UTC",
            "TimeSpanMinutes": facts.timebase.total_seconds() / 60,
            "TimeFormat": "Start",
        }
    )


def _exclusion_periods(facts: WindFarmFacts) -> list[tuple[str, pd.Timestamp, pd.Timestamp]]:
    """Return v0's exclusion periods: the data issues whose records read as missing, then every installation window."""
    periods = [
        ("ALL" if who is None else who, pd.Timestamp(a), pd.Timestamp(b))
        for change in facts.changes
        if change.kind == DATA_ISSUE and change.missing
        for who, a, b in change.declared_windows()
    ]
    for modification in facts.modifications:
        for turbine, windows in modification.installation_windows.items():
            periods.extend((turbine, a, b) for a, b in windows if b > a)
    return periods


def _upgrade_first(
    modification: Change, *, subjects: Sequence[str], index: pd.DatetimeIndex, start: pd.Timestamp | None
) -> pd.Timestamp:
    """Return v0's first upgraded timestamp: the end of a permanent changeover, or a toggle's first stated record.

    A toggle's first record in the on or off state within the period and each subject's own
    signal span, over the subjects. Raises when the subjects of a permanent modification change over at different times.
    """
    if modification.mode != "toggle":
        try:
            ends = {modification.changeover(s)[1] for s in subjects}
        except ValueError as error:
            msg = f"v0 runs one changeover from off to on: {error}"
            raise MethodConfigurationError(msg) from error
        if len(ends) > 1:
            msg = f"v0 runs one changeover; subjects {list(subjects)} change over at {sorted(ends)}"
            raise MethodConfigurationError(msg)
        return next(iter(ends))
    firsts = []
    for subject in subjects:
        signal_start = modification.signal_span(turbine=subject)[0]
        earliest = max(t for t in (start, signal_start, index.min()) if t is not None)
        within = index[index >= earliest]
        stated = within[np.isin(modification.states(within, turbine=subject), [ON, OFF])]
        if len(stated):
            firsts.append(stated.min())
    if not firsts:
        msg = f"modification {modification.name!r} states no on or off record for {list(subjects)} within the period"
        raise ValueError(msg)
    return min(firsts)


def _per_turbine_toggle(modification: Change, *, analysis: AnalysisSpec) -> bool:
    """Return whether v0 reads a toggle frame per turbine: for frames per turbine or a placebo."""
    return modification.mode == "toggle" and (modification.per_turbine or bool(analysis.placebo_timing))


def _v0_placebo(modification: Change, *, analysis: AnalysisSpec, references: Sequence[str]) -> list[str]:
    """Return v0's placebo turbines: with a toggle frame per turbine, every reference the modification does not toggle.

    v0 keeps all of a placebo turbine's records as a reference, as it does every reference's with
    one shared toggle frame. A reference the modification states as off, with no toggle phase, is
    not toggled: it borrows a subject's frame, and v0 would otherwise drop its records at the
    subject's on times.
    """
    if not _per_turbine_toggle(modification, analysis=analysis):
        return []
    return [r for r in references if _toggle_of(modification, r) is None]


def _toggle_frame(
    modification: Change,
    *,
    index: pd.DatetimeIndex,
    turbines: Sequence[str],
    placebo: Mapping[str, ToggleSchedule | pd.DataFrame] | None = None,
    borrowed_from: str | None = None,
) -> pd.DataFrame | None:
    """Return the toggle frame v0 reads: the modification's own frame, or one built from its schedule.

    With a frame per turbine or a placebo, v0's frame is indexed by turbine and timestamp over
    ``turbines``: a turbine the modification toggles has its own timing, a placebo turbine its placebo
    timing, and every other turbine the timing of ``borrowed_from``, a turbine the modification toggles,
    as v0 tests a reference against a shared toggle. A turbine without one toggle phase borrows too.
    """
    if modification.mode != "toggle":
        return None
    toggled = {t: timing for t in modification.turbines or () if (timing := _toggle_of(modification, t)) is not None}
    borrowed = toggled.get(borrowed_from) if borrowed_from is not None else None
    if borrowed is None:
        borrowed = next(iter(toggled.values()))
    if not modification.per_turbine and not placebo:
        return _as_frame(borrowed, index=index)
    own = toggled | dict(placebo or {})
    frames = {t: _as_frame(own.get(t, borrowed), index=index) for t in turbines}
    return pd.concat(frames, names=[DataColumns.turbine_name, TIMESTAMP_COL])


def _toggle_of(modification: Change, turbine: str) -> ToggleSchedule | pd.DataFrame | None:
    """Return the toggle ``turbine`` runs under ``modification``, None when it has not one toggle phase."""
    try:
        return modification.toggle_timing(turbine)
    except ValueError:
        return None


def _as_frame(timing: ToggleSchedule | pd.DataFrame, *, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Return a toggle frame, or the frame a schedule gives over ``index``."""
    return build_toggle_df(index, timing) if isinstance(timing, ToggleSchedule) else timing


def _left_out_by_analysis(facts: WindFarmFacts, analysis: AnalysisSpec) -> np.ndarray:
    """Return a mask over the facts' records of the subjects' records the analysis's labels leave out."""
    records = facts.records
    turbines = records[facts.columns.turbine].astype(str).to_numpy()
    labels = {label.name: label.column for label in facts.labels}
    kept = np.ones(len(records), dtype=bool)
    for name in analysis.include_labels:
        kept &= records[labels[name]].to_numpy(dtype=bool)
    for name in analysis.exclude_labels:
        kept &= ~records[labels[name]].to_numpy(dtype=bool)
    return np.isin(turbines, facts.subjects_of(analysis)) & ~kept


def _comparison_exclusions(facts: WindFarmFacts, analysis: AnalysisSpec) -> dict[str, pd.DatetimeIndex]:
    """Return, per subject, the timestamps of its records the analysis's labels leave out."""
    records = facts.records
    left_out = _left_out_by_analysis(facts, analysis)
    turbines = records[facts.columns.turbine].astype(str).to_numpy()
    index = pd.DatetimeIndex(records.index)
    return {s: index[left_out & (turbines == s)] for s in facts.subjects_of(analysis)}


def _excluded_records(facts: WindFarmFacts) -> np.ndarray:
    """Return a mask over the facts' records of those v0 must leave out.

    A record a label or a data issue withholds from the uplift, and one whose site state, or the
    state an operating condition gives it in its place, is not valid for uplift.
    """
    records = facts.records
    index = pd.DatetimeIndex(records.index)
    turbines = records[facts.columns.turbine].astype(str).to_numpy()
    exclude = np.zeros(len(records), dtype=bool)
    for label in facts.labels:
        if UPLIFT in label.withholds:
            exclude |= records[label.column].to_numpy(dtype=bool)
    return exclude | _state_or_data_issue_excluded(facts, index=index, turbines=turbines)


def _neither_timestamps(facts: WindFarmFacts, *, turbines: Sequence[str], index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Return the timestamps of ``index`` at which one of ``turbines`` is in neither state of a modification."""
    inside = np.zeros(len(index), dtype=bool)
    for modification in facts.modifications:
        for turbine in turbines:
            for a, b in modification.neither_windows(turbine):
                inside |= _in_window(index, a, b)
    return index[inside]


def _state_or_data_issue_excluded(facts: WindFarmFacts, *, index: pd.DatetimeIndex, turbines: np.ndarray) -> np.ndarray:
    """Return a mask of the records in a site or operating-condition state not valid for uplift, or a data issue."""
    config = facts.operating_states
    not_uplift = [name for name, validity in config.validity().items() if not validity.uplift]
    state = np.full(len(turbines), None, dtype=object)
    if config.site_state_column is not None:
        state = facts.records[config.site_state_column].to_numpy(dtype=object).copy()
    exclude = np.zeros(len(turbines), dtype=bool)
    for change in facts.changes:
        if change.kind not in (OPERATING_CONDITION, DATA_ISSUE):
            continue
        for who, a, b in change.declared_windows():
            inside = _in_window(index, a, b) & ((turbines == who) if who is not None else True)
            if change.kind == OPERATING_CONDITION:
                state[inside] = change.operating_state
            elif UPLIFT in change.withholds:
                exclude |= inside
    return exclude | np.isin(state, not_uplift)


def _in_window(index: pd.DatetimeIndex, start: pd.Timestamp, end: pd.Timestamp) -> np.ndarray:
    """Return a mask over ``index`` of ``[start, end)``."""
    return np.asarray((index >= start) & (index < end))


def _derive_dates(cfg: dict[str, Any], *, use_lt_distribution: bool) -> None:
    """Fill v0's dates not given, as v0's YAML loader works them out from its ``years_*`` fields.

    A toggle's analysis starts at its first upgraded timestamp; a prepost analysis at its before
    period's start. The long-term period ends a week before a toggle starts, or with the before
    period, and lasts ``years_for_lt_distribution`` years; the detrend period ends with it, or with
    the analysis for a toggle detrended on its off records, and lasts ``years_for_detrend`` years.

    A toggle without ``years_for_lt_distribution`` that gives no AEP uplift takes the analysis period as
    its long-term period, and one detrended on its off records without ``years_for_detrend`` takes it as
    its detrend period.
    """
    toggle = cfg.get("toggle")
    lt_is_analysis = toggle is not None and not use_lt_distribution and "years_for_lt_distribution" not in cfg
    detrend_is_analysis = (
        toggle is not None
        and toggle.get("detrend_data_selection") == "use_toggle_off_data"
        and "years_for_detrend" not in cfg
    )
    if lt_is_analysis:
        cfg["years_for_lt_distribution"] = 0
    if detrend_is_analysis:
        cfg["years_for_detrend"] = 0
    absent = [k for k in REQUIRED_OPTIONS if k not in cfg]
    if absent:
        msg = f"v0 needs the option(s) {absent}"
        raise MethodConfigurationError(msg)
    analysis_last = cfg["analysis_last_dt_utc_start"]
    if toggle is not None:
        cfg.setdefault("analysis_first_dt_utc_start", cfg["upgrade_first_dt_utc_start"])
        lt_last = cfg["upgrade_first_dt_utc_start"] - LT_WEEK_BEFORE_TOGGLE
    else:
        prepost: PrePost = cfg["prepost"]
        cfg.setdefault("analysis_first_dt_utc_start", prepost.pre_first_dt_utc_start)
        lt_last = prepost.pre_last_dt_utc_start
    analysis_span = {"first_dt_utc_start": cfg["analysis_first_dt_utc_start"], "last_dt_utc_start": analysis_last}
    for period, is_analysis in (("lt", lt_is_analysis), ("detrend", detrend_is_analysis)):
        if is_analysis:
            for end, when in analysis_span.items():
                cfg.setdefault(f"{period}_{end}", when)
    cfg.setdefault("lt_last_dt_utc_start", lt_last)
    cfg.setdefault(
        "lt_first_dt_utc_start", cfg["lt_last_dt_utc_start"] - pd.DateOffset(years=cfg["years_for_lt_distribution"])
    )
    detrend_last = cfg["lt_last_dt_utc_start"]
    if toggle is not None and toggle.get("detrend_data_selection") == "use_toggle_off_data":
        detrend_last = analysis_last
    cfg.setdefault("detrend_last_dt_utc_start", detrend_last)
    cfg.setdefault(
        "detrend_first_dt_utc_start", cfg["detrend_last_dt_utc_start"] - pd.DateOffset(years=cfg["years_for_detrend"])
    )


class _BoundedSplitter(PrePostSplitter):
    """v0's splitter, with the before and after records also cut at the end of the analysis."""

    def split(self, df: pd.DataFrame, test_wtg_name: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Split as v0 does, keeping no before or after record later than ``analysis_last_dt_utc_start``."""
        test_df, pre_df, post_df = super().split(df, test_wtg_name)
        last = self.cfg.analysis_last_dt_utc_start
        return test_df, pre_df[pre_df.index <= last], post_df[post_df.index <= last]


def _groups(plans: Mapping[str, AnalysisPlan], *, subjects: Sequence[str]) -> list[tuple[AnalysisPlan, list[str]]]:
    """Return the planned subjects grouped by span, changeover and power references, in the order of ``subjects``."""
    groups: dict[tuple, tuple[AnalysisPlan, list[str]]] = {}
    for subject in subjects:
        plan = plans.get(subject)
        if plan is None:
            continue
        key = (plan.start, plan.end, plan.changeover, frozenset(plan.power_references) - set(subjects))
        groups.setdefault(key, (plan, []))[1].append(subject)
    return list(groups.values())


def _plan_label(plan: AnalysisPlan) -> str:
    """Return a plan's span and changeover as text, for the per-reference table."""
    return f"{plan.start}..{plan.changeover[0]}..{plan.changeover[1]}..{plan.end}"


def _fill_placebos(
    rows: dict[tuple[str, str], dict[str, Any]],
    *,
    tested: pd.DataFrame,
    pairs: pd.DataFrame,
    report: str,
    declared: Sequence[str] | None,
    placebo_for: str,
    warnings: list[AnalysisWarning],
) -> None:
    """Write one group's placebo results for ``report`` into ``rows``, keyed by turbine and ``placebo_for``.

    The placebos are the ``declared`` turbines, each kept from the first group that tested it, with a
    medium warning for one a group did not test; or, when None, every turbine the group tested as a
    reference.
    """
    for turbine in tested.index if declared is None else declared:
        if turbine not in tested.index:
            message = f"{PLACEBO_NOT_MEASURED}v0 tested no placebo for the {report} uplift"
            warnings.append(AnalysisWarning(severity="medium", step=MEASURE_STEP, turbine=turbine, message=message))
            continue
        empty = {c: np.nan for c in _COLUMNS if c not in ("turbine", "placebo", "placebo_for")}
        row = rows.setdefault(
            (turbine, placebo_for), {"turbine": turbine, **empty, "placebo": True, "placebo_for": placebo_for}
        )
        if declared is not None and np.isfinite(row[f"{report}_uplift"]):
            continue
        _fill(row, report=report, result=tested.loc[turbine], pairs=pairs, turbine=turbine)


def _fill(row: dict[str, Any], *, report: str, result: pd.Series, pairs: pd.DataFrame, turbine: str) -> None:
    """Write one turbine's v0 result for ``report`` into its per-turbine row, with its own sigma and what made it."""
    row[f"{report}_uplift"] = float(result["p50_uplift"])
    row[f"{report}_sigma"] = float(result["sigma"])
    row[f"{report}_sigma_test"] = float(result["sigma_test"])
    row[f"{report}_sigma_ref"] = float(result.get("sigma_ref", np.nan))
    own = pairs[pairs["test_wtg"] == turbine]
    row["hours_on"] = float(own["pp_valid_hours_post"].min())
    row["hours_off"] = float(own["pp_valid_hours_pre"].min())
    row["actual_energy"] = _actual_energy(own)


class _Preprocessing:
    """v0's preprocessing of the facts' whole record, run once on first use and shared by every comparison."""

    def __init__(self, method: BinnedPowerCurveMethod, facts: WindFarmFacts) -> None:
        self.method = method
        self.facts = facts
        self.metadata = _metadata(facts)
        self._inputs: AssessmentInputs | None = None
        self._error: Exception | None = None

    def inputs(self, cfg: WindUpConfig) -> AssessmentInputs:
        """Return v0's preprocessed inputs; ``cfg`` supplies the settings no analysis decides.

        A failure is kept and raised again on each call.
        """
        if self._error is not None:
            raise self._error
        if self._inputs is None:
            try:
                self._inputs = self._preprocess(cfg)
            except (ValueError, RuntimeError) as error:
                self._error = error
                raise
        return self._inputs

    def _preprocess(self, cfg: WindUpConfig) -> AssessmentInputs:
        method, facts = self.method, self.facts
        everyone = _preprocessing_config(cfg, facts=facts, out_dir=method.out_dir)
        return AssessmentInputs.from_cfg(
            cfg=everyone,
            plot_cfg=method._plot_config(everyone),  # noqa: SLF001
            scada_df=method._records(facts),  # noqa: SLF001
            metadata_df=self.metadata,
            reanalysis_datasets=[ReanalysisDataset(id=r.name, data=r.records) for r in facts.reanalysis],
            cache_dir=method.cache_dir,
            mast_or_lidar_datasets=[
                MastOrLiDARDataset(id=m.name, data=m.records) for m in facts.non_turbine_measurements
            ],
        )


def _preprocessing_config(cfg: WindUpConfig, *, facts: WindFarmFacts, out_dir: Path | None) -> WindUpConfig:
    """Return the configuration v0 preprocesses with: ``cfg``'s settings over the whole record, with no analysis.

    Every date is the records' first or last timestamp and no turbine is a test or a reference.
    """
    index = pd.DatetimeIndex(facts.records.index)
    first, last = index.min(), index.max()
    folder = (cfg.out_dir if out_dir is None else Path(out_dir)) / PREPROCESSING_DIR
    folder.mkdir(parents=True, exist_ok=True)
    return cfg.model_copy(
        update={
            "assessment_name": PREPROCESSING_DIR,
            "out_dir": folder,
            "test_wtgs": [],
            "ref_wtgs": [],
            "non_wtg_ref_names": [],
            "toggle": None,
            "prepost": None,
            "use_lt_distribution": False,
            "upgrade_first_dt_utc_start": last,
            "lt_first_dt_utc_start": first,
            "lt_last_dt_utc_start": last,
            "detrend_first_dt_utc_start": first,
            "detrend_last_dt_utc_start": last,
            "analysis_first_dt_utc_start": first,
            "analysis_last_dt_utc_start": last,
        }
    )
