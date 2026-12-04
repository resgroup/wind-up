"""What is asked of the facts, and what a method answers.

An :class:`AnalysisSpec` names a modification, the turbines to measure it on and the records to use.
A method returns one :class:`AnalysisOutput` per analysis. :func:`combine` gives the combined
uplift of several outputs, :func:`combine_subjects` that of one output's subjects, either by energy
or by inverse variance.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from wind_up.analysis_period import DEFAULT_PLAN_SETTINGS, AnalysisPlan, PlanSettings
from wind_up.analysis_warnings import AnalysisWarning
from wind_up.toggle import ToggleSchedule, validate_toggle_df

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

AEP = "aep"
CAMPAIGN = "campaign"
REPORTS = (AEP, CAMPAIGN)
INVERSE_VARIANCE = "inverse_variance"
NET = "net"
COMBINATIONS = (INVERSE_VARIANCE, NET)
PREPOST = "prepost"
TOGGLE = "toggle"
MODES = (PREPOST, TOGGLE)

# The step of the method that combines measurements, for the warnings register.
COMBINE_STEP = 16

PER_TURBINE_COLUMNS = (
    "turbine",
    "aep_uplift",
    "aep_sigma",
    "campaign_uplift",
    "campaign_sigma",
    "actual_energy",
    "hours_on",
    "hours_off",
    "placebo",
    "placebo_for",
)


@dataclass(frozen=True)
class AnalysisSpec:
    """One question asked of the facts: the uplift of a modification on a group of turbines.

    :param name: the analysis's name, for output folders and the warnings register
    :param changes: the name of the modification measured, or several names; stored as a tuple
    :param subjects: the turbines measured, together; every turbine the modification affects when None
    :param references: the candidate references; every turbine unchanged over the period when None
    :param period: ``(start, end)``, either side None for open: the outer bound of every subject's
        span. Left open, a method uses every record it can. Given, no record outside ``[start, end)``
        is compared; earlier records stay available as history.
    :param mode: ``"prepost"`` or ``"toggle"``; None infers toggle when a measured modification has a
        toggle phase within the period on a subject, prepost otherwise
    :param plan_settings: how each subject's span and power references are chosen
    :param include_labels: only a subject's records holding all of these labels are compared
    :param exclude_labels: no subject's record holding any of these labels is compared; references
        keep theirs. A label's ``withholds`` leaves its records out of every turbine's use instead.
    :param report: the uplifts wanted, from :data:`REPORTS`
    :param combination: how a group of subjects' uplifts combine into the analysis's, from
        :data:`COMBINATIONS`: ``inverse_variance`` weights each subject's uplift by the inverse of its
        variance, for one modification on turbines that do not interact; ``net`` is the uplift of the
        subjects' energy together, for turbines that interact, such as a wake-steering pair
    :param placebo_timing: toggles only: per turbine the modification leaves alone, a
        toggle schedule or frame it never applied. Each is measured as a subject against that
        timing, the analysis's other references as its references, and stays a reference of the
        subjects; its row is marked ``placebo`` and left out of the analysis's uplift.
    """

    name: str
    changes: str | Sequence[str]
    subjects: Sequence[str] | None = None
    references: Sequence[str] | None = None
    period: tuple[pd.Timestamp | None, pd.Timestamp | None] = (None, None)
    include_labels: Sequence[str] = ()
    exclude_labels: Sequence[str] = ()
    report: Sequence[str] = REPORTS
    combination: str = INVERSE_VARIANCE
    placebo_timing: Mapping[str, ToggleSchedule | pd.DataFrame] = field(default_factory=dict)
    mode: str | None = None
    plan_settings: PlanSettings = DEFAULT_PLAN_SETTINGS

    def __post_init__(self) -> None:
        """Freeze the collections and reject an analysis that contradicts itself."""
        for name in ("subjects", "references"):
            value = getattr(self, name)
            object.__setattr__(self, name, None if value is None else tuple(str(t) for t in value))
        for name in ("include_labels", "exclude_labels"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        object.__setattr__(self, "report", (self.report,) if isinstance(self.report, str) else tuple(self.report))
        changes = (self.changes,) if isinstance(self.changes, str) else tuple(str(c) for c in self.changes)
        object.__setattr__(self, "changes", changes)
        if (
            not self.name.strip()
            or not changes
            or not all(c.strip() for c in changes)
            or len(set(changes)) != len(changes)
        ):
            msg = (
                f"an analysis needs a name and the changes it measures, each named once; got name {self.name!r} and "
                f"changes {list(changes)}"
            )
            raise ValueError(msg)
        if self.subjects is not None and (not self.subjects or len(set(self.subjects)) != len(self.subjects)):
            msg = f"analysis {self.name!r} needs at least one subject, each named once; got {list(self.subjects)}"
            raise ValueError(msg)
        if not self.report or set(self.report) - set(REPORTS) or len(set(self.report)) != len(self.report):
            msg = f"analysis {self.name!r} reports {list(self.report)}; report is one or both of {list(REPORTS)}"
            raise ValueError(msg)
        if self.mode is not None and self.mode not in MODES:
            msg = f"analysis {self.name!r} has mode {self.mode!r}; mode is one of {list(MODES)} or None"
            raise ValueError(msg)
        if self.combination not in COMBINATIONS:
            msg = f"analysis {self.name!r} combines by {self.combination!r}; combination is one of {list(COMBINATIONS)}"
            raise ValueError(msg)
        start, end = self.period
        if start is not None and end is not None and end <= start:
            msg = f"analysis {self.name!r} has a period that ends at or before its start: {self.period}"
            raise ValueError(msg)
        both = sorted(set(self.include_labels) & set(self.exclude_labels))
        if both:
            msg = f"analysis {self.name!r} both includes and excludes the labels {both}"
            raise ValueError(msg)
        self._check_placebo()

    def _check_placebo(self) -> None:
        """Freeze the placebo timing and reject one that is not a toggle or names a subject."""
        placebo = {str(t): timing for t, timing in self.placebo_timing.items()}
        object.__setattr__(self, "placebo_timing", MappingProxyType(placebo))
        for turbine, timing in placebo.items():
            if isinstance(timing, pd.DataFrame):
                validate_toggle_df(timing)
            elif not isinstance(timing, ToggleSchedule):
                msg = f"analysis {self.name!r}: the placebo timing of {turbine!r} is not a toggle schedule or frame"
                raise TypeError(msg)
        subjects = sorted(set(placebo) & set(self.subjects or ()))
        if subjects:
            msg = f"analysis {self.name!r} gives placebo timing to its subjects {subjects}"
            raise ValueError(msg)

    def __hash__(self) -> int:
        """Return a hash of the analysis's name and changes."""
        return hash((self.name, self.changes))


@dataclass
class AnalysisOutput:
    """A method's answer to one analysis.

    A figure is NaN when it was not asked for or the method cannot give it; ``warnings`` says which.

    :param analysis: the analysis answered
    :param aep_uplift: the subjects' uplift in annual energy, together, as a fraction
    :param aep_sigma: its 1-sigma
    :param campaign_uplift: the subjects' uplift over the records compared, as a fraction
    :param campaign_sigma: its 1-sigma
    :param per_turbine: one row per subject, then per placebo turbine, with :data:`PER_TURBINE_COLUMNS`;
        ``placebo_for`` names the subjects whose plan a placebo row used. A turbine that could not be
        measured is a row of NaN beside its ``placebo`` flag
    :param per_reference: one row per subject and reference, from a method that works pairwise
    :param by_condition: per-condition estimates: ``condition``, ``condition_bin``, ``p50_uplift``
        and optionally ``sigma_uplift``
    :param labeled_rows: every subject's records with the method's selection: ``used``, ``segment``
        and a bin column per condition, beside the records' own columns
    :param reference_uplifts: what the analysis says each candidate reference did: ``turbine``,
        ``uplift``, ``actual_energy``, ``n_records``, ``screened``
    :param screen_passes: one row per pass of a method's reference screen
    :param selection_accounting: records kept after each of a method's selection stages
    :param uncertainty_diagnostics: how the uncertainty was reached, keyed by ``condition`` and
        ``condition_bin``
    :param warnings: the analysis warnings the estimate raised
    :param plans: each subject's plan, from a method that plans
    """

    analysis: AnalysisSpec
    aep_uplift: float = float("nan")
    aep_sigma: float = float("nan")
    campaign_uplift: float = float("nan")
    campaign_sigma: float = float("nan")
    per_turbine: pd.DataFrame | None = None
    per_reference: pd.DataFrame | None = None
    by_condition: pd.DataFrame | None = None
    labeled_rows: pd.DataFrame | None = None
    reference_uplifts: pd.DataFrame | None = None
    screen_passes: pd.DataFrame | None = None
    selection_accounting: pd.DataFrame | None = None
    uncertainty_diagnostics: pd.DataFrame | None = None
    warnings: tuple[AnalysisWarning, ...] = ()
    plans: Mapping[str, AnalysisPlan] | None = None

    @property
    def actual_energy(self) -> float:
        """Return the energy the subjects produced with the modification on; NaN without a per-turbine table."""
        if self.per_turbine is None or "actual_energy" not in self.per_turbine.columns:
            return float("nan")
        return float(subjects_only(self.per_turbine)["actual_energy"].sum(min_count=1))


@dataclass(frozen=True)
class CombinedUplift:
    """The combined uplift of several outputs, or of one output's subjects.

    Each sigma is given twice: with the errors independent, and with them fully correlated. An
    ``inverse_variance`` combination also gives one sigma, the mean of the two.

    :param combination: how the uplifts were combined, from :data:`COMBINATIONS`
    :param aep_uplift: the combined AEP uplift; NaN unless every output has one
    :param aep_sigma_independent: its 1-sigma with independent errors
    :param aep_sigma_correlated: its 1-sigma with fully correlated errors
    :param campaign_uplift: the combined campaign uplift; NaN unless every output has one
    :param campaign_sigma_independent: its 1-sigma with independent errors
    :param campaign_sigma_correlated: its 1-sigma with fully correlated errors
    :param outputs: one row per output combined, ``analysis``, or per subject, ``turbine``; then
        ``actual_energy`` and its four figures
    :param warnings: the outputs' own warnings, then those of the combination
    """

    combination: str
    aep_uplift: float
    aep_sigma_independent: float
    aep_sigma_correlated: float
    campaign_uplift: float
    campaign_sigma_independent: float
    campaign_sigma_correlated: float
    outputs: pd.DataFrame
    warnings: tuple[AnalysisWarning, ...]

    @property
    def aep_sigma(self) -> float:
        """Return the AEP uplift's 1-sigma of an ``inverse_variance`` combination; NaN for ``net``."""
        return self._sigma(self.aep_sigma_independent, self.aep_sigma_correlated)

    @property
    def campaign_sigma(self) -> float:
        """Return the campaign uplift's 1-sigma of an ``inverse_variance`` combination; NaN for ``net``."""
        return self._sigma(self.campaign_sigma_independent, self.campaign_sigma_correlated)

    def _sigma(self, independent: float, correlated: float) -> float:
        """Return the mean of the two sigmas for an ``inverse_variance`` combination, else NaN."""
        return (independent + correlated) / 2 if self.combination == INVERSE_VARIANCE else float("nan")


def combine(outputs: Sequence[AnalysisOutput], *, combination: str = NET) -> CombinedUplift:
    """Return the combined uplift of ``outputs`` on each basis they all report.

    ``net`` weights by energy: each output's energy without the modification is its actual energy over
    one plus its uplift, and the combined uplift is the total actual energy over the total without
    the modification, less one; an output then needs a per-turbine table with ``actual_energy``.
    ``inverse_variance`` weights each uplift by the inverse of its variance; every output then
    needs a positive sigma.

    :param combination: from :data:`COMBINATIONS`
    """
    if not outputs:
        msg = "combine needs at least one output"
        raise ValueError(msg)
    table = pd.DataFrame(
        {
            "analysis": [o.analysis.name for o in outputs],
            "actual_energy": [o.actual_energy for o in outputs],
            "aep_uplift": [o.aep_uplift for o in outputs],
            "aep_sigma": [o.aep_sigma for o in outputs],
            "campaign_uplift": [o.campaign_uplift for o in outputs],
            "campaign_sigma": [o.campaign_sigma for o in outputs],
        }
    )
    return _combined(table, warnings=[w for o in outputs for w in o.warnings], what="outputs", combination=combination)


def combine_subjects(output: AnalysisOutput, *, combination: str = NET) -> CombinedUplift:
    """Return the combined uplift of ``output``'s subjects on each basis they all report.

    As :func:`combine`, over the subjects' rows of the output's per-turbine table, placebo rows left
    out. ``net`` gives the net uplift of a group measured together.

    :param combination: from :data:`COMBINATIONS`
    """
    rows = None if output.per_turbine is None else subjects_only(output.per_turbine)
    if rows is None or rows.empty:
        msg = f"analysis {output.analysis.name!r} has no per-turbine table to combine"
        raise ValueError(msg)
    return _combined_rows(rows, warnings=list(output.warnings), what="subjects", combination=combination)


def combine_placebos(output: AnalysisOutput, *, combination: str = NET) -> CombinedUplift:
    """Return the combined uplift of ``output``'s placebo turbines on each basis they all report.

    As :func:`combine_subjects`, over the placebo rows of the output's per-turbine table. A
    combined placebo uplift far from zero, against its sigma, questions the analysis.

    :param combination: from :data:`COMBINATIONS`
    """
    rows = None if output.per_turbine is None else placebos_only(output.per_turbine)
    if rows is None or rows.empty:
        msg = f"analysis {output.analysis.name!r} has no placebo turbines to combine"
        raise ValueError(msg)
    return _combined_rows(rows, warnings=list(output.warnings), what="placebo turbines", combination=combination)


def _combined_rows(
    rows: pd.DataFrame, *, warnings: list[AnalysisWarning], what: str, combination: str
) -> CombinedUplift:
    """Return the combined uplift of the rows of a per-turbine table."""
    columns = ["turbine", "actual_energy", "aep_uplift", "aep_sigma", "campaign_uplift", "campaign_sigma"]
    table = rows[columns].reset_index(drop=True)
    return _combined(table, warnings=warnings, what=what, combination=combination)


def subjects_only(per_turbine: pd.DataFrame) -> pd.DataFrame:
    """Return the rows of a per-turbine table that are not placebo rows; every row without a ``placebo`` column."""
    if "placebo" not in per_turbine.columns:
        return per_turbine
    return per_turbine[~_is_placebo(per_turbine)]


def placebos_only(per_turbine: pd.DataFrame) -> pd.DataFrame:
    """Return the placebo rows of a per-turbine table; none without a ``placebo`` column."""
    if "placebo" not in per_turbine.columns:
        return per_turbine.iloc[:0]
    return per_turbine[_is_placebo(per_turbine)]


def _is_placebo(per_turbine: pd.DataFrame) -> pd.Series:
    return per_turbine["placebo"].astype("boolean").fillna(value=False).astype(bool)


def _combined(table: pd.DataFrame, *, warnings: list[AnalysisWarning], what: str, combination: str) -> CombinedUplift:
    """Return the combined uplift of ``table``'s rows, adding the combination's warnings."""
    if combination not in COMBINATIONS:
        msg = f"combination is one of {list(COMBINATIONS)}, got {combination!r}"
        raise ValueError(msg)
    energy = table["actual_energy"].to_numpy(dtype=float)
    figures: dict[str, float] = {}
    for basis in REPORTS:
        uplift_values = table[f"{basis}_uplift"].to_numpy(dtype=float)
        sigma_values = table[f"{basis}_sigma"].to_numpy(dtype=float)
        if combination == NET:
            uplift, independent, correlated = _weighted(energy=energy, uplift=uplift_values, sigma=sigma_values)
        else:
            uplift, independent, correlated = _inverse_variance(uplift=uplift_values, sigma=sigma_values)
        figures |= {
            f"{basis}_uplift": uplift,
            f"{basis}_sigma_independent": independent,
            f"{basis}_sigma_correlated": correlated,
        }
        if not math.isfinite(uplift):
            needs = "a positive energy behind it" if combination == NET else "a positive sigma"
            message = f"no combined {basis} uplift: not every one of the {what} has one with {needs}"
            warnings.append(AnalysisWarning(severity="medium", step=COMBINE_STEP, turbine="all", message=message))
    if combination == NET:
        message = (
            f"the combined sigma is a range: the {what}' errors are taken as independent at one end and as fully "
            "correlated at the other"
        )
    else:
        message = (
            f"the combined sigma is the mean of the sigmas with the {what}' errors independent and fully correlated"
        )
    warnings.append(AnalysisWarning(severity="low", step=COMBINE_STEP, turbine="all", message=message))
    return CombinedUplift(combination=combination, outputs=table, warnings=tuple(warnings), **figures)


def _inverse_variance(*, uplift: np.ndarray, sigma: np.ndarray) -> tuple[float, float, float]:
    """Return the inverse-variance-weighted uplift and its sigma with independent and with fully correlated errors."""
    nan = float("nan")
    with np.errstate(invalid="ignore"):
        usable = np.isfinite(uplift) & np.isfinite(sigma) & (sigma > 0)
    if not len(uplift) or not usable.all():
        return nan, nan, nan
    weights = 1.0 / np.square(sigma)
    share = weights / weights.sum()
    return float((share * uplift).sum()), float(np.sqrt(np.square(share * sigma).sum())), float((share * sigma).sum())


def _weighted(*, energy: np.ndarray, uplift: np.ndarray, sigma: np.ndarray) -> tuple[float, float, float]:
    """Return the energy-weighted uplift and its sigma with independent and with fully correlated errors."""
    nan = float("nan")
    with np.errstate(invalid="ignore"):
        usable = np.isfinite(uplift) & np.isfinite(energy) & (energy > 0) & (uplift > -1.0)
    if not usable.all():
        return nan, nan, nan
    without = energy / (1.0 + uplift)
    combined = float(energy.sum() / without.sum() - 1.0)
    if not np.isfinite(sigma).all():
        return combined, nan, nan
    weighted = sigma * without / without.sum()
    return combined, float(np.sqrt(np.square(weighted).sum())), float(weighted.sum())
