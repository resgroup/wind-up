"""A toggle-only energy-ratio uplift method behind the harness ``Method`` seam.

``ToggleEnergyRatioMethod`` is for toggle campaigns only: campaigns whose on/off
comparison is drawn entirely from the interleaved campaign blocks. It therefore accepts only
toggle inputs and raises on a prepost changeover.

Used timestamps require every turbine (test and references) to have finite power and a record valid
for uplift by the facts' record labels. Only the active-power column enters the ``rho`` computation;
the labels are used solely for row selection.

An optional **pairing filter** (``pairing_max_gap``) then drops any used row with no used row of the
other segment nearby, so a filter that removes one segment's rows in some conditions also removes the
other segment's rows from those conditions. Rows kept per segment after each selection stage are
reported as ``SubjectMeasurement.selection_accounting`` and written to a selection CSV. A caller of
:meth:`ToggleEnergyRatioMethod.measure` may also mark records through ``left_out_cycle_column``: such
a record removes its whole toggle cycle, so both states lose the same conditions.

**Two legs, blended.** The test power is compared against two references, each estimated on
its own row selection, and the two estimates are blended by minimum-variance weights, headline and
per bin. The *reference leg* (``sum``) compares against the summed power of a **reference subset**:
the ``sum`` estimate runs on every non-empty subset of the available references and keeps the
subset whose noise is smallest (ties to the larger subset), so a reference that tracks badly, or is
screened out for long stretches, loses to the subsets without it; every subset's result is written
to a CSV. The *block leg* (``block_mean``) needs **no references at all**: the campaign is tiled
into fixed wall-clock toggle cycles of ``toggle_period`` and every used row of a cycle is
compared against the cycle's mean test power, so the on/off ratio cancels the cycle's wind level
exactly; a cycle whose used rows lack either state is dropped (the ``block`` selection
stage). The two legs' errors come from different places (reference mismatch versus within-cycle
drift), which is what the blend exploits; their bootstraps share their block draws, so the blend's
sigma includes the legs' correlation (:func:`wind_up.block_bootstrap.combine_estimates`).
With no reference turbine at all the estimate is the block leg alone.

**The regression leg.** With ``reference_leg="regression"`` the estimate is one leg instead
(:mod:`wind_up.methods.toggle_regression`): each used row is compared against its cycle's mean test power
plus fitted weights times the references' signals, each centred on its own cycle mean. The weights are a
least-squares fit of the cycles' on-minus-off test power on the cycles' on-minus-off reference signals, a
set per power regime, shrunk a little toward zero. With every weight at zero this is the block leg, so
there is no blend; there is no subset search and no limit on the number of references, and a reference's
missing records cost the leg no rows. The weights are fitted once, on the campaign's own cycles, and the
resamples hold them fixed; every sigma and resample spread of the leg is widened by ``1 / (1 - p / n)``, for
the ``p`` degrees of freedom the fit spent on ``n`` cycles, which is what holding them fixed leaves out.

**Decisions on permuted labels.** The two data-driven decisions, the subset choice and the blend
weights, are judged on a bootstrap of the same rows with the on/off labels shuffled within each
toggle cycle: the same noise, blind to how it happened to split between the states. Ranking on
the realised sigma would favour the alternative whose realised uplift came out low (the on/off
contrast noise is skewed), biasing the estimate down and under-reporting sigma. The reported uplift
and sigma are always the actual ones; only the decisions read the permuted bootstrap.

**Cycle-swapped resamples.** With ``keep_resamples`` the measurement also carries the estimate recomputed
with the on and off labels swapped in a random half of the toggle cycles, a fresh draw of cycles each time
(:func:`wind_up.block_bootstrap.cycle_swapped_uplift`). Unlike the permuted bootstrap, a swap keeps each
state's run inside its cycle whole, and the cycles swapped in a draw depend only on the campaign's cycles
and the seed, so measurements of different records of one campaign pair up draw by draw. The draws are
centred on no uplift; their spread is the estimate's own plus a share of the real uplift, which is small
while the uplift is small beside one cycle's on/off scatter.

Every uplift — the headline and each power bin — comes with a non-optional 1-sigma uncertainty from
a circular block bootstrap (:mod:`wind_up.block_bootstrap`). It is computed after the
uplift, from the uplift's own frozen row selection and bin assignment, and only when the uplift is
finite, so it cannot change any uplift result. The bootstrap sees sampling variability only, so
sigma under-covers where the method is biased.

Each run writes a per-run folder ``toggle_energy_ratio_<test>_<upgradestart>_<lastdate>/``
under ``out_dir`` (a temp dir by default), holding CSVs named ``<kind>_<write time>.csv``: a
per-segment data-stats CSV, a headline results CSV, the per-leg selection and reference-subset CSVs, and -- when
``save_plots`` -- four diagnostic plots (a test-vs-reference scatter, a per-segment daily-ratio
timeseries, a per-segment used-data-coverage timeseries, and a pairing-gap histogram).
The rich stats let a human confirm the right data was received and interpreted: each leg's uplift
is re-derivable from its rows of the stats CSV as ``rho = used_test_mwh / used_ref_total_mwh`` per
segment, and the headline is the blend of the legs at the weight the results CSV reports.

**Bin power.** The power bins and ``power_band`` both read one per-row power, chosen by
``bin_power``. ``"baseline"`` (the default) is what the turbine makes untreated: ``rho_base *
ref_total`` on the reference leg, the mean of the cycle's baseline rows on the block leg; no
upgraded row enters it. ``"both_states"`` is the mean of the two states instead (``rho`` averaged
over the states; the two states' cycle means averaged), for a campaign in which neither state is
a true baseline. ``"cycle"`` is the two states' cycle means of the test power, averaged, on both
legs; the reference leg then also drops a cycle whose used rows lack either state. In every case a
row's own state cannot move it between bins.
"""

from __future__ import annotations

import copy
import logging
import tempfile
from dataclasses import dataclass, field, replace
from itertools import combinations
from pathlib import Path
from typing import TYPE_CHECKING, Literal, NamedTuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import PercentFormatter

from wind_up.analysis import TOGGLE
from wind_up.block_bootstrap import (
    BootstrapResult,
    CombinedEstimate,
    bootstrap_ratio_uplift,
    combine_estimates,
    cycle_swapped_uplift,
)
from wind_up.conditions import condition_bins, energy_ratio_by_bin, label_column, validate_conditions
from wind_up.diagnostics import DiagnosticContext, stages, write_common_diagnostics, write_run_config
from wind_up.filtering import blank_missing
from wind_up.labels import OFF, ON
from wind_up.layout import ROTOR_DIAMETER_COL
from wind_up.method import MethodConfigurationError
from wind_up.methods.toggle_regression import (
    REGRESSION_COVARIATES,
    inflate_bootstrap,
    reference_frame,
    regression_reference_total,
)
from wind_up.operating_state import VALID_UPLIFT_COL
from wind_up.planning import mode_of, write_for_inspection
from wind_up.subject import (
    BASELINE,
    UPGRADED,
    SubjectMeasurement,
    SubjectRecords,
    first_asking_aep,
    group_output,
    subject_records,
    unused_measurement_warnings,
)
from wind_up.toggle import (
    ToggleRowSets,
    ToggleSchedule,
    gap_to_other_segment,
    is_toggle,
    pair_within,
    resolve_toggle,
    toggle_upgrade_start,
)

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import numpy.typing as npt

    from wind_up.analysis import AnalysisOutput, AnalysisSpec
    from wind_up.facts import WindFarmFacts
    from wind_up.schema import ColumnSchema

_SEGMENTS = ("all", "baseline", "upgraded")
_MIN_POINTS_FOR_TIMEBASE = 2
# The cell name (and the ``(condition, condition_bin)`` key) of the headline uplift.
_OVERALL = "overall"

# ``SubjectMeasurement.labeled_rows`` segment labels. "excluded" = claimed by neither side (e.g.
# pre-campaign), which is distinct from a row in a segment that failed the filters (``used`` False).
_BASELINE = BASELINE
_UPGRADED = UPGRADED
_EXCLUDED = "excluded"
# Circular-block length for the uncertainty bootstrap, in hours. Must hold several on/off toggle
# cycles, so raise it for a campaign with a slow toggle period.
DEFAULT_BLOCK_HOURS = 6.0
# ``power`` is the only axis this method can offer: it is derived from the references, so the
# treatment cannot move a row between bins. Binning by the test turbine's ws/TI would condition on
# post-treatment signals, which this method exists not to do (see the module docstring).
_SUPPORTED_CONDITIONS: tuple[str, ...] = ("power",)
# The two legs the estimate blends (see the module docstring), in blend order: the first is the one
# the row-selection accounting and the reference-side diagnostics report.
_REFERENCE_LEG = "sum"
_BLOCK_LEG = "block_mean"
_COMBINED = "combined"
# The subset choice runs 2**n - 1 estimates; refuse past this many references.
_MAX_REFS_FOR_SUBSETS = 8
_BIN_POWERS = ("baseline", "both_states", "cycle")
# Joins a named bin set's condition to a bin's name in a cell name.
_SET_SEP = "|"
_REFERENCE_LEGS = ("subsets", "regression")

logger = logging.getLogger(__name__)


class _Selection(NamedTuple):
    """The cumulative used-row mask after each selection stage."""

    filtered: pd.Series
    not_excluded: pd.Series
    paired: pd.Series
    blocked: pd.Series


@dataclass(frozen=True)
class _Estimate:
    """One leg's (or the blend's) complete estimate: what the outputs, the labels and the blend read."""

    mode: str
    refs: list[str]
    selection: _Selection
    used: npt.NDArray[np.bool_]
    ref_total: npt.NDArray[np.float64]
    label: npt.NDArray[np.float64]
    rho_base: float
    rho_up: float
    uplift: float
    sigma_overall: float
    per_bin: pd.DataFrame | None
    boot: BootstrapResult | None
    accounting: pd.DataFrame
    diagnostics: pd.DataFrame
    # The label-permuted bootstrap the decisions read; None for the blend (which decides nothing further).
    decision_boot: BootstrapResult | None = None
    # The blend's per-cell resamples (a leg's own are in ``boot``).
    resamples: dict[str, npt.NDArray[np.float64]] | None = None
    # Per cell, the uplift with the labels of random cycles swapped; None when not asked for.
    cycle_swapped: dict[str, npt.NDArray[np.float64]] | None = None

    @property
    def decision_sigma(self) -> float:
        """The headline sigma the decisions are judged on: that of the label-permuted bootstrap."""
        return _cell_sigma(self.decision_boot, _OVERALL)


def permute_labels_within_blocks(
    *,
    upgraded: npt.NDArray[np.bool_],
    baseline: npt.NDArray[np.bool_],
    used: npt.NDArray[np.bool_],
    ids: npt.NDArray[np.int64] | None,
    rng: np.random.Generator,
) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_]]:
    """Shuffle the on/off labels among the used campaign rows of each block; unused rows keep theirs.

    Every block keeps its on and off counts, so the permuted campaign has the same structure as the
    real one and differs only in which rows are called on. With ``ids`` None the labels are shuffled
    over the whole campaign.
    """
    up_p = upgraded.copy()
    base_p = baseline.copy()
    campaign_used = np.flatnonzero(used & (upgraded | baseline))
    if ids is None:
        groups = [campaign_used]
    else:
        groups = [campaign_used[ids[campaign_used] == b] for b in np.unique(ids[campaign_used])]
    for rows in groups:
        if len(rows) < 2:  # noqa: PLR2004 - nothing to shuffle
            continue
        order = rng.permutation(rows)
        up_p[rows] = upgraded[order]
        base_p[rows] = baseline[order]
    return up_p, base_p


def _infer_timebase(index: pd.DatetimeIndex) -> pd.Timedelta:
    """Infer the analysis timebase as the median spacing of the sorted unique timestamps."""
    unique = pd.DatetimeIndex(pd.unique(index)).sort_values()
    if len(unique) < _MIN_POINTS_FOR_TIMEBASE:
        return pd.Timedelta(minutes=10)
    return pd.Timedelta(np.median(np.diff(unique.to_numpy())))


def block_ids(index: pd.DatetimeIndex, *, start: pd.Timestamp, block: pd.Timedelta) -> npt.NDArray[np.int64]:
    """Index of the fixed wall-clock block of length ``block``, tiled forward from ``start``, holding each row."""
    return np.floor(np.asarray((index - start) / block, dtype=float)).astype(np.int64)


def blocks_with_both_states(
    ids: npt.NDArray[np.int64], *, baseline: npt.NDArray[np.bool_], upgraded: npt.NDArray[np.bool_]
) -> npt.NDArray[np.bool_]:
    """Per row: whether its block holds at least one ``baseline`` and one ``upgraded`` row."""
    both = set(np.unique(ids[baseline])) & set(np.unique(ids[upgraded]))
    return np.isin(ids, list(both))


def _block_sum(ids: npt.NDArray[np.int64], values: npt.NDArray[np.float64], mask: npt.NDArray[np.bool_]) -> pd.Series:
    """Sum of ``values`` over the ``mask`` rows of each block, indexed by block id."""
    return pd.Series(values[mask]).groupby(ids[mask]).sum()


def _per_row(ids: npt.NDArray[np.int64], per_block: pd.Series) -> npt.NDArray[np.float64]:
    """Broadcast a per-block value back onto rows; NaN for a row whose block has no value."""
    return per_block.reindex(ids).to_numpy(dtype=float)


def _wide_column(scada_df: pd.DataFrame, *, turbine_col: str, value_col: str) -> pd.DataFrame:
    """Pivot long SCADA to a timestamp x turbine table of ``value_col`` (NaN where missing)."""
    tmp = scada_df[[turbine_col, value_col]].copy()
    tmp["_ts"] = scada_df.index
    return tmp.pivot_table(
        index="_ts",
        columns=turbine_col,
        values=value_col,
        aggfunc="first",
    )


def restrict_to_campaign(mi: SubjectRecords) -> SubjectRecords:
    """Drop pre-campaign rows so the on/off comparison shares a distribution.

    The harness window can also carry a pre-campaign baseline, whose distribution differs from the
    campaign and reintroduces the covariate shift toggling exists to avoid. Restrict the input to
    records at/after the toggle start, leaving only the interleaved on/off blocks. A no-op when the
    schedule has no explicit start (e.g. an already-campaign-only ``toggle_df``).
    """
    timing = mi.timing
    if not (isinstance(timing, ToggleSchedule) and timing.start is not None):
        return mi
    return replace(mi, records=mi.records.loc[mi.records.index >= timing.start])


@dataclass
class ToggleEnergyRatioMethod:
    """Pluggable toggle-only energy-ratio baseline.

    Accepts only toggle campaigns; ``estimate`` raises on a prepost changeover. Always fits on the
    interleaved campaign on/off blocks, so on and off share a wind distribution.

    Reads the ``active_power`` column role and the record labels; other roles feed diagnostics only.
    The toggle cycle and its datum are the modification's, and the timebase and each subject's rating are the
    facts'.

    :param name: method name shown in the leaderboard
    :param out_dir: where per-run folders are written; a temp dir when ``None``
    :param save_plots: also write the diagnostic plots under ``<run>/plots``
    :param conditions: condition axes to report a per-bin uplift over. Only ``"power"`` is supported
        (see :meth:`_conditional_frame`); defaults to reporting none.
    :param block_hours: circular-block length for the uncertainty bootstrap. Must hold several on/off
        toggle cycles and stay a small fraction of the campaign; raise it for a slow toggle cycle,
        for which :data:`DEFAULT_BLOCK_HOURS` may span only a cycle or two.
    :param n_resamples: bootstrap resamples; block sums are precomputed, so this can be generous.
    :param bootstrap_seed: RNG seed for the bootstrap, so a reported sigma is reproducible.
    :param pairing_max_gap: when set, a used row of one segment is kept only if the other segment has
        a used row within this gap, inclusive (a gap of exactly ``pairing_max_gap`` is kept). Must be
        a positive whole multiple of the timebase; ``None`` disables pairing.
    :param bin_power: the per-row power the bins and ``power_band`` read (see the module docstring):
        ``"baseline"`` (default), ``"both_states"`` or ``"cycle"``.
    :param power_band: when set, ``(lo, hi]`` in kW: each leg keeps only the used rows whose bin
        power lies in it, and estimates its uplift over those. ``None`` keeps every used row.
    :param power_bin_sets: further sets of power bins to report, as bin edges in kW by set name. Each
        is reported as the condition ``power:<name>``, beside the ``power`` condition's own bins when
        that is asked for. All sets share one bootstrap, so their resamples pair up draw by draw.
    :param keep_resamples: return the resampled uplifts of every cell, from the bootstrap and from the
        cycle-swapped draws, on the measurement :meth:`measure` returns. An analysis output does not
        carry them, so :meth:`estimate` refuses the option.
    :param reference_leg: how the references are used. ``"subsets"`` (default) is the reference-sum leg
        on its best subset, blended with the block leg. ``"regression"`` is the regression leg alone
        (see the module docstring): the first ``regression_max_references`` references given, each
        with fitted weights, no subset search and no blend; a reference outage costs the estimate no rows.
    :param regression_ridge: the regression leg's shrinkage of its reference weights, as a fraction of
        the data's own information about each.
    :param regression_regimes: the regression leg fits its weights separately between these fractions
        of the subject's rated power of the cycle's mean power; one set of weights without a rating.
    :param regression_covariates: further reference signals the regression leg reads, of
        ``"wind_speed"`` (the ``wind_speed`` column role) and ``"direction"`` (``nacelle_position``).
        Only the references' signals are read, never the test turbine's.
    :param regression_max_references: the most references the regression leg reads, which bounds its
        memory on a large farm.
    """

    name: str = "toggle_energy_ratio"
    out_dir: Path | None = None
    save_plots: bool = False
    conditions: tuple[str, ...] = ()
    block_hours: float = DEFAULT_BLOCK_HOURS
    n_resamples: int = 1000
    bootstrap_seed: int = 0
    pairing_max_gap: pd.Timedelta | None = None
    bin_power: Literal["baseline", "both_states", "cycle"] = "baseline"
    power_band: tuple[float, float] | None = None
    power_bin_sets: Mapping[str, Sequence[float]] | None = None
    keep_resamples: bool = False
    reference_leg: Literal["subsets", "regression"] = "subsets"
    regression_ridge: float = 0.03
    regression_regimes: tuple[float, ...] = (0.25, 0.6, 0.9)
    regression_covariates: tuple[str, ...] = ()
    regression_max_references: int = 10
    _columns: ColumnSchema | None = field(default=None, init=False, repr=False)
    _given_cycle: pd.Timedelta | None = field(default=None, init=False, repr=False)
    _given_datum: pd.Timestamp | None = field(default=None, init=False, repr=False)
    _timebase: pd.Timedelta | None = field(default=None, init=False, repr=False)
    _rated_power_kw: float | None = field(default=None, init=False, repr=False)
    _left_out_column: str | None = field(default=None, init=False, repr=False)
    _left_out_cycle_column: str | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        """Validate ``conditions``, ``bin_power``, ``power_band`` and ``power_bin_sets``."""
        for set_name, edges in (self.power_bin_sets or {}).items():
            values = np.asarray(list(edges), dtype=float)
            increasing = len(values) > 1 and np.isfinite(values).all() and (np.diff(values) > 0).all()
            if _SET_SEP in set_name or not increasing:
                msg = (
                    f"{self.name}: power_bin_sets[{set_name!r}] needs a name without {_SET_SEP!r} and at least two "
                    f"finite, increasing edges, got {list(edges)}"
                )
                raise ValueError(msg)
        validate_conditions(self.conditions, supported=_SUPPORTED_CONDITIONS, method_name=self.name)
        if self.bin_power not in _BIN_POWERS:
            msg = f"{self.name}: bin_power must be one of {_BIN_POWERS}, got {self.bin_power!r}"
            raise ValueError(msg)
        if self.power_band is not None:
            lo, hi = self.power_band
            if not (np.isfinite(lo) and np.isfinite(hi) and lo < hi):
                msg = f"{self.name}: power_band must be finite (lo, hi] with lo < hi, got {self.power_band}"
                raise ValueError(msg)
        self._check_regression_options()

    def _check_regression_options(self) -> None:
        if self.reference_leg not in _REFERENCE_LEGS:
            msg = f"{self.name}: reference_leg must be one of {_REFERENCE_LEGS}, got {self.reference_leg!r}"
            raise ValueError(msg)
        unknown = [c for c in self.regression_covariates if c not in REGRESSION_COVARIATES]
        if unknown:
            msg = f"{self.name}: regression_covariates {unknown} are not among {REGRESSION_COVARIATES}"
            raise ValueError(msg)
        if not (np.isfinite(self.regression_ridge) and self.regression_ridge >= 0):
            msg = f"{self.name}: regression_ridge must be finite and not negative, got {self.regression_ridge}"
            raise ValueError(msg)
        if self.regression_max_references < 1:
            msg = f"{self.name}: regression_max_references must be at least 1, got {self.regression_max_references}"
            raise ValueError(msg)
        if list(self.regression_regimes) != sorted(set(self.regression_regimes)):
            msg = f"{self.name}: regression_regimes must be increasing, got {self.regression_regimes}"
            raise ValueError(msg)
        if not all(np.isfinite(edge) and 0.0 <= edge <= 1.0 for edge in self.regression_regimes):
            msg = (
                f"{self.name}: regression_regimes are fractions of rated power, each finite and from 0 to 1, "
                f"got {self.regression_regimes}"
            )
            raise ValueError(msg)

    def _regression_references(self, mi: SubjectRecords, wide_all: pd.DataFrame) -> list[str]:
        """Return the references the regression leg reads: the first ``regression_max_references`` with records.

        The order is the one the analysis gave them in (``candidate_references``), not the columns' of
        ``wide_all``, which a pivot has sorted.
        """
        present = {str(c) for c in wide_all.columns}
        given = [r for r in dict.fromkeys(mi.candidate_references) if r in present]
        return given[: self.regression_max_references]

    def estimate(self, facts: WindFarmFacts, analyses: Sequence[AnalysisSpec]) -> list[AnalysisOutput]:
        """Answer each analysis of a toggled modification in ``facts``, one output per analysis, in order.

        Each subject is measured from the first record any subject compares to the end of the
        analysis's period: its on and off records against the analysis's candidate references,
        leaving out each timestamp where any of them has a record not valid for uplift. A subject's records that
        the analysis's labels leave out keep their toggle state and are filtered like a caller's
        excluded row. The record labels are computed once per call. The group's campaign uplift weights the
        subjects by the energy they produced with the modification on. No AEP uplift is reported; the
        first analysis asking for one carries the one warning of it.
        """
        if self.keep_resamples:
            msg = f"{self.name}: keep_resamples is for measure(); an analysis output does not carry the resamples"
            raise MethodConfigurationError(msg)
        for analysis in analyses:
            facts.check(analysis)
            modification = facts.measured(analysis)
            if ROTOR_DIAMETER_COL not in facts.turbines.columns:
                msg = f"{self.name} plans each subject, which needs the turbine table's {ROTOR_DIAMETER_COL!r}"
                raise MethodConfigurationError(msg)
            if mode_of(facts, analysis) != TOGGLE:
                msg = (
                    f"{self.name} measures toggle tests only; analysis {analysis.name!r} of {modification.name!r} "
                    "is not a toggle analysis"
                )
                raise MethodConfigurationError(msg)
        facts.columns.require_roles(("active_power",))
        labels = facts.record_labels()
        warn_at = first_asking_aep(analyses)
        return [
            self._answer(facts, analysis, labels=labels, warn_no_aep=position == warn_at)
            for position, analysis in enumerate(analyses)
        ]

    def measure(
        self,
        records: SubjectRecords,
        *,
        columns: ColumnSchema,
        toggle_cycle: pd.Timedelta,
        toggle_datum: pd.Timestamp,
        timebase: pd.Timedelta | None = None,
        rated_power_kw: float | None = None,
        left_out_column: str | None = None,
        left_out_cycle_column: str | None = None,
    ) -> SubjectMeasurement:
        """Measure one subject's uplift over its on and off records and write its diagnostics.

        The step :meth:`estimate` takes for each subject of an analysis.

        :param records: the subject's records, carrying the record labels' operating states
        :param columns: the records' column roles; ``active_power`` is required
        :param toggle_cycle: one toggle cycle, a positive whole multiple of the timebase: the block
            length of the block leg and the label permutation
        :param toggle_datum: any boundary of the toggle-cycle grid; a ``ToggleSchedule`` must start on it
        :param timebase: the records' timebase; inferred from them when ``None``
        :param rated_power_kw: the subject's rating, required when ``"power"`` is in ``conditions``
        :param left_out_column: a boolean column of the records, never NaN, marking records left out of
            the comparison; a marked reference record leaves its timestamp out of the reference leg
        :param left_out_cycle_column: a boolean column of the records, never NaN; a marked record leaves
            its whole toggle cycle out of the comparison, on both legs
        """
        columns.require_roles(("active_power",))
        if VALID_UPLIFT_COL not in records.records.columns:
            msg = f"{self.name} reads the record labels; the records carry no {VALID_UPLIFT_COL!r} column"
            raise MethodConfigurationError(msg)
        if "power" in self.conditions and rated_power_kw is None:
            msg = f"{self.name}: rated_power_kw is required when 'power' is in conditions; the bin edges scale with it"
            raise MethodConfigurationError(msg)
        bound = self._bound(
            columns=columns,
            toggle_cycle=toggle_cycle,
            toggle_datum=toggle_datum,
            timebase=timebase,
            rated_power_kw=rated_power_kw,
            left_out_column=left_out_column,
        )
        bound._left_out_cycle_column = left_out_cycle_column  # noqa: SLF001 - its own class
        return bound._estimate_one(records)  # noqa: SLF001 - its own class

    def _bound(
        self,
        *,
        columns: ColumnSchema,
        toggle_cycle: pd.Timedelta,
        toggle_datum: pd.Timestamp,
        timebase: pd.Timedelta | None,
        rated_power_kw: float | None,
        left_out_column: str | None,
    ) -> ToggleEnergyRatioMethod:
        """Return a copy holding the facts one measurement reads."""
        bound = copy.copy(self)
        bound._columns = columns  # noqa: SLF001 - its own class
        bound._given_cycle = toggle_cycle  # noqa: SLF001 - its own class
        bound._given_datum = toggle_datum  # noqa: SLF001 - its own class
        bound._timebase = timebase  # noqa: SLF001 - its own class
        bound._rated_power_kw = rated_power_kw  # noqa: SLF001 - its own class
        bound._left_out_column = left_out_column  # noqa: SLF001 - its own class
        return bound

    @property
    def _schema(self) -> ColumnSchema:
        """Return the column schema; set by :meth:`measure`."""
        assert self._columns is not None  # noqa: S101 - set by measure
        return self._columns

    @property
    def _cycle(self) -> pd.Timedelta:
        """Return the toggle cycle; set by :meth:`measure`."""
        assert self._given_cycle is not None  # noqa: S101 - set by measure
        return self._given_cycle

    def _answer(
        self, facts: WindFarmFacts, analysis: AnalysisSpec, *, labels: pd.DataFrame, warn_no_aep: bool
    ) -> AnalysisOutput:
        """Measure every subject and placebo turbine of one analysis over the records it compares, and combine them.

        Each subject is measured over its plan's span against its plan's power references; a subject
        that cannot be planned is a row of NaN. A placebo turbine is measured from the first record any
        subject compares to the end of the period, against the analysis's other references, and its
        records settling after a change of its placebo toggle are left out of its own measurement only.
        """
        modification = facts.measured(analysis)
        planned = facts.plan(analysis, record_labels=labels)
        write_for_inspection(facts, planned, analysis=analysis, out_dir=self.out_dir)
        sides = facts.comparison_sides(replace(analysis, include_labels=(), exclude_labels=()), record_labels=labels)
        stated_side = np.isin(sides.to_numpy(), [ON, OFF])
        turbine_col = facts.columns.turbine
        subject_rows = labels[turbine_col].isin(facts.subjects_of(analysis)).to_numpy()
        kept = np.ones(len(labels), dtype=bool)
        for name in analysis.include_labels:
            kept &= labels[name].to_numpy(dtype=bool)
        for name in analysis.exclude_labels:
            kept &= ~labels[name].to_numpy(dtype=bool)
        withheld = subject_rows & ~kept
        compared = pd.DatetimeIndex(labels.index[stated_side])
        first_record = pd.DatetimeIndex(facts.records.index).min()
        span = (compared.min() if len(compared) else first_record, analysis.period[1])
        measured: dict[str, SubjectMeasurement | str] = {}
        for subject in [*facts.subjects_of(analysis), *analysis.placebo_timing]:
            if subject in planned.unplanned:
                measured[subject] = planned.unplanned[subject]
                continue
            plan = planned.plans.get(subject)
            mine = (labels[turbine_col] == subject).to_numpy()
            side = sides[mine]
            toggle = modification
            left_out_rows = withheld
            if subject in analysis.placebo_timing:
                toggle = facts.placebo_change(analysis, turbine=subject)
                left_out_rows = mine & ~kept
                left_out_rows[mine] |= toggle.settling(pd.DatetimeIndex(labels.index[mine]), turbine=subject)
            records = subject_records(
                facts,
                analysis if plan is None else replace(analysis, references=plan.power_references),
                subject=subject,
                span=span if plan is None else (plan.start, plan.end),
                timing=toggle.toggle_timing(subject),
                record_labels=labels,
            )
            index = pd.DatetimeIndex(records.records.index.unique()).sort_values()
            timing = pd.DataFrame(
                {"toggle_on": (side == ON).to_numpy(), "toggle_off": (side == OFF).to_numpy()},
                index=pd.DatetimeIndex(side.index),
            ).reindex(index, fill_value=False)
            frame = records.records
            left_out = None
            if left_out_rows.any():
                frame = _with_withheld(frame, labels=labels, withheld=left_out_rows, turbine_col=turbine_col)
                left_out = _WITHHELD_COL
            records = replace(records, records=frame, timing=timing)
            try:
                measured[subject] = self.measure(
                    records,
                    columns=facts.columns,
                    left_out_column=left_out,
                    toggle_cycle=toggle.cycle,
                    toggle_datum=toggle.datum(first_record=first_record),
                    timebase=facts.timebase,
                    rated_power_kw=facts.rated_power_kw(subject),
                )
            except ValueError as error:
                if isinstance(error, MethodConfigurationError):
                    raise
                measured[subject] = str(error)
        warnings = (
            *facts.warnings(),
            *(w for w in planned.warnings if w.severity != "high"),
            *unused_measurement_warnings(facts, analysis, name=self.name),
        )
        output = group_output(
            analysis,
            facts=facts,
            measurements=measured,
            name=self.name,
            warnings=warnings,
            placebo=list(analysis.placebo_timing),
            warn_no_aep=warn_no_aep,
            supports_inverse_variance=True,
        )
        output.plans = planned.plans
        return output

    def _estimate_one(self, mi: SubjectRecords) -> SubjectMeasurement:
        """Estimate the test turbine's P50 uplift for one toggle campaign and write diagnostics."""
        if not is_toggle(mi.timing):
            msg = (
                f"ToggleEnergyRatioMethod only supports toggle campaigns, but upgrade_timing is a "
                f"{type(mi.timing).__name__} (a prepost changeover). Pass a toggle schedule "
                f"or toggle_df; this method has no prepost baseline to compare against."
            )
            raise ValueError(msg)

        mi = restrict_to_campaign(mi)
        mi = replace(mi, records=blank_missing(mi.records, active_power_col=self._schema.active_power))
        wide_all = _wide_column(mi.records, turbine_col=mi.turbine_col, value_col=self._schema.active_power)
        test = mi.subject
        timebase = self._timebase if self._timebase is not None else _infer_timebase(mi.records.index)
        self._check_pairing_gap(timebase)
        rows = resolve_toggle(mi.timing, wide_all.index)
        block = self._toggle_period(timebase)
        datum = self._toggle_datum(mi, wide_all.index)

        components: dict[str, _Estimate] = {}
        subsets: pd.DataFrame | None = None
        n_refs_available = len(mi.references_among(wide_all.columns))
        regression = bool(n_refs_available) and self.reference_leg == "regression"
        if regression:
            components[_REFERENCE_LEG] = self._component(
                mi,
                mode=_REFERENCE_LEG,
                wide_all=wide_all,
                test=test,
                timebase=timebase,
                block=block,
                datum=datum,
                rows=rows,
                refs=self._regression_references(mi, wide_all),
            )
        elif n_refs_available:
            components[_REFERENCE_LEG], subsets = self._choose_references(
                mi, wide_all=wide_all, test=test, timebase=timebase, block=block, datum=datum, rows=rows
            )
        else:
            # Nothing for the reference leg to work with: the estimate is the block leg alone, which
            # needs no references, rather than a failed estimate.
            logger.warning(
                "%s: no reference turbines available for test_wtg %r; the estimate is the %r leg alone",
                self.name,
                test,
                _BLOCK_LEG,
            )
        if regression:
            # The regression leg holds the block leg within it (every weight at zero), so it stands alone.
            est = components[_REFERENCE_LEG]
        else:
            components[_BLOCK_LEG] = self._component(
                mi,
                mode=_BLOCK_LEG,
                wide_all=wide_all,
                test=test,
                timebase=timebase,
                block=block,
                datum=datum,
                rows=rows,
            )
            est = (
                _combine(
                    components[_REFERENCE_LEG],
                    components[_BLOCK_LEG],
                    upgraded=rows.upgraded,
                    bin_sets=self._bin_sets(),
                )
                if _REFERENCE_LEG in components
                else components[_BLOCK_LEG]
            )

        ref_set = set(est.refs)
        wide = wide_all[[c for c in wide_all.columns if c == test or c in ref_set]]
        stats = pd.concat(
            [
                _segment_stats(
                    mi,
                    wide=wide_all[[c for c in wide_all.columns if c == test or c in set(component.refs)]],
                    used=component.used,
                    toggle_rows=rows,
                    ref_total=component.ref_total,
                    timebase=timebase,
                    active_power_col=self._schema.active_power,
                ).assign(component=mode)
                for mode, component in components.items()
            ],
            ignore_index=True,
        )
        self._write_outputs(
            mi,
            wide=wide,
            stats=stats,
            est=est,
            components=components,
            timebase=timebase,
            rows=rows,
            subsets=subsets,
            n_refs_available=n_refs_available,
        )
        resamples, cycle_swapped = _resample_frames(est) if self.keep_resamples else (None, None)
        return SubjectMeasurement(
            p50_overall=float(est.uplift),
            p50_by_condition=est.per_bin,
            sigma_overall=est.sigma_overall,
            uncertainty_diagnostics=_harness_diagnostics(est.diagnostics),
            labeled_rows=self._labeled_rows(mi, wide=wide, test=test, used=est.used, rows=rows, label=est.label),
            selection_accounting=est.accounting,
            resamples=resamples,
            cycle_swapped_resamples=cycle_swapped,
        )

    def _component(
        self,
        mi: SubjectRecords,
        *,
        mode: str,
        wide_all: pd.DataFrame,
        test: str,
        timebase: pd.Timedelta,
        block: pd.Timedelta | None,
        datum: pd.Timestamp,
        rows: ToggleRowSets,
        refs: list[str] | None = None,
        with_actual: bool = True,
    ) -> _Estimate:
        """Run one leg end to end: row selection, reference, uplift, bins and the two bootstraps.

        ``refs`` names the references the ``sum`` leg uses (the block leg compares the test turbine
        against its own block, so references play no part, not even in the row filters: a reference
        outage must not cost it rows). ``with_actual=False`` skips the actual bootstrap (a subset
        that is only being ranked on its permuted sigma); the label-permuted bootstrap always runs.
        """
        refs = [] if mode == _BLOCK_LEG else list(refs or [])
        if mode == _REFERENCE_LEG and not refs:
            msg = f"{self.name}: the {mode!r} leg needs at least one reference turbine"
            raise ValueError(msg)
        # Narrow to the mode's turbines and blank the cells the campaign says may not contribute, so
        # the estimate and every diagnostic see one consistent selection.
        ref_set = set(refs)
        wide = mi.mask_invalid(wide_all[[c for c in wide_all.columns if c == test or c in ref_set]])

        baseline = rows.campaign_baseline
        test_pw = wide[test].to_numpy(dtype=float)
        campaign = baseline | rows.upgraded
        ids = block_ids(wide.index, start=datum, block=block) if block is not None and campaign.any() else None
        # The regression leg reads a reference row by row, so the references filter no rows of it.
        regression = mode == _REFERENCE_LEG and self.reference_leg == "regression"
        both_states = mode == _BLOCK_LEG or regression or self.bin_power == "cycle"
        selection = self._selection(
            mi,
            wide=wide,
            test=test,
            refs=[] if regression else refs,
            rows=rows,
            ids=ids,
            both_states=both_states,
        )
        used = selection.blocked.to_numpy()
        ref_total, inflation = (
            self._regression_total(mi, wide=wide, test_pw=test_pw, refs=refs, used=used, rows=rows, ids=ids)
            if regression
            else (self._reference_total(mode=mode, wide=wide, refs=refs, test_pw=test_pw, used=used, ids=ids), 1.0)
        )

        rho_base = _rho(test_pw, ref_total, used & baseline)
        rho_up = _rho(test_pw, ref_total, used & rows.upgraded)
        label = self._bin_power(
            mode=_BLOCK_LEG if regression else mode,
            test_pw=test_pw,
            ref_total=ref_total,
            baseline=used & baseline,
            upgraded=used & rows.upgraded,
            ids=ids,
            rho_base=rho_base,
            rho_up=rho_up,
        )
        in_band = None
        if self.power_band is not None:
            lo, hi = self.power_band
            in_band = used & (label > lo) & (label <= hi)
            used = in_band
            rho_base = _rho(test_pw, ref_total, used & baseline)
            rho_up = _rho(test_pw, ref_total, used & rows.upgraded)
        accounting = self._selection_accounting(selection, rows=rows, power_band=in_band)
        recoverable = np.isfinite(rho_base) and rho_base != 0 and np.isfinite(rho_up)
        uplift = rho_up / rho_base - 1.0 if recoverable else np.nan

        frames = [
            self._conditional_frame(
                test_pw=test_pw,
                ref_total=ref_total,
                label=label,
                baseline=used & baseline,
                upgraded=used & rows.upgraded,
                condition=condition,
                bins=edges,
            )
            for condition, edges in self._bin_sets().items()
        ]
        per_bin = None
        if frames:
            per_bin = (frames[0] if len(frames) == 1 else pd.concat(frames, ignore_index=True)).rename(
                columns={"sum_actual": f"sum_actual_{mode}", "sum_counterfactual": f"sum_counterfactual_{mode}"}
            )

        # Uncertainty runs strictly after the uplift, off the same frozen row selection and bin
        # assignment, and only when there is a finite uplift to qualify.
        membership = self._cell_membership(label=label, used=used)

        def _run_bootstrap(up: npt.NDArray[np.bool_], base: npt.NDArray[np.bool_]) -> BootstrapResult:
            return self._bootstrap(
                index=wide.index,
                test_pw=test_pw,
                ref_total=ref_total,
                used=used,
                upgraded=up,
                baseline=base,
                membership=membership,
                timebase=timebase,
                inflation=inflation,
            )

        boot = _run_bootstrap(rows.upgraded, baseline) if with_actual and np.isfinite(uplift) else None
        decision_boot = None
        if np.isfinite(uplift):
            # Same rows, span, blocks, seed and cells as the actual bootstrap; only the labels differ.
            up_p, base_p = permute_labels_within_blocks(
                upgraded=rows.upgraded,
                baseline=baseline,
                used=used,
                ids=ids,
                rng=np.random.default_rng(self.bootstrap_seed),
            )
            decision_boot = _run_bootstrap(up_p, base_p)
        cycle_swapped = None
        if self.keep_resamples and with_actual and ids is not None and np.isfinite(uplift):
            cycle_swapped = self._cycle_swapped(
                ids,
                used=used,
                test_pw=test_pw,
                ref_total=ref_total,
                upgraded=rows.upgraded,
                baseline=baseline,
                membership=membership,
                inflation=inflation,
            )
        uplift_by_cell = {_OVERALL: uplift}
        if per_bin is not None:
            cells = [_cell_key(c, b) for c, b in zip(per_bin["condition"], per_bin["condition_bin"], strict=True)]
            per_bin["sigma_uplift"] = [_cell_sigma(boot, cell) for cell in cells]
            uplift_by_cell.update({cell: float(u) for cell, u in zip(cells, per_bin["p50_uplift"], strict=True)})
        diagnostics = _uncertainty_diagnostics(
            boot,
            membership=membership,
            upgraded=used & rows.upgraded,
            baseline=used & baseline,
            used=used,
            uplift_by_cell=uplift_by_cell,
        )
        diagnostics.insert(0, "component", mode)
        return _Estimate(
            mode=mode,
            refs=refs,
            selection=selection,
            used=used,
            ref_total=ref_total,
            label=label,
            rho_base=rho_base,
            rho_up=rho_up,
            uplift=uplift,
            sigma_overall=_cell_sigma(boot, _OVERALL),
            per_bin=per_bin,
            boot=boot,
            accounting=accounting,
            diagnostics=diagnostics,
            decision_boot=decision_boot,
            cycle_swapped=cycle_swapped,
        )

    def _cycle_swapped(
        self,
        ids: npt.NDArray[np.int64],
        *,
        used: npt.NDArray[np.bool_],
        test_pw: npt.NDArray[np.float64],
        ref_total: npt.NDArray[np.float64],
        upgraded: npt.NDArray[np.bool_],
        baseline: npt.NDArray[np.bool_],
        membership: dict[str, npt.NDArray[np.bool_]],
        inflation: float = 1.0,
    ) -> dict[str, npt.NDArray[np.float64]]:
        """Per cell, the uplift of the used records with the labels of random campaign cycles swapped.

        The draws scatter about zero; ``inflation`` widens them as it widens the bootstrap's (the regression leg).
        """
        used_idx = np.flatnonzero(used)
        draws = cycle_swapped_uplift(
            test_power=test_pw[used_idx],
            ref_total=ref_total[used_idx],
            upgraded=upgraded[used_idx],
            baseline=baseline[used_idx],
            cell_membership=membership,
            cycle=ids[used_idx],
            n_resamples=self.n_resamples,
            seed=self.bootstrap_seed,
        )
        return draws if inflation == 1.0 else {cell: values * inflation for cell, values in draws.items()}

    def _choose_references(
        self,
        mi: SubjectRecords,
        *,
        wide_all: pd.DataFrame,
        test: str,
        timebase: pd.Timedelta,
        block: pd.Timedelta | None,
        datum: pd.Timestamp,
        rows: ToggleRowSets,
    ) -> tuple[_Estimate, pd.DataFrame | None]:
        """Run the ``sum`` leg on every non-empty reference subset; return the smallest-sigma one.

        The sigma ranked is the ``decision_sigma`` of the label-permuted bootstrap; the subsets skip
        their actual bootstrap and the winner is re-run in full. Ties go to the larger subset, then
        to the earlier in enumeration (the context's reference order). No finite sigma anywhere ->
        the full set. The second value lists every subset's result with the winner marked.
        """
        refs_all = mi.references_among(wide_all.columns)
        if len(refs_all) > _MAX_REFS_FOR_SUBSETS:
            msg = (
                f"{self.name}: {len(refs_all)} references would need {2 ** len(refs_all) - 1} subset estimates; "
                f"pass at most {_MAX_REFS_FOR_SUBSETS} (the nearest or best-correlated) references"
            )
            raise ValueError(msg)
        subsets = [list(c) for k in range(1, len(refs_all) + 1) for c in combinations(refs_all, k)]
        estimates = [
            self._component(
                mi,
                mode=_REFERENCE_LEG,
                wide_all=wide_all,
                test=test,
                timebase=timebase,
                block=block,
                datum=datum,
                rows=rows,
                refs=refs,
                with_actual=False,
            )
            for refs in subsets
        ]

        def _rank(i: int) -> tuple[float, int, int]:
            sigma = estimates[i].decision_sigma
            return (sigma if np.isfinite(sigma) else np.inf, -len(subsets[i]), i)

        best = min(range(len(subsets)), key=_rank)
        estimates[best] = self._component(
            mi,
            mode=_REFERENCE_LEG,
            wide_all=wide_all,
            test=test,
            timebase=timebase,
            block=block,
            datum=datum,
            rows=rows,
            refs=subsets[best],
        )
        table = pd.DataFrame(
            {
                "refs": [";".join(refs) for refs in subsets],
                "n_refs": [len(refs) for refs in subsets],
                "n_used_timestamps": [int(est.used.sum()) for est in estimates],
                "uplift_frc": [est.uplift for est in estimates],
                "uplift_sigma_frc": [est.sigma_overall for est in estimates],
                "decision_sigma_frc": [est.decision_sigma for est in estimates],
                "chosen": [i == best for i in range(len(subsets))],
            }
        )
        return estimates[best], table

    def _labeled_rows(
        self,
        mi: SubjectRecords,
        *,
        wide: pd.DataFrame,
        test: str,
        used: npt.NDArray[np.bool_],
        rows: ToggleRowSets,
        label: npt.NDArray[np.float64],
    ) -> pd.DataFrame:
        """Return the test turbine's own records, tagged with the labels this estimate was built from.

        Labels are reindexed from the arrays the uplift and bootstrap used, not recomputed, so an
        aggregation of this frame lands on the same rows and bins the estimate did.
        """
        labeled = mi.records[mi.records[mi.turbine_col] == test].copy()

        def _on_test_rows(values: npt.NDArray[np.generic]) -> npt.NDArray[np.generic]:
            return pd.Series(values, index=wide.index).reindex(labeled.index).to_numpy()

        labeled["used"] = _on_test_rows(used)
        labeled["segment"] = _on_test_rows(
            np.where(rows.upgraded, _UPGRADED, np.where(rows.campaign_baseline, _BASELINE, _EXCLUDED))
        )

        # The bin label is the same bin power the uplift binned on, so a row
        # cannot sit in one bin here and another there. Outside the outer edges pd.cut gives NaN,
        # which is carried through as "this row belongs to no bin" rather than clipped to an edge.
        if "power" in self.conditions and np.isfinite(label).any():
            assert self._rated_power_kw is not None  # noqa: S101 - guaranteed by __post_init__
            bins = condition_bins("power", rated_power_kw=self._rated_power_kw)
            labeled["power_bin"] = _on_test_rows(np.asarray(pd.cut(label, bins=bins)))
        if self.power_bin_sets:
            labeled[label_column("power")] = _on_test_rows(label)
        return labeled

    def _cell_membership(
        self,
        *,
        label: npt.NDArray[np.float64],
        used: npt.NDArray[np.bool_],
    ) -> dict[str, npt.NDArray[np.bool_]]:
        """Which **used** records belong to each bootstrap cell: the headline, plus each power bin.

        Reuses :meth:`_conditional_frame`'s own label and edges, so a record's cell is fixed by the
        uplift computation and cannot move under resampling.
        """
        used_idx = np.flatnonzero(used)
        membership: dict[str, npt.NDArray[np.bool_]] = {_OVERALL: np.ones(len(used_idx), dtype=bool)}
        if not np.isfinite(label[used_idx]).any():
            return membership
        for condition, edges in self._bin_sets().items():
            assigned = pd.cut(label[used_idx], bins=edges)
            for category in assigned.categories:
                membership[_cell_key(condition, category)] = np.asarray(assigned == category)
        return membership

    def _bootstrap(
        self,
        *,
        index: pd.DatetimeIndex,
        test_pw: npt.NDArray[np.float64],
        ref_total: npt.NDArray[np.float64],
        used: npt.NDArray[np.bool_],
        upgraded: npt.NDArray[np.bool_],
        baseline: npt.NDArray[np.bool_],
        membership: dict[str, npt.NDArray[np.bool_]],
        timebase: pd.Timedelta,
        inflation: float = 1.0,
    ) -> BootstrapResult:
        """Run the circular block bootstrap over the used records of the campaign.

        The campaign span is taken from the on/off rows rather than from ``index``, so blocks tile
        the campaign itself even when the caller's window carries pre-campaign rows the estimate
        never used.
        """
        used_idx = np.flatnonzero(used)
        campaign = upgraded | baseline
        result = bootstrap_ratio_uplift(
            times=index[used_idx],
            test_power=test_pw[used_idx],
            ref_total=ref_total[used_idx],
            upgraded=upgraded[used_idx],
            baseline=baseline[used_idx],
            cell_membership=membership,
            campaign_start=index[campaign].min(),
            campaign_end=index[campaign].max(),
            timebase=timebase,
            block_hours=self.block_hours,
            n_resamples=self.n_resamples,
            seed=self.bootstrap_seed,
        )
        return inflate_bootstrap(result, inflation)

    def _conditional_frame(
        self,
        *,
        test_pw: npt.NDArray[np.float64],
        ref_total: npt.NDArray[np.float64],
        label: npt.NDArray[np.float64],
        baseline: npt.NDArray[np.bool_],
        upgraded: npt.NDArray[np.bool_],
        condition: str,
        bins: list[float],
    ) -> pd.DataFrame:
        """Per-power-bin uplift: ``rho_up(b) / rho_base(b) - 1``, on the ``bins`` of ``label``.

        Two decisions carry this, and both are needed:

        **The bin label is the bin power** (:meth:`_bin_power`): a row's own state cannot move it
        between bins, and it is on the test turbine's own kW scale.

        **The denominator is the per-bin** ``rho_base(b)``, not the global one: the test-to-reference
        ratio varies with power, and a global denominator would read that structure as uplift. The
        price is that the per-bin numbers no longer aggregate exactly to ``p50_overall``, which is
        deliberate and un-relevelled; the leg's ``sum_actual_<leg>`` / ``sum_counterfactual_<leg>``
        expose the gap.

        Sparse bins report NaN with ``n_records = 0`` rather than being imputed.
        """
        counterfactual = _per_bin_counterfactual(
            label=label, test_pw=test_pw, ref_total=ref_total, baseline=baseline, bins=bins
        )
        frame = energy_ratio_by_bin(label[upgraded], test_pw[upgraded], counterfactual[upgraded], bins=bins)
        frame.insert(0, "condition", condition)
        return frame

    def _bin_sets(self) -> dict[str, list[float]]:
        """Return the bin edges of every set of power bins the method reports, by condition name."""
        sets: dict[str, list[float]] = {}
        if "power" in self.conditions:
            assert self._rated_power_kw is not None  # noqa: S101 - guaranteed by measure
            sets["power"] = condition_bins("power", rated_power_kw=self._rated_power_kw)
        for set_name, edges in (self.power_bin_sets or {}).items():
            sets[f"power:{set_name}"] = [float(edge) for edge in edges]
        return sets

    def _check_pairing_gap(self, timebase: pd.Timedelta) -> None:
        gap = self.pairing_max_gap
        if gap is None:
            return
        if gap <= pd.Timedelta(0) or gap % timebase != pd.Timedelta(0):
            msg = (
                f"{self.name}: pairing_max_gap {gap} must be a positive whole multiple of the timebase "
                f"{timebase}; a shorter gap can never reach a row of the other segment."
            )
            raise MethodConfigurationError(msg)

    def _toggle_period(self, timebase: pd.Timedelta) -> pd.Timedelta:
        """Return ``toggle_period`` after checking it tiles the timebase grid."""
        block = self._cycle
        ratio = block / timebase
        if block <= pd.Timedelta(0) or ratio != round(ratio):
            msg = (
                f"{self.name}: toggle_period {block} must be a positive whole multiple of the timebase "
                f"{timebase}; a period that does not tile the timebase grid cannot hold whole records."
            )
            raise MethodConfigurationError(msg)
        return block

    def _toggle_datum(self, mi: SubjectRecords, index: pd.DatetimeIndex) -> pd.Timestamp:
        """Return ``toggle_datum`` after checking it is comparable with ``index`` and fits a ``ToggleSchedule``."""
        datum = pd.Timestamp(self._given_datum)
        if (datum.tz is None) != (index.tz is None):
            msg = f"{self.name}: toggle_datum {datum} and the data index must both be tz-aware or both naive"
            raise MethodConfigurationError(msg)
        timing = mi.timing
        if isinstance(timing, ToggleSchedule) and len(index):
            first = timing.start if timing.start is not None else index.min()
            if (pd.Timestamp(first) - datum) % self._cycle != pd.Timedelta(0):
                msg = (
                    f"{self.name}: the ToggleSchedule tiles its cycles from {first}, which is not on the "
                    f"toggle_datum {datum} grid of {self._cycle}"
                )
                raise MethodConfigurationError(msg)
        return datum

    def _bin_power(
        self,
        *,
        mode: str,
        test_pw: npt.NDArray[np.float64],
        ref_total: npt.NDArray[np.float64],
        baseline: npt.NDArray[np.bool_],
        upgraded: npt.NDArray[np.bool_],
        ids: npt.NDArray[np.int64] | None,
        rho_base: float,
        rho_up: float,
    ) -> npt.NDArray[np.float64]:
        """Per row, the power the bins and ``power_band`` read (``bin_power``); NaN where undefined."""
        if mode == _REFERENCE_LEG and self.bin_power != "cycle":
            scale = rho_base if self.bin_power == "baseline" else 0.5 * (rho_base + rho_up)
            return scale * ref_total
        if ids is None:
            return np.full(len(test_pw), np.nan)

        def _cycle_mean(mask: npt.NDArray[np.bool_]) -> npt.NDArray[np.float64]:
            n = pd.Series(mask.astype(float)).groupby(ids).sum()
            return _per_row(ids, _block_sum(ids, test_pw, mask) / n[n > 0])

        if self.bin_power == "baseline":
            return _cycle_mean(baseline)
        return 0.5 * (_cycle_mean(baseline) + _cycle_mean(upgraded))

    def _reference_total(
        self,
        *,
        mode: str,
        wide: pd.DataFrame,
        refs: list[str],
        test_pw: npt.NDArray[np.float64],
        used: npt.NDArray[np.bool_],
        ids: npt.NDArray[np.int64] | None,
    ) -> npt.NDArray[np.float64]:
        """Return the per-row reference power for ``mode``; NaN on rows no surviving block covers.

        The block leg gives every used row of a block the block's mean test power, so within a block
        the on/off ratio cancels the block's wind level whatever the on/off count mix (the block mean
        carries the uplift at ``n_on / n`` strength in both denominators, a second-order effect).
        """
        if mode == _REFERENCE_LEG:
            return wide[refs].sum(axis=1).to_numpy(dtype=float)
        if ids is None or not used.any():
            return np.full(len(wide), np.nan)
        block_test = _block_sum(ids, test_pw, used)
        n_used = pd.Series(used.astype(float)).groupby(ids).sum()
        return _per_row(ids, block_test / n_used.reindex(block_test.index))

    def _regression_total(
        self,
        mi: SubjectRecords,
        *,
        wide: pd.DataFrame,
        test_pw: npt.NDArray[np.float64],
        refs: list[str],
        used: npt.NDArray[np.bool_],
        rows: ToggleRowSets,
        ids: npt.NDArray[np.int64] | None,
    ) -> tuple[npt.NDArray[np.float64], float]:
        """Return the regression leg's per-row reference and its sigma inflation, from the references' usable records.

        A reference record is usable where it is valid for uplift, has finite power and is not left
        out; a record of it in the left-out cycle column makes its whole cycle unusable.
        """
        index = wide.index
        ref_ok = np.zeros((len(index), len(refs)), dtype=bool)
        for j, ref in enumerate(refs):
            ok = self._filtered_mask(mi, wide=wide, test=ref, refs=[]).to_numpy()
            ok = ok & ~self._excluded(mi, turbines=[ref], index=index).to_numpy()
            flagged = self._excluded(mi, turbines=[ref], index=index, cycle=True).to_numpy()
            if ids is not None and flagged.any():
                ok = ok & ~np.isin(ids, np.unique(ids[flagged]))
            ref_ok[:, j] = ok

        def _signal(covariate: str, column: str | None) -> npt.NDArray[np.float64] | None:
            if covariate not in self.regression_covariates:
                return None
            if column is None or column not in mi.records.columns:
                msg = f"{self.name}: regression covariate {covariate!r} needs the column {column!r} in the records"
                raise MethodConfigurationError(msg)
            signal = _wide_column(mi.records, turbine_col=mi.turbine_col, value_col=column)
            return reference_frame(signal, index=index, refs=refs)

        rated = self._rated_power_kw
        fitted = regression_reference_total(
            test_pw=test_pw,
            baseline=used & rows.campaign_baseline,
            upgraded=used & rows.upgraded,
            ids=ids,
            ref_power=reference_frame(wide, index=index, refs=refs),
            ref_ok=ref_ok,
            regime_edges_kw=[] if rated is None else [edge * rated for edge in self.regression_regimes],
            ridge=self.regression_ridge,
            ref_wind_speed=_signal("wind_speed", self._schema.wind_speed),
            ref_direction=_signal("direction", self._schema.nacelle_position),
        )
        return fitted.total, fitted.sigma_inflation

    def _selection(
        self,
        mi: SubjectRecords,
        *,
        wide: pd.DataFrame,
        test: str,
        refs: list[str],
        rows: ToggleRowSets,
        ids: npt.NDArray[np.int64] | None = None,
        both_states: bool = True,
    ) -> _Selection:
        """Return the used-row mask after each selection stage, each a bool Series on ``wide.index``.

        ``ids`` are the toggle-cycle ids (``None`` when there are no campaign rows to tile). The
        ``block`` stage drops every row of a block that holds a record marked in the left-out cycle
        column on any of the turbines or, when ``both_states``, that lacks either state.
        """
        turbines = [test, *refs]
        filtered = self._filtered_mask(mi, wide=wide, test=test, refs=refs)
        not_excluded = filtered & ~self._excluded(mi, turbines=turbines, index=wide.index)
        in_segment = rows.campaign_baseline | rows.upgraded
        kept = not_excluded.to_numpy()
        if self.pairing_max_gap is not None:
            paired = pair_within(
                wide.index,
                baseline=kept & rows.campaign_baseline,
                upgraded=kept & rows.upgraded,
                max_gap=self.pairing_max_gap,
            )
            kept = kept & (~in_segment | paired.baseline | paired.upgraded)
        paired_series = pd.Series(kept, index=wide.index)
        cycle_flag = self._excluded(mi, turbines=turbines, index=wide.index, cycle=True).to_numpy()
        if cycle_flag.any():
            if ids is None:
                msg = (
                    f"{self.name}: the left-out cycle column {self._left_out_cycle_column!r} marks records but "
                    f"there is no campaign row to tile into cycles."
                )
                raise ValueError(msg)
            kept = kept & ~np.isin(ids, np.unique(ids[cycle_flag]))
        if ids is not None and both_states:
            both = blocks_with_both_states(ids, baseline=kept & rows.campaign_baseline, upgraded=kept & rows.upgraded)
            kept = kept & (~in_segment | both)
        return _Selection(
            filtered=filtered,
            not_excluded=not_excluded,
            paired=paired_series,
            blocked=pd.Series(kept, index=wide.index),
        )

    def _selection_accounting(
        self, selection: _Selection, *, rows: ToggleRowSets, power_band: npt.NDArray[np.bool_] | None = None
    ) -> pd.DataFrame:
        """Rows kept per segment after each stage.

        ``kept_fraction`` is relative to the segment's rows; ``stage_kept_fraction`` to the previous
        stage, so it isolates which stage discriminates between segments.
        """
        stages_masks = (
            ("segment", None),
            ("filters", selection.filtered),
            ("left_out", selection.not_excluded),
            ("pairing", selection.paired),
            ("block", selection.blocked),
            *(() if power_band is None else (("power_band", pd.Series(power_band, index=selection.blocked.index)),)),
        )
        records = []
        for segment, in_segment in ((_BASELINE, rows.campaign_baseline), (_UPGRADED, rows.upgraded)):
            n_segment = int(in_segment.sum())
            previous = n_segment
            for stage, mask in stages_masks:
                n_kept = n_segment if mask is None else int((mask.to_numpy() & in_segment).sum())
                records.append(
                    {
                        "stage": stage,
                        "segment": segment,
                        "n_kept": n_kept,
                        "kept_fraction": n_kept / n_segment if n_segment else np.nan,
                        "stage_kept_fraction": n_kept / previous if previous else np.nan,
                    }
                )
                previous = n_kept
        return pd.DataFrame(records)

    def _filtered_mask(self, mi: SubjectRecords, *, wide: pd.DataFrame, test: str, refs: list[str]) -> pd.Series:
        """Timestamps at which the test turbine and every reference have finite power and a record valid for uplift.

        Returns a bool Series on ``wide.index``.
        """
        keep = pd.Series(data=True, index=wide.index, dtype=bool)
        for turbine in (test, *refs):
            rows = mi.records[mi.records[mi.turbine_col] == turbine]
            valid = rows[VALID_UPLIFT_COL].astype(bool)
            keep &= valid[~valid.index.duplicated()].reindex(wide.index, fill_value=False)
            keep &= wide[turbine].notna()
        return keep

    def _excluded(
        self, mi: SubjectRecords, *, turbines: list[str], index: pd.DatetimeIndex, cycle: bool = False
    ) -> pd.Series:
        """Boolean mask on *index*: timestamps at which any of ``turbines`` has a record left out.

        Reads the left-out column (the left-out cycle column when ``cycle``) of each listed turbine's
        rows (the test turbine and the references
        the mode uses), so a marked reference row counts the way a reference outage does. No column
        given or present: nothing is left out. A timestamp a turbine lacks is not left out. NaN raises.
        """
        col = self._left_out_cycle_column if cycle else self._left_out_column
        excluded = pd.Series(data=False, index=index, dtype=bool)
        if not col or col not in mi.records.columns:
            return excluded
        for turbine in turbines:
            flags = mi.records.loc[mi.records[mi.turbine_col] == turbine, col]
            if flags.isna().any():
                msg = (
                    f"the left-out column {col!r} has {int(flags.isna().sum())} NaN value(s) for turbine "
                    f"{turbine!r}; it must be boolean with no missing values (fill unknown rows with False explicitly)"
                )
                raise ValueError(msg)
            excluded |= flags.astype(bool).reindex(index, fill_value=False)
        return excluded

    def _write_outputs(
        self,
        mi: SubjectRecords,
        *,
        wide: pd.DataFrame,
        stats: pd.DataFrame,
        est: _Estimate,
        components: dict[str, _Estimate],
        timebase: pd.Timedelta,
        rows: ToggleRowSets,
        subsets: pd.DataFrame | None = None,
        n_refs_available: int | None = None,
    ) -> None:
        """Write the data-stats, results, per-bin, uncertainty, selection and reference-subsets CSVs and the plots."""
        upgrade_start = toggle_upgrade_start(mi.timing, wide.index)
        last_dt = wide.index.max()
        run_name = f"toggle_energy_ratio_{mi.subject}_{upgrade_start:%Y%m%d}_{last_dt:%Y%m%d}"
        out_root = (
            Path(self.out_dir) if self.out_dir is not None else Path(tempfile.mkdtemp(prefix="toggle_energy_ratio_"))
        )
        run_dir = out_root / run_name
        run_dir.mkdir(parents=True, exist_ok=True)
        ts = pd.Timestamp.now("UTC").strftime("%Y%m%d_%H%M%S")

        stats.to_csv(run_dir / f"data_stats_{ts}.csv", index=False)

        used_base = int(stats.loc[stats["segment"] == "baseline", "n_used_timestamps"].iloc[0])
        used_up = int(stats.loc[stats["segment"] == "upgraded", "n_used_timestamps"].iloc[0])
        results = pd.DataFrame(
            [
                {
                    "test_wtg": mi.subject,
                    "mode": "toggle",
                    "n_turbines": wide.shape[1],
                    "n_refs": len(est.refs),
                    "n_refs_available": len(est.refs) if n_refs_available is None else n_refs_available,
                    "refs_used": ";".join(est.refs),
                    "uplift_frc": est.uplift,
                    "uplift_sigma_frc": est.sigma_overall,
                    **{f"ratio_baseline_{mode}": component.rho_base for mode, component in components.items()},
                    **{f"ratio_upgraded_{mode}": component.rho_up for mode, component in components.items()},
                    f"weight_{_REFERENCE_LEG}": _overall_weight(est, components),
                    **{f"uplift_frc_{mode}": component.uplift for mode, component in components.items()},
                    **{f"uplift_sigma_frc_{mode}": component.sigma_overall for mode, component in components.items()},
                    **{f"decision_sigma_frc_{mode}": c.decision_sigma for mode, c in components.items()},
                    "block_hours": self.block_hours,
                    "n_resamples": self.n_resamples,
                    "n_used_timestamps_baseline": used_base,
                    "n_used_timestamps_upgraded": used_up,
                    "time_calculated": pd.Timestamp.now("UTC"),
                }
            ]
        )
        results.to_csv(run_dir / f"results_{ts}.csv", index=False)

        if est.per_bin is not None:
            est.per_bin.to_csv(run_dir / f"by_power_bin_{ts}.csv", index=False)
        est.diagnostics.to_csv(run_dir / f"uncertainty_{ts}.csv", index=False)
        if subsets is not None:
            subsets.to_csv(run_dir / f"reference_subsets_{ts}.csv", index=False)
        # Every leg's row selection, so the blend's two selections can be told apart.
        pd.concat(
            [component.accounting.assign(component=mode) for mode, component in components.items()], ignore_index=True
        ).to_csv(run_dir / f"selection_{ts}.csv", index=False)

        if self.save_plots:
            # Scatter and ratio plots of one leg's own rows against its own reference.
            shown = components[_REFERENCE_LEG if _REFERENCE_LEG in components else _BLOCK_LEG]
            _save_plots(
                run_dir / "plots",
                wide=wide,
                mi=mi,
                test=mi.subject,
                used=shown.used,
                ref_total=shown.ref_total,
                reference_mode=shown.mode,
                timebase=timebase,
                active_power_col=self._schema.active_power,
            )
            if est.per_bin is not None:
                _save_per_bin_plot(
                    run_dir / "plots" / stages.UPLIFT_DISTRIBUTIONS / f"{mi.subject}_per_bin_uplift.png",
                    per_bin=est.per_bin,
                    test=mi.subject,
                    active_power_col=self._schema.active_power,
                )
            _save_pairing_gap_plot(
                run_dir / "plots" / stages.VALID_RECORDS / f"{mi.subject}_pairing_gap.png",
                index=wide.index,
                selection=est.selection,
                rows=rows,
                timebase=timebase,
                max_gap=self.pairing_max_gap,
                test=mi.subject,
            )
            reference_leg = components.get(_REFERENCE_LEG)
            self._write_shared_diagnostics(
                mi,
                run_dir=run_dir,
                wide=wide,
                used=est.used,
                reference_used=None if reference_leg is None else reference_leg.used,
                timebase=timebase,
                turbines=[mi.subject, *est.refs],
            )

    def _write_shared_diagnostics(
        self,
        mi: SubjectRecords,
        *,
        run_dir: Path,
        wide: pd.DataFrame,
        used: np.ndarray,
        reference_used: np.ndarray | None,
        timebase: pd.Timedelta,
        turbines: list[str],
    ) -> None:
        """Emit the shared cross-method diagnostics (coverage/curves/histograms) and the run config.

        ``used`` is the blend's rows (either leg's), the test turbine's view. The references are drawn
        from ``reference_used``, the reference leg's own rows: the block leg reads no reference, so its
        rows say nothing about a reference's data. Only the chosen subset (``turbines`` past the test
        turbine) is drawn.
        """
        # ``wide`` (a pivot) drops all-NaN timestamps, so align the masks to the full unique index
        # the DiagnosticContext uses (timestamps absent from ``wide`` are simply not used).
        index = pd.DatetimeIndex(pd.unique(mi.records.index)).sort_values()

        def _aligned(mask: np.ndarray) -> npt.NDArray[np.bool_]:
            return pd.Series(mask, index=wide.index).reindex(index, fill_value=False).to_numpy(dtype=bool)

        treated = resolve_toggle(mi.timing, index).upgraded.astype(bool)
        ctx = DiagnosticContext(
            run_dir=run_dir,
            test_wtg=mi.subject,
            turbine_col=mi.turbine_col,
            columns=self._schema,
            scada_df=mi.records,
            treated_ts=treated,
            used_ts=_aligned(used),
            reference_used_ts=None if reference_used is None else _aligned(reference_used),
            power_references=turbines[1:],
            timebase=timebase,
            mode="toggle",
            era5_df=None,
            # the records left out alone, so the plots show what they removed that downtime did not
            excluded_ts=self._excluded(mi, turbines=turbines, index=index).to_numpy(),
            excluded_column=self._left_out_column,
        )
        write_common_diagnostics(ctx)
        params = {
            "active_power_col": self._schema.active_power,
            "availability_col": self._schema.availability,
            "pairing_max_gap": None if self.pairing_max_gap is None else str(self.pairing_max_gap),
            "toggle_period": str(self._cycle),
            "toggle_datum": str(self._given_datum),
            "bin_power": self.bin_power,
            "power_band": None if self.power_band is None else list(self.power_band),
            **({"left_out_cycle_col": self._left_out_cycle_column} if self._left_out_cycle_column else {}),
            **(
                {"power_bin_sets": {k: [float(e) for e in v] for k, v in self.power_bin_sets.items()}}
                if self.power_bin_sets
                else {}
            ),
        }
        write_run_config(ctx, method_name=self.name, method_params=params)


def _per_bin_counterfactual(
    *,
    label: npt.NDArray[np.float64],
    test_pw: npt.NDArray[np.float64],
    ref_total: npt.NDArray[np.float64],
    baseline: npt.NDArray[np.bool_],
    bins: list[float],
) -> npt.NDArray[np.float64]:
    """Each row's counterfactual test power: its own bin's baseline ratio times its reference total.

    ``rho_base(b)`` is measured over the baseline rows of bin ``b``; every row (of either segment) then
    takes the ``rho_base`` of the bin its ``label`` falls in. Rows in a bin with no baseline rows get
    NaN, which is what makes an uncovered bin report NaN rather than an imputed value.
    """
    assigned = pd.cut(label, bins=bins)
    rho_by_bin = {
        category: _rho(test_pw, ref_total, baseline & np.asarray(assigned == category))
        for category in assigned.categories
    }
    rho_row = np.asarray(pd.Series(assigned).map(rho_by_bin).astype(float))
    return rho_row * ref_total


def _cell_key(condition: str, condition_bin: object) -> str:
    """Cell name of one bin: the bin's own name for the ``power`` condition, prefixed for a named bin set."""
    return str(condition_bin) if condition == "power" else f"{condition}{_SET_SEP}{condition_bin}"


def _cell_condition(cell: str) -> tuple[str, str]:
    """Return the ``(condition, condition_bin)`` a cell name stands for."""
    if cell == _OVERALL:
        return _OVERALL, _OVERALL
    condition, sep, condition_bin = cell.rpartition(_SET_SEP)
    return (condition, condition_bin) if sep else ("power", cell)


def _resample_frames(est: _Estimate) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the estimate's resampled uplifts, then its cycle-swapped draws: a row per draw, a column per cell."""

    def _frame(resamples: Mapping[str, npt.NDArray[np.float64]] | None) -> pd.DataFrame:
        cells = list(resamples or {})
        frame = pd.DataFrame({i: pd.Series((resamples or {})[cell]) for i, cell in enumerate(cells)})
        if cells:
            frame.columns = pd.MultiIndex.from_tuples(
                [_cell_condition(cell) for cell in cells], names=["condition", "condition_bin"]
            )
        return frame.rename_axis(index="draw")

    if est.resamples is not None:
        return _frame(est.resamples), _frame(est.cycle_swapped)
    return _frame(est.boot.resamples if est.boot is not None else None), _frame(est.cycle_swapped)


def _blended_resamples(
    blended_cells: Mapping[str, CombinedEstimate],
    draws_a: Mapping[str, npt.NDArray[np.float64]] | None,
    draws_b: Mapping[str, npt.NDArray[np.float64]] | None,
) -> dict[str, npt.NDArray[np.float64]]:
    """Per cell, the two legs' draw-paired resamples blended at the cell's weight."""
    out = {}
    for cell, blend in blended_cells.items():
        ra = (draws_a or {}).get(cell, np.array([]))
        rb = (draws_b or {}).get(cell, np.array([]))
        weight = blend.weight_a
        if weight == 1.0:
            out[cell] = ra
        elif weight == 0.0:
            out[cell] = rb
        elif np.isfinite(weight) and len(ra) == len(rb):
            out[cell] = weight * ra + (1.0 - weight) * rb
        else:
            out[cell] = np.array([])
    return out


def _combine(
    a: _Estimate, b: _Estimate, *, upgraded: npt.NDArray[np.bool_], bin_sets: Mapping[str, list[float]]
) -> _Estimate:
    """Blend the two legs' estimates by minimum-variance weights, headline and per bin.

    The weights (and the correlation they need) come from the two legs' label-permuted bootstraps,
    cell by cell; the blend's sigma comes from the actual ones.

    The blend's used rows are the union of the components' (a row contributed to at least one
    estimate); its bin label is ``a``'s where ``a`` used the row and ``b``'s otherwise, so the two
    components' bins, which share edges, are merged by name, and each bin's ``n_records`` counts
    the used ``upgraded`` rows that merged label puts in it (what ``labeled_rows`` reproduces). Each
    bin also carries both legs' energy sums and its weight on ``a``, so its blend is re-derivable.
    Row-selection accounting, ``rho`` and the reference-side diagnostics are ``a``'s (the reference
    leg); ``b``'s selection is written to the selection CSV. The diagnostics carry both legs' rows and
    a ``combined`` row per cell with the blend's sigma, the weight on ``a`` and the correlation it used.
    """
    if a.boot is not None and b.boot is not None and a.boot.n_blocks != b.boot.n_blocks:
        # Both bootstraps come from the same method instance (same span, timebase, block length,
        # resample count and seed), so their draws pair up; a block-count mismatch means they do not.
        msg = f"component bootstraps drew different block counts ({a.boot.n_blocks} vs {b.boot.n_blocks})"
        raise ValueError(msg)

    def _resamples(boot: BootstrapResult | None, cell: str) -> npt.NDArray[np.float64]:
        return boot.resamples.get(cell, np.array([])) if boot is not None else np.array([])

    def _cell(cell: str, est_a: float, sig_a: float, est_b: float, sig_b: float) -> CombinedEstimate:
        weighting = (
            _cell_sigma(a.decision_boot, cell),
            _cell_sigma(b.decision_boot, cell),
            _resamples(a.decision_boot, cell),
            _resamples(b.decision_boot, cell),
        )
        return combine_estimates(
            (est_a, sig_a, _resamples(a.boot, cell)), (est_b, sig_b, _resamples(b.boot, cell)), weighting=weighting
        )

    overall = _cell(_OVERALL, a.uplift, a.sigma_overall, b.uplift, b.sigma_overall)
    blended_cells = {_OVERALL: overall}

    used = a.used | b.used
    label = np.where(a.used, a.label, b.label)
    per_bin = None
    if a.per_bin is not None and b.per_bin is not None and bin_sets:
        records = []
        for condition, edges in bin_sets.items():
            fa = a.per_bin[a.per_bin["condition"] == condition]
            fb = b.per_bin[b.per_bin["condition"] == condition]
            fa = fa.set_index(fa["condition_bin"].astype(str))
            fb = fb.set_index(fb["condition_bin"].astype(str))
            upgraded_bin = pd.Series(pd.cut(label[used & upgraded], bins=edges).astype(str))
            for interval in fa.index:
                ra, rb = fa.loc[interval], fb.loc[interval]
                cell = _cell_key(condition, interval)
                blend = _cell(cell, ra["p50_uplift"], ra["sigma_uplift"], rb["p50_uplift"], rb["sigma_uplift"])
                blended_cells[cell] = blend
                records.append(
                    {
                        "condition": ra["condition"],
                        "condition_bin": ra["condition_bin"],
                        "p50_uplift": blend.estimate,
                        "n_records": int((upgraded_bin == interval).sum()),
                        **{f"{col}_{a.mode}": ra[f"{col}_{a.mode}"] for col in ("sum_actual", "sum_counterfactual")},
                        **{f"{col}_{b.mode}": rb[f"{col}_{b.mode}"] for col in ("sum_actual", "sum_counterfactual")},
                        f"weight_{a.mode}": blend.weight_a,
                        "sigma_uplift": blend.sigma,
                    }
                )
        per_bin = pd.DataFrame(records)

    combined_rows = pd.DataFrame(
        [
            {
                "component": _COMBINED,
                "condition": _cell_condition(cell)[0],
                "condition_bin": _cell_condition(cell)[1],
                "uplift": blend.estimate,
                "sigma": blend.sigma,
                f"weight_{a.mode}": blend.weight_a,
                "correlation": blend.correlation,
                f"decision_sigma_{a.mode}": _cell_sigma(a.decision_boot, cell),
                f"decision_sigma_{b.mode}": _cell_sigma(b.decision_boot, cell),
            }
            for cell, blend in blended_cells.items()
        ]
    )
    diagnostics = pd.concat([a.diagnostics, b.diagnostics, combined_rows], ignore_index=True)

    return _Estimate(
        mode=_COMBINED,
        refs=a.refs,
        selection=a.selection,
        used=used,
        ref_total=a.ref_total,
        label=label,
        rho_base=a.rho_base,
        rho_up=a.rho_up,
        uplift=overall.estimate,
        sigma_overall=overall.sigma,
        per_bin=per_bin,
        boot=None,
        accounting=a.accounting,
        diagnostics=diagnostics,
        resamples=_blended_resamples(blended_cells, _draws_of(a.boot), _draws_of(b.boot)),
        cycle_swapped=None
        if a.cycle_swapped is None and b.cycle_swapped is None
        else _blended_resamples(blended_cells, a.cycle_swapped, b.cycle_swapped),
    )


def _draws_of(boot: BootstrapResult | None) -> Mapping[str, npt.NDArray[np.float64]] | None:
    return None if boot is None else boot.resamples


def _cell_sigma(boot: BootstrapResult | None, cell: str) -> float:
    """Return one cell's 1-sigma, or NaN when the bootstrap did not run or never saw that cell."""
    if boot is None or cell not in boot.cells:
        return float("nan")
    return boot.cells[cell].sigma


def _harness_diagnostics(diagnostics: pd.DataFrame) -> pd.DataFrame:
    """One row per ``(condition, condition_bin)``, each leg's columns suffixed ``_<component>``."""
    keys = ["condition", "condition_bin"]
    values = [c for c in diagnostics.columns if c not in (*keys, "component")]
    wide = diagnostics.pivot(index=keys, columns="component", values=values).dropna(axis=1, how="all")  # noqa: PD010 - unique keys, nothing to aggregate
    wide.columns = [f"{value}_{component}" for value, component in wide.columns]
    return wide.reset_index()


def _uncertainty_diagnostics(
    boot: BootstrapResult | None,
    *,
    membership: dict[str, npt.NDArray[np.bool_]],
    upgraded: npt.NDArray[np.bool_],
    baseline: npt.NDArray[np.bool_],
    used: npt.NDArray[np.bool_],
    uplift_by_cell: Mapping[str, float] | None = None,
) -> pd.DataFrame:
    """Per-cell account of the estimate and how its uncertainty was reached, keyed by ``(condition, condition_bin)``.

    Carried through the harness seam uninterpreted, so an uncertainty model can be developed against
    a saved sweep rather than by re-running one. Emitted even when the bootstrap did not run: the
    counts are what explain why. Both counts are reported because a cell fails when either side of
    its ratio runs out, and a single total would hide which.
    """
    used_idx = np.flatnonzero(used)
    up_used = upgraded[used_idx]
    base_used = baseline[used_idx]
    nan = float("nan")
    rows = []
    for cell, member in membership.items():
        cell_boot = boot.cells[cell] if boot is not None and cell in boot.cells else None
        rows.append(
            {
                "condition": _cell_condition(cell)[0],
                "condition_bin": _cell_condition(cell)[1],
                "uplift": uplift_by_cell.get(cell, nan) if uplift_by_cell is not None else nan,
                "n_upgraded_records": int((member & up_used).sum()),
                "n_baseline_records": int((member & base_used).sum()),
                "n_blocks": boot.n_blocks if boot is not None else 0,
                "sigma": cell_boot.sigma if cell_boot is not None else nan,
                # Both components, not just the reported max: a blend rule can then be re-judged from
                # a saved sweep rather than by re-running one.
                "sigma_bootstrap": cell_boot.sigma_bootstrap if cell_boot is not None else nan,
                "sigma_fallback": cell_boot.sigma_fallback if cell_boot is not None else nan,
                "sigma_robust": cell_boot.sigma_robust if cell_boot is not None else nan,
                "frac_resamples_finite": cell_boot.frac_resamples_finite if cell_boot is not None else nan,
            }
        )
    return pd.DataFrame(rows)


def _rho(test_pw: npt.NDArray[np.float64], ref_total: npt.NDArray[np.float64], mask: npt.NDArray[np.bool_]) -> float:
    """Test-to-reference ratio over ``mask``: sum(test) / sum(ref_total). NaN if degenerate."""
    if not mask.any():
        return float("nan")
    denom = ref_total[mask].sum()
    if denom == 0:
        return float("nan")
    return float(test_pw[mask].sum() / denom)


def _overall_weight(est: _Estimate, components: dict[str, _Estimate]) -> float:
    """Return the headline blend's weight on the reference leg: 1 with that leg alone, 0 without it."""
    if _REFERENCE_LEG not in components:
        return 0.0
    if _BLOCK_LEG not in components:
        return 1.0
    d = est.diagnostics
    row = d[(d["component"] == _COMBINED) & (d["condition_bin"] == _OVERALL)]
    return float(row[f"weight_{_REFERENCE_LEG}"].iloc[0]) if len(row) else float("nan")


def _segment_stats(
    mi: SubjectRecords,
    *,
    wide: pd.DataFrame,
    used: npt.NDArray[np.bool_],
    toggle_rows: ToggleRowSets,
    ref_total: npt.NDArray[np.float64],
    timebase: pd.Timedelta,
    active_power_col: str,
) -> pd.DataFrame:
    """Build the per-segment (all/baseline/upgraded) diagnostics table."""
    test = mi.subject
    test_pw = wide[test].to_numpy(dtype=float)
    n_turbines = wide.shape[1]
    timebase_hours = timebase / pd.Timedelta(hours=1)

    row_rows = resolve_toggle(mi.timing, mi.records.index)
    row_power = mi.records[active_power_col].to_numpy(dtype=float)
    # Only the turbines the estimate used (the test and its chosen references) count as rows.
    in_wide = mi.records[mi.turbine_col].isin(wide.columns).to_numpy()

    ts_baseline = toggle_rows.campaign_baseline
    row_baseline = row_rows.campaign_baseline & in_wide
    ts_masks = {"all": np.ones(len(wide), dtype=bool), "baseline": ts_baseline, "upgraded": toggle_rows.upgraded}
    row_masks = {"all": in_wide, "baseline": row_baseline, "upgraded": row_rows.upgraded & in_wide}

    rows = []
    for segment in _SEGMENTS:
        ts_mask = ts_masks[segment]
        row_mask = row_masks[segment]
        seg_ts = wide.index[ts_mask]
        seg_used = used & ts_mask
        n_used = int(seg_used.sum())

        if len(seg_ts):
            first, last = seg_ts.min(), seg_ts.max()
            expected_ts = round((last - first) / timebase) + 1
        else:
            first = last = pd.NaT
            expected_ts = 0
        expected_rows = n_turbines * expected_ts

        n_rows = int(row_mask.sum())
        n_power_finite = int(np.isfinite(row_power[row_mask]).sum())

        used_test = test_pw[seg_used]
        used_ref = ref_total[seg_used]
        rows.append(
            {
                "segment": segment,
                "first_timestamp": first,
                "last_timestamp": last,
                "n_turbines": n_turbines,
                "expected_timestamps": expected_ts,
                "n_rows": n_rows,
                "expected_rows": expected_rows,
                "rows_data_coverage": n_rows / expected_rows if expected_rows else np.nan,
                "n_power_finite_rows": n_power_finite,
                "power_finite_coverage": n_power_finite / expected_rows if expected_rows else np.nan,
                "n_used_timestamps": n_used,
                "used_data_coverage": n_used / expected_ts if expected_ts else np.nan,
                "used_test_mean_power_kw": float(used_test.mean()) if n_used else np.nan,
                "used_test_mwh": float(used_test.sum()) * timebase_hours / 1000.0 if n_used else np.nan,
                "used_ref_total_mean_power_kw": float(used_ref.mean()) if n_used else np.nan,
                "used_ref_total_mwh": float(used_ref.sum()) * timebase_hours / 1000.0 if n_used else np.nan,
            }
        )
    return pd.DataFrame(rows)


def _daily_segment_ratio(
    index: pd.DatetimeIndex,
    test_pw: npt.NDArray[np.float64],
    ref_total: npt.NDArray[np.float64],
    seg_mask: npt.NDArray[np.bool_],
) -> pd.Series:
    """Daily sum-based test/reference ratio (Sum test / Sum ref) over ``seg_mask`` rows; NaN on empty days.

    This matches the method's own ``rho`` definition (a ratio of sums, not a mean of per-timestamp
    ratios), so the daily series fluctuates around the scalar ``rho`` the estimate uses instead of
    blowing up on low-wind timestamps.
    """
    test = pd.Series(np.where(seg_mask, test_pw, np.nan), index=index)
    ref = pd.Series(np.where(seg_mask, ref_total, np.nan), index=index)
    return test.resample("1D").sum(min_count=1) / ref.resample("1D").sum(min_count=1)


def _expected_per_day(index: pd.DatetimeIndex, timebase: pd.Timedelta) -> pd.Series:
    """Daily count of timestamps the analysis timebase grid expects between the data's first and last."""
    grid = pd.date_range(index.min(), index.max(), freq=timebase)
    return pd.Series(1.0, index=grid).resample("1D").sum()


def _daily_segment_coverage(
    index: pd.DatetimeIndex,
    used: npt.NDArray[np.bool_],
    seg_mask: npt.NDArray[np.bool_],
    expected_per_day: pd.Series,
) -> pd.Series:
    """Daily used-data coverage in [0, 1], as a fraction of the day's expected timestamps.

    Numerator: complete-case timestamps (test and every reference finite) assigned to this segment
    each day. Denominator: the day's expected timestamp count on the analysis timebase grid, which
    is shared across segments. So the two segments' coverages sum to the day's overall complete-case
    coverage, and under toggle each segment is capped near the duty cycle (~50%) of slots it can ever
    occupy. NaN on days the grid does not reach.
    """
    used_seg = pd.Series((used & seg_mask).astype(float), index=index)
    daily_used = used_seg.resample("1D").sum()
    return daily_used / expected_per_day.reindex(daily_used.index)


def _save_plots(
    plots_dir: Path,
    *,
    wide: pd.DataFrame,
    mi: SubjectRecords,
    test: str,
    used: np.ndarray,
    ref_total: npt.NDArray[np.float64],
    reference_mode: str,
    timebase: pd.Timedelta,
    active_power_col: str,
) -> None:
    """Write the scatter, ratio-timeseries and used-coverage-timeseries diagnostic plots (by stage).

    ``used`` is the method's real downtime-filtered mask (test + every reference passing the
    availability/finite filter), so the scatter shows only the rows the estimate actually uses.
    The baseline is the strict campaign off-blocks the estimate used, so the plots never disagree
    with the headline.
    """
    toggle_rows = resolve_toggle(mi.timing, wide.index)
    baseline_mask = toggle_rows.campaign_baseline
    test_pw = wide[test].to_numpy(dtype=float)
    ref_label = f"{reference_mode} reference {active_power_col}"
    upgrade_start = toggle_upgrade_start(mi.timing, wide.index)
    segments = (
        ("baseline", used & baseline_mask, "C0"),
        ("upgraded", used & toggle_rows.upgraded, "C1"),
    )

    # 1) scatter of test vs reference-total power, baseline/upgraded coloured, with rho slopes.
    fig, ax = plt.subplots(figsize=(7, 7))
    for label, seg, color in segments:
        ax.scatter(ref_total[seg], test_pw[seg], s=8, alpha=0.4, color=color, label=label)
        rho = _rho(test_pw, ref_total, seg)
        if np.isfinite(rho) and seg.any():
            x_max = float(np.nanmax(ref_total[seg]))
            ax.plot([0, x_max], [0, rho * x_max], color=color, linewidth=1.5)
    ax.set_xlabel(f"{ref_label} [kW]")
    ax.set_ylabel(f"{active_power_col} @ {test} [kW]")
    ax.set_title(f"{test}: test vs reference-total power")
    ax.grid(visible=True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    _save(fig, plots_dir / stages.RELATE_REFERENCES / f"{test}_scatter.png")

    # 2) daily sum-based test/ref ratio, one series per segment, with each segment's scalar rho overlaid.
    fig, ax = plt.subplots(figsize=(10, 5))
    for label, seg, color in segments:
        daily = _daily_segment_ratio(wide.index, test_pw, ref_total, seg)
        ax.plot(daily.index.to_numpy(), daily.to_numpy(), marker=".", linewidth=0.8, color=color, label=label)
        rho = _rho(test_pw, ref_total, seg)
        span = wide.index[seg]
        if np.isfinite(rho) and len(span):
            ax.hlines(rho, span.min(), span.max(), color=color, linestyle="--", linewidth=1.5)
    ax.axvline(upgrade_start, color="k", linestyle="--", label="upgrade start")
    ax.set_xlabel("date")
    ax.set_ylabel("test / reference-total ratio")
    ax.set_title(f"{test}: daily test/reference ratio (dashed = rho used by estimate)")
    ax.grid(visible=True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    _save(fig, plots_dir / stages.UPLIFT / f"{test}_ratio_timeseries.png")

    # 3) daily used-data coverage as a fraction of the day's expected timestamps, one series per
    # segment, so each segment is seen to receive its share (under toggle, ~50% each post-upgrade).
    expected_per_day = _expected_per_day(wide.index, timebase)
    fig, ax = plt.subplots(figsize=(10, 5))
    for label, _seg, color in segments:
        seg_mask = baseline_mask if label == "baseline" else toggle_rows.upgraded
        daily = _daily_segment_coverage(wide.index, used, seg_mask, expected_per_day)
        ax.plot(daily.index.to_numpy(), daily.to_numpy(), marker=".", linewidth=0.8, color=color, label=label)
    ax.axvline(upgrade_start, color="k", linestyle="--", label="upgrade start")
    ax.set_ylim(0.0, 1.0)
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0))
    ax.set_xlabel("date")
    ax.set_ylabel("used-data coverage")
    ax.set_title(f"{test}: daily used-data coverage (complete-case, % of expected timestamps)")
    ax.grid(visible=True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    _save(fig, plots_dir / stages.VALID_RECORDS / f"{test}_coverage_timeseries.png")


def _save_pairing_gap_plot(
    path: Path,
    *,
    index: pd.DatetimeIndex,
    selection: _Selection,
    rows: ToggleRowSets,
    timebase: pd.Timedelta,
    max_gap: pd.Timedelta | None,
    test: str,
) -> None:
    """Histogram each used row's gap to the nearest used row of the other segment, before and after pairing.

    Gaps beyond the plotted range are piled into the last bin.
    """
    step_min = timebase.total_seconds() / 60.0
    cap_steps = max(24, 3 * round(max_gap / timebase)) if max_gap is not None else 24
    edges = (np.arange(cap_steps + 2) - 0.5) * step_min
    hours_per_row = timebase / pd.Timedelta(hours=1)

    fig, ax = plt.subplots(figsize=(9, 5))
    text = []
    drawn = [("before pairing" if max_gap is not None else "used rows", selection.not_excluded, "C0")]
    if max_gap is not None:
        drawn.append(("after pairing", selection.paired, "C1"))
    for label, mask, color in drawn:
        kept = mask.to_numpy()
        gap_min = (
            gap_to_other_segment(index, baseline=kept & rows.campaign_baseline, upgraded=kept & rows.upgraded) / 60.0
        )
        gap_min = gap_min[~np.isnan(gap_min)]
        ax.hist(
            np.minimum(gap_min, cap_steps * step_min),
            bins=edges,
            histtype="stepfilled",
            alpha=0.45,
            color=color,
            label=label,
        )
        n_base = int((kept & rows.campaign_baseline).sum())
        n_up = int((kept & rows.upgraded).sum())
        text.append(f"{label}: {n_base * hours_per_row:.1f} h baseline, {n_up * hours_per_row:.1f} h upgraded")
    if max_gap is not None:
        ax.axvline(
            max_gap / pd.Timedelta(minutes=1),
            color="k",
            linestyle=":",
            label=f"pairing_max_gap {max_gap / pd.Timedelta(minutes=1):g} min",
        )
    else:
        text.append("no pairing filter configured")
    ax.text(0.98, 0.95, "\n".join(text), transform=ax.transAxes, ha="right", va="top", fontsize=9)
    ax.set_xlabel(f"gap to nearest used row of the other segment [min] (last bin: >= {cap_steps * step_min:g})")
    ax.set_ylabel("used rows")
    ax.set_yscale("log")
    ax.set_title(f"{test}: gap from each used row to the opposite toggle state")
    ax.grid(visible=True, alpha=0.3)
    ax.legend(loc="upper right", bbox_to_anchor=(0.99, 0.83))
    fig.tight_layout()
    _save(fig, path)


def _save_per_bin_plot(path: Path, *, per_bin: pd.DataFrame, test: str, active_power_col: str) -> None:
    """Plot the per-power-bin uplift with each bin's used-record count underneath.

    The record count is the point of the second panel: a per-bin uplift is only as trustworthy as the
    data behind it, and the sparse bins are exactly where a reader must not over-read the top panel.
    Empty bins are gaps, never plotted as zero.
    """
    populated = per_bin["n_records"].to_numpy() > 0
    x = np.arange(len(per_bin))
    uplift = np.where(populated, per_bin["p50_uplift"].to_numpy() * 100.0, np.nan)

    fig, (ax_uplift, ax_n) = plt.subplots(2, 1, sharex=True, figsize=(9, 7), height_ratios=[2, 1])
    ax_uplift.plot(x, uplift, marker="o", color="C1")
    ax_uplift.axhline(0.0, color="k", linewidth=0.8)
    ax_uplift.set_ylabel("uplift [pp]")
    ax_uplift.set_title(f"{test}: uplift by {active_power_col} bin")
    ax_uplift.grid(visible=True, alpha=0.3)

    ax_n.bar(x, per_bin["n_records"].to_numpy(), color="C0", alpha=0.7)
    ax_n.set_ylabel("used records")
    ax_n.set_xlabel(f"{active_power_col} bin [kW] (predicted baseline)")
    ax_n.set_xticks(x)
    ax_n.set_xticklabels(per_bin["condition_bin"].astype(str), rotation=20, ha="right", fontsize=8)
    ax_n.grid(visible=True, alpha=0.3)
    fig.tight_layout()
    _save(fig, path)


def _save(fig: plt.Figure, path: Path) -> None:
    """Write a figure to ``path`` (creating its stage subfolder) and close it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


# The record column marking a subject's records the analysis's labels leave out.
_WITHHELD_COL = "_left out by the analysis labels"


def _with_withheld(
    records: pd.DataFrame, *, labels: pd.DataFrame, withheld: npt.NDArray[np.bool_], turbine_col: str
) -> pd.DataFrame:
    """Return ``records`` with :data:`_WITHHELD_COL`: True on each record the analysis's labels leave out."""
    keys = pd.MultiIndex.from_arrays([labels.index[withheld], labels[turbine_col].to_numpy()[withheld]])
    mine = pd.MultiIndex.from_arrays([records.index, records[turbine_col].to_numpy()])
    return records.assign(**{_WITHHELD_COL: mine.isin(keys)})
