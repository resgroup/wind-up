"""Circular block bootstrap for a toggle energy-ratio uplift.

The uncertainty behind ``ToggleEnergyRatioMethod``, kept separate because it says nothing about
SCADA: it takes paired ``(test, reference)`` sums on a timeline and returns a sigma.

A block is a wall-clock interval carrying its on- and off-rows **together**, so the on/off pairing
that makes the estimate precise survives resampling. Blocks start anywhere on the timebase grid and
wrap past the campaign end. Both ``rho_up`` and ``rho_base`` are recomputed per resample and the
ratio re-formed, rather than linearised.

Block sums come from prefix sums over the records (doubled end-to-end so a wrapped block is still
two lookups), so a resample is a gather-and-subtract rather than a pass over the data.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from scipy.stats import norm, t

if TYPE_CHECKING:
    from collections.abc import Mapping

    import numpy.typing as npt

# Resamples per chunk; keeps the (chunk, n_draw, n_cells, 4) gather to tens of MB.
_RESAMPLE_CHUNK = 250
# Per (cell, segment): the numerator and denominator of each segment's rho.
_N_QUANTITIES = 4
_MIN_RESAMPLES_FOR_SPREAD = 2
# A resample whose reference energy on either side falls below this share of the whole campaign's is a
# degenerate ratio (a calm spell or outage drawn over and over), not a draw from the estimator's spread.
_MIN_REFERENCE_FRACTION = 0.1
# With one block covering the whole campaign, every resample is that campaign: nothing varies.
_MIN_BLOCKS_FOR_SPREAD = 2
# Normal -/+1 sigma percentiles, so (p84 - p16) / 2 is a sigma for a normal.
_SIGMA_PERCENTILES = (100.0 * norm.cdf(-1.0), 100.0 * norm.cdf(1.0))
# Floor on the fallback's degrees of freedom, mirroring wind_up's `clip(lower=2)`: with one
# record a side has no scatter of its own, so df=1 is the widest t the convention allows.
_MIN_FALLBACK_DF = 1
# Fewest records a segment needs before its own scatter is worth measuring, for `relative_scatter`.
_MIN_RECORDS_PER_SIDE = 3
# Records per side over which the report ramps linearly from the fallback to the bootstrap:
# pure fallback at/below LO, pure bootstrap at/above HI.
_BLEND_LO_RECORDS = 3
_BLEND_HI_RECORDS = 7


@dataclass(frozen=True)
class CellUncertainty:
    """The uncertainty of one cell's uplift (the headline, or one condition bin).

    :param sigma: the reported 1-sigma: a records-weighted ramp from ``sigma_fallback`` (sparse cell)
        to ``sigma_bootstrap`` (well-populated cell)
    :param sigma_bootstrap: std of the resampled uplifts (``ddof=1``); NaN when there were fewer than
        two finite resamples
    :param sigma_fallback: the t-inflated per-record-scatter estimate; finite even for a sparse cell
    :param sigma_robust: ``(p84 - p16) / 2`` of the resampled uplifts
    :param frac_resamples_finite: fraction of resamples with a finite uplift; below 1 means some
        resamples drew no baseline rows for this cell
    """

    sigma: float
    sigma_bootstrap: float
    sigma_fallback: float
    sigma_robust: float
    frac_resamples_finite: float


@dataclass(frozen=True)
class BootstrapResult:
    """Per-cell uncertainties from one circular block bootstrap.

    :param n_blocks: blocks drawn per resample (``ceil(campaign / block)``)
    :param cells: uncertainty per cell name, keyed as the caller keyed ``cell_membership``
    :param resamples: per cell, the resampled uplifts themselves (NaN where a resample was
        degenerate), in draw order; empty when the bootstrap did not run. Two bootstraps run with the
        same campaign span, timebase, block length, resample count and seed draw the same blocks, so
        their resamples pair up draw by draw (see :func:`combine_estimates`).
    """

    n_blocks: int
    cells: dict[str, CellUncertainty]
    resamples: dict[str, npt.NDArray[np.float64]] = field(default_factory=dict)


@dataclass(frozen=True)
class CombinedEstimate:
    """An inverse-variance blend of two estimates of the same uplift.

    :param estimate: ``weight_a * a + (1 - weight_a) * b``
    :param sigma: the blend's 1-sigma, including the two components' correlation
    :param weight_a: the weight on the first component, in ``[0, 1]``; NaN when neither was usable
    :param correlation: the correlation of the two components' paired resamples that ``sigma`` used
    """

    estimate: float
    sigma: float
    weight_a: float
    correlation: float


# Correlation assumed between two components when their resamples cannot be paired: midway between
# independent and identical, so the blend neither claims the full inverse-variance gain nor none.
_DEFAULT_COMPONENT_CORRELATION = 0.5


def combine_estimates(
    a: tuple[float, float, npt.NDArray[np.float64]],
    b: tuple[float, float, npt.NDArray[np.float64]],
    *,
    weighting: tuple[float, float, npt.NDArray[np.float64], npt.NDArray[np.float64]] | None = None,
) -> CombinedEstimate:
    """Blend two ``(estimate, sigma, resamples)`` of the same quantity by minimum-variance weights.

    A component is usable when both its estimate and its sigma are finite. With two usable
    components the weights are the minimum-variance ones for two correlated estimates,
    ``wa ∝ max(sb² - r sa sb, 0)`` and ``wb ∝ max(sa² - r sa sb, 0)`` (a zero sigma takes all the
    weight; both weights zero splits evenly), with ``r`` the Pearson correlation of the draw-paired
    finite resamples, or :data:`_DEFAULT_COMPONENT_CORRELATION` when fewer than two pairs exist.
    The blend's variance is ``wa² sa² + wb² sb² + 2 wa wb r sa sb``, which these weights keep at or
    below the better component's: a noisier leg correlated at ``r >= sb / sa`` gets no weight rather
    than widening the blend. One usable component is returned as is; none gives NaN throughout.

    ``weighting``, when given as ``(sigma_a, sigma_b, resamples_a, resamples_b)`` from another
    bootstrap of the same two components (e.g. one with the on/off labels permuted), supplies the
    weights instead, so they need not read the realised estimates' own spread; the blend's variance
    and the reported correlation still come from ``a`` and ``b``. A ``weighting`` with a non-finite
    sigma is ignored.
    """
    est_a, sig_a, res_a = a
    est_b, sig_b, res_b = b
    usable_a = math.isfinite(est_a) and math.isfinite(sig_a)
    usable_b = math.isfinite(est_b) and math.isfinite(sig_b)
    nan = float("nan")
    if usable_a and not usable_b:
        return CombinedEstimate(estimate=est_a, sigma=sig_a, weight_a=1.0, correlation=nan)
    if usable_b and not usable_a:
        return CombinedEstimate(estimate=est_b, sigma=sig_b, weight_a=0.0, correlation=nan)
    if not (usable_a and usable_b):
        return CombinedEstimate(estimate=nan, sigma=nan, weight_a=nan, correlation=nan)

    correlation = _paired_correlation(res_a, res_b)
    if weighting is not None and math.isfinite(weighting[0]) and math.isfinite(weighting[1]):
        sig_a_w, sig_b_w, res_a_w, res_b_w = weighting
        weight_a = _min_variance_weight(sig_a_w, sig_b_w, _paired_correlation(res_a_w, res_b_w))
    else:
        weight_a = _min_variance_weight(sig_a, sig_b, correlation)
    weight_b = 1.0 - weight_a
    variance = weight_a**2 * sig_a**2 + weight_b**2 * sig_b**2 + 2.0 * weight_a * weight_b * correlation * sig_a * sig_b
    return CombinedEstimate(
        estimate=weight_a * est_a + weight_b * est_b,
        sigma=math.sqrt(max(variance, 0.0)),
        weight_a=weight_a,
        correlation=correlation,
    )


def _paired_correlation(res_a: npt.NDArray[np.float64], res_b: npt.NDArray[np.float64]) -> float:
    """Pearson correlation of two components' draw-paired finite resamples, or the default."""
    if len(res_a) and len(res_b) and len(res_a) != len(res_b):
        msg = (
            f"the two components' resample arrays have different lengths ({len(res_a)} vs {len(res_b)}); "
            f"they can only be paired draw by draw when both bootstraps ran with the same campaign span, "
            f"timebase, block length, resample count and seed."
        )
        raise ValueError(msg)
    n_pairs = min(len(res_a), len(res_b))
    paired = np.isfinite(res_a[:n_pairs]) & np.isfinite(res_b[:n_pairs])
    if paired.sum() < _MIN_RESAMPLES_FOR_SPREAD:
        return _DEFAULT_COMPONENT_CORRELATION
    pa, pb = res_a[:n_pairs][paired], res_b[:n_pairs][paired]
    if np.ptp(pa) == 0.0 or np.ptp(pb) == 0.0:
        return _DEFAULT_COMPONENT_CORRELATION
    r = float(np.corrcoef(pa, pb)[0, 1])
    return r if math.isfinite(r) else _DEFAULT_COMPONENT_CORRELATION


def _min_variance_weight(sig_a: float, sig_b: float, correlation: float) -> float:
    """Weight on ``a`` that minimises the variance of a blend of two estimates correlated at ``correlation``."""
    if sig_a == 0.0 or sig_b == 0.0:
        return 0.5 if sig_a == sig_b else float(sig_a == 0.0)
    cross = correlation * sig_a * sig_b
    wa, wb = max(sig_b**2 - cross, 0.0), max(sig_a**2 - cross, 0.0)
    return 0.5 if wa + wb == 0.0 else wa / (wa + wb)


def _nan_cells(names: list[str]) -> dict[str, CellUncertainty]:
    """Return an all-NaN uncertainty for every cell (a campaign the bootstrap cannot run on)."""
    nan = float("nan")
    return {
        name: CellUncertainty(
            sigma=nan, sigma_bootstrap=nan, sigma_fallback=nan, sigma_robust=nan, frac_resamples_finite=nan
        )
        for name in names
    }


def relative_scatter(
    test_power: npt.NDArray[np.float64],
    ref_total: npt.NDArray[np.float64],
    *,
    upgraded: npt.NDArray[np.bool_],
    baseline: npt.NDArray[np.bool_],
) -> float:
    """Return the campaign's per-record relative scatter about its own test/reference ratio.

    ``sqrt(sum(y - R*x)^2 / sum(R*x)^2)`` per segment, pooled. A ratio of sums rather than a mean of
    per-record ratios, because dividing by each record's predicted power explodes near cut-in, which
    is exactly where the sparsest bins live.

    Measured over the whole campaign (thousands of records) so it is precise, then applied to a cell
    with that cell's own record count — which is what lets a 1-record cell get a sigma at all.
    """
    residual_sq = 0.0
    predicted_sq = 0.0
    for segment in (upgraded, baseline):
        y, x = test_power[segment], ref_total[segment]
        denom = x.sum()
        if len(y) < _MIN_RECORDS_PER_SIDE or denom == 0:
            continue
        predicted = (y.sum() / denom) * x
        residual_sq += float(((y - predicted) ** 2).sum())
        predicted_sq += float((predicted**2).sum())
    if predicted_sq <= 0:
        return float("nan")
    return math.sqrt(residual_sq / predicted_sq)


def _fallback_sigma(*, n_on: int, n_off: int, s_rel: float) -> float:
    """Return a t-inflated per-record-scatter uncertainty for one cell.

    ``s_rel * sqrt(1/n_on + 1/n_off)`` is the standard ratio-estimator error under multiplicative
    per-record noise, propagated through ``rho_up / rho_base``. The ``scipy.stats.t`` multiplier is
    ``wind_up``'s own convention (``pp_analysis``): ``t.ppf(norm.cdf(1), df)`` is the 1-sigma-equivalent
    quantile, tending to 1.0 as ``df`` grows and widening as data runs out. ``df`` keys off the
    *thinner* side, as ``wind_up`` does, because either side starves the ratio.
    """
    if not math.isfinite(s_rel) or n_on < 1 or n_off < 1:
        return float("nan")
    df = max(min(n_on, n_off) - 1, _MIN_FALLBACK_DF)
    return s_rel * math.sqrt(1.0 / n_on + 1.0 / n_off) * float(t.ppf(norm.cdf(1.0), df))


def bootstrap_ratio_uplift(
    *,
    times: pd.DatetimeIndex,
    test_power: npt.NDArray[np.float64],
    ref_total: npt.NDArray[np.float64],
    upgraded: npt.NDArray[np.bool_],
    baseline: npt.NDArray[np.bool_],
    cell_membership: Mapping[str, npt.NDArray[np.bool_]],
    campaign_start: pd.Timestamp,
    campaign_end: pd.Timestamp,
    timebase: pd.Timedelta,
    block_hours: float,
    n_resamples: int,
    seed: int,
) -> BootstrapResult:
    """Bootstrap the 1-sigma uncertainty of ``rho_up / rho_base - 1`` for every cell.

    All array arguments are parallel over the **used** records only (the rows the point estimate
    summed), in any order; they are sorted here.

    :param times: the used records' timestamps
    :param test_power: the test turbine's power per used record
    :param ref_total: the summed reference power per used record
    :param upgraded: which used records are toggle-on
    :param baseline: which used records are toggle-off
    :param cell_membership: cell name -> which used records belong to it (the headline, or one
        condition bin). Must be fixed by the point estimate so resampling cannot move a record
        between bins.
    :param campaign_start: the campaign's first timestamp; blocks tile forward from here, so gaps in
        the used records are covered rather than closed up
    :param campaign_end: the campaign's last timestamp
    :param timebase: analysis timebase; sets the candidate block-start grid
    :param block_hours: block length. A length at or beyond the campaign leaves one block, which
        nothing can vary, so every cell reports NaN rather than a spurious near-zero sigma.
    :param n_resamples: resamples to draw
    :param seed: RNG seed, so a reported sigma is reproducible
    """
    names = list(cell_membership)
    n_records = len(times)
    campaign_s = (campaign_end - campaign_start) / pd.Timedelta(seconds=1) + timebase.total_seconds()
    if n_records == 0 or campaign_s <= 0 or n_resamples < _MIN_RESAMPLES_FOR_SPREAD:
        return BootstrapResult(n_blocks=0, cells=_nan_cells(names))

    # Elapsed seconds via pandas rather than numpy datetime arithmetic: a tz-aware DatetimeIndex
    # converts to an object array, which numpy cannot subtract.
    elapsed = np.asarray((times - campaign_start) / pd.Timedelta(seconds=1), dtype=float)
    order = np.argsort(elapsed, kind="stable")
    seconds = elapsed[order]
    prefix = _prefix_sums(
        test_power=test_power[order],
        ref_total=ref_total[order],
        upgraded=upgraded[order],
        baseline=baseline[order],
        cell_membership={name: mask[order] for name, mask in cell_membership.items()},
    )

    # Doubled timeline: a wrapped block [s, s+L) is then a plain contiguous range over `doubled`,
    # so it needs no special case and stays two lookups.
    doubled = np.concatenate([seconds, seconds + campaign_s])
    block_s = min(float(block_hours) * 3600.0, campaign_s)
    starts = np.arange(0.0, campaign_s, timebase.total_seconds())
    lo_idx = np.searchsorted(doubled, starts, side="left")
    hi_idx = np.searchsorted(doubled, starts + block_s, side="left")
    n_blocks = math.ceil(campaign_s / block_s)

    rng = np.random.default_rng(seed)
    totals = np.zeros((n_resamples, len(names), _N_QUANTITIES))
    for lo in range(0, n_resamples, _RESAMPLE_CHUNK):
        hi = min(lo + _RESAMPLE_CHUNK, n_resamples)
        drawn = rng.integers(0, len(starts), size=(hi - lo, n_blocks))
        totals[lo:hi] = (prefix[hi_idx[drawn]] - prefix[lo_idx[drawn]]).sum(axis=1)

    # The fallback is computed for every cell regardless, so a caller can re-judge the blend rule
    # offline from a saved sweep instead of re-running one.
    s_rel = relative_scatter(test_power, ref_total, upgraded=upgraded, baseline=baseline)
    counts = {
        name: (int((mask & upgraded).sum()), int((mask & baseline).sum())) for name, mask in cell_membership.items()
    }
    fallback = {name: _fallback_sigma(n_on=on, n_off=off, s_rel=s_rel) for name, (on, off) in counts.items()}

    if n_blocks < _MIN_BLOCKS_FOR_SPREAD:
        # One block spans the whole campaign, so every resample is the same campaign and nothing can
        # vary. Any sigma it returned would be float residue (~1e-15), not a real certainty.
        return BootstrapResult(n_blocks=n_blocks, cells=_fallback_only_cells(names, fallback=fallback))

    uplift = _uplift_from_totals(totals, reference_floor=_MIN_REFERENCE_FRACTION * prefix[n_records])
    boot_weight = {name: _bootstrap_weight(min(on, off)) for name, (on, off) in counts.items()}
    return BootstrapResult(
        n_blocks=n_blocks,
        cells=_summarise(uplift, names=names, fallback=fallback, boot_weight=boot_weight),
        resamples={name: uplift[:, i] for i, name in enumerate(names)},
    )


@dataclass(frozen=True)
class RatioUncertainty:
    """The uncertainty of one energy-ratio uplift from a circular block bootstrap of one period.

    :param sigma: std of the resampled uplifts (``ddof=1``); NaN with fewer than two blocks or two
        finite resamples
    :param sigma_robust: ``(p84 - p16) / 2`` of the resampled uplifts
    :param n_blocks: blocks drawn per resample (``ceil(period / block)``)
    :param frac_resamples_finite: fraction of resamples with a finite uplift
    :param resamples: the resampled uplifts themselves (NaN where a resample was degenerate)
    """

    sigma: float
    sigma_robust: float
    n_blocks: int
    frac_resamples_finite: float
    resamples: npt.NDArray[np.float64] = field(default_factory=lambda: np.empty(0), repr=False, compare=False)


def bootstrap_energy_ratio(
    *,
    times: pd.DatetimeIndex,
    actual: npt.NDArray[np.float64],
    counterfactual: npt.NDArray[np.float64],
    period_start: pd.Timestamp,
    period_end: pd.Timestamp,
    timebase: pd.Timedelta,
    block_hours: float,
    n_resamples: int,
    seed: int,
) -> RatioUncertainty:
    """Bootstrap the 1-sigma uncertainty of ``sum(actual) / sum(counterfactual) - 1`` over one period.

    Blocks tile wall-clock time from ``period_start`` and wrap past ``period_end``, so a gap in the
    records is covered rather than closed up; each resample draws ``ceil(period / block)`` blocks
    with replacement and re-forms the ratio. The arrays are parallel over the used records, in any
    order. A resample whose counterfactual sum falls below a tenth of the whole period's is
    degenerate and left out of the spread.

    :param times: the used records' timestamps
    :param actual: the subject turbine's power per used record
    :param counterfactual: the counterfactual prediction per used record
    :param period_start: the period's first timestamp
    :param period_end: the period's last timestamp
    :param timebase: analysis timebase; sets the candidate block-start grid
    :param block_hours: block length; a block at or beyond the period leaves one block and no sigma
    :param n_resamples: resamples to draw
    :param seed: RNG seed
    """
    nan = float("nan")
    n_records = len(times)
    period_s = (period_end - period_start) / pd.Timedelta(seconds=1) + timebase.total_seconds()
    if n_records == 0 or period_s <= 0 or n_resamples < _MIN_RESAMPLES_FOR_SPREAD:
        return RatioUncertainty(sigma=nan, sigma_robust=nan, n_blocks=0, frac_resamples_finite=nan)
    elapsed = np.asarray((times - period_start) / pd.Timedelta(seconds=1), dtype=float)
    order = np.argsort(elapsed, kind="stable")
    seconds = elapsed[order]
    values = np.column_stack([np.asarray(actual, dtype=float)[order], np.asarray(counterfactual, dtype=float)[order]])
    prefix = np.concatenate([np.zeros((1, 2)), np.cumsum(np.concatenate([values, values]), axis=0)])

    doubled = np.concatenate([seconds, seconds + period_s])
    block_s = min(float(block_hours) * 3600.0, period_s)
    starts = np.arange(0.0, period_s, timebase.total_seconds())
    lo_idx = np.searchsorted(doubled, starts, side="left")
    hi_idx = np.searchsorted(doubled, starts + block_s, side="left")
    n_blocks = math.ceil(period_s / block_s)
    if n_blocks < _MIN_BLOCKS_FOR_SPREAD:
        return RatioUncertainty(sigma=nan, sigma_robust=nan, n_blocks=n_blocks, frac_resamples_finite=nan)

    rng = np.random.default_rng(seed)
    totals = np.zeros((n_resamples, 2))
    for lo in range(0, n_resamples, _RESAMPLE_CHUNK):
        hi = min(lo + _RESAMPLE_CHUNK, n_resamples)
        drawn = rng.integers(0, len(starts), size=(hi - lo, n_blocks))
        totals[lo:hi] = (prefix[hi_idx[drawn]] - prefix[lo_idx[drawn]]).sum(axis=1)
    floor = _MIN_REFERENCE_FRACTION * prefix[n_records, 1]
    valid = totals[:, 1] >= floor
    uplift = np.divide(totals[:, 0], totals[:, 1], out=np.full(n_resamples, np.nan), where=valid) - 1.0
    finite = np.isfinite(uplift)
    kept = uplift[finite]
    usable = int(finite.sum()) >= _MIN_RESAMPLES_FOR_SPREAD
    return RatioUncertainty(
        sigma=float(kept.std(ddof=1)) if usable else nan,
        sigma_robust=float(np.subtract(*np.percentile(kept, _SIGMA_PERCENTILES[::-1])) / 2.0) if usable else nan,
        n_blocks=n_blocks,
        frac_resamples_finite=float(finite.mean()),
        resamples=uplift,
    )


def cycle_swapped_uplift(
    *,
    test_power: npt.NDArray[np.float64],
    ref_total: npt.NDArray[np.float64],
    upgraded: npt.NDArray[np.bool_],
    baseline: npt.NDArray[np.bool_],
    cell_membership: Mapping[str, npt.NDArray[np.bool_]],
    cycle: npt.NDArray[np.int64],
    n_resamples: int,
    seed: int,
) -> dict[str, npt.NDArray[np.float64]]:
    """Re-estimate every cell's ``rho_up / rho_base - 1`` with the on and off labels swapped in random cycles.

    Each draw takes every toggle cycle of the campaign and, with probability one half, calls its on records
    off and its off records on. The records, their bins and the order of the states inside a cycle stay as they
    are, so a draw is the estimate the same campaign would have given had its cycles been labelled the other
    way round at random: centred on zero whatever the real uplift is. The spread is not free of the real
    uplift: a swapped cycle carries its on/off difference with the sign turned, real uplift included, so the
    variance of the draws is the no-effect one times about ``1 + uplift² / s²``, with ``s`` the scatter of
    one cycle's on/off difference. A test against these draws is therefore a little conservative, and
    noticeably so only when the uplift is not small beside ``s``.

    All array arguments are parallel over the used records. Whether a cycle is swapped in a draw depends only
    on the cycle's own number, the draw and ``seed``, so two estimates over different records of one campaign,
    whichever cycles each holds, swap a cycle they share in the same draws.

    :param cycle: each used record's toggle cycle, numbered the same way for every estimate of the campaign
    :param n_resamples: draws to make
    :param seed: RNG seed, so the draws are reproducible and shared between estimates
    :return: per cell, the uplift of each draw (NaN where a draw was degenerate, as for the bootstrap)
    """
    names = list(cell_membership)
    if len(test_power) == 0 or n_resamples <= 0:
        return {name: np.full(max(n_resamples, 0), np.nan) for name in names}
    cycles, index = np.unique(cycle, return_inverse=True)
    n_cycles = len(cycles)
    # Per (cycle, cell): the four sums of the estimate, as labelled.
    per_cycle = np.zeros((n_cycles, len(names), _N_QUANTITIES))
    for i, name in enumerate(names):
        member = cell_membership[name]
        for k, (segment, values) in enumerate(
            ((upgraded, test_power), (upgraded, ref_total), (baseline, test_power), (baseline, ref_total))
        ):
            per_cycle[:, i, k] = np.bincount(index, weights=np.where(member & segment, values, 0.0), minlength=n_cycles)
    as_labelled = per_cycle.sum(axis=0)
    # Swapping a cycle moves its on sums to off and its off sums to on.
    change = (per_cycle[..., [2, 3, 0, 1]] - per_cycle).reshape(n_cycles, -1)
    swapped = np.empty((n_resamples, n_cycles))
    for j, number in enumerate(cycles.tolist()):
        cycle_rng = np.random.default_rng([seed, abs(number), int(number < 0)])
        swapped[:, j] = cycle_rng.integers(0, 2, size=n_resamples)
    totals = as_labelled + (swapped @ change).reshape(n_resamples, len(names), _N_QUANTITIES)
    uplift = _uplift_from_totals(totals, reference_floor=_MIN_REFERENCE_FRACTION * as_labelled)
    return {name: uplift[:, i] for i, name in enumerate(names)}


def _bootstrap_weight(n_min: int) -> float:
    """Weight on the bootstrap for a cell with ``n_min`` records on its thinner side."""
    span = _BLEND_HI_RECORDS - _BLEND_LO_RECORDS
    return float(np.clip((n_min - _BLEND_LO_RECORDS) / span, 0.0, 1.0))


def _fallback_only_cells(names: list[str], *, fallback: dict[str, float]) -> dict[str, CellUncertainty]:
    """Cells for a campaign the bootstrap cannot run on at all: the fallback is all there is."""
    nan = float("nan")
    return {
        name: CellUncertainty(
            sigma=fallback[name],
            sigma_bootstrap=nan,
            sigma_fallback=fallback[name],
            sigma_robust=nan,
            frac_resamples_finite=nan,
        )
        for name in names
    }


def _prefix_sums(
    *,
    test_power: npt.NDArray[np.float64],
    ref_total: npt.NDArray[np.float64],
    upgraded: npt.NDArray[np.bool_],
    baseline: npt.NDArray[np.bool_],
    cell_membership: Mapping[str, npt.NDArray[np.bool_]],
) -> npt.NDArray[np.float64]:
    """Cumulative ``(test, ref)`` sums per ``(cell, segment)`` over the doubled record timeline.

    Returns shape ``(2 * n_records + 1, n_cells, 4)``, where the last axis is
    ``(test_on, ref_on, test_off, ref_off)`` and the leading zero row lets any block's sums be one
    subtraction. Doubling the records mirrors the doubled timeline so a wrapped block reads
    contiguously.
    """
    names = list(cell_membership)
    values = np.zeros((len(test_power), len(names), _N_QUANTITIES))
    for i, name in enumerate(names):
        member = cell_membership[name]
        on = member & upgraded
        off = member & baseline
        values[:, i, 0] = np.where(on, test_power, 0.0)
        values[:, i, 1] = np.where(on, ref_total, 0.0)
        values[:, i, 2] = np.where(off, test_power, 0.0)
        values[:, i, 3] = np.where(off, ref_total, 0.0)
    doubled = np.concatenate([values, values], axis=0)
    return np.concatenate([np.zeros((1, len(names), _N_QUANTITIES)), np.cumsum(doubled, axis=0)], axis=0)


def _uplift_from_totals(
    totals: npt.NDArray[np.float64], *, reference_floor: npt.NDArray[np.float64] | None = None
) -> npt.NDArray[np.float64]:
    """Re-form ``rho_up / rho_base - 1`` per (resample, cell) from resampled sums.

    The degeneracy guards mirror the point estimate's, so a resample fails only where the point
    estimate would have failed on the same rows; ``reference_floor`` (per cell, same last axis as
    ``totals``) additionally fails a resample whose on or off reference sum falls below it.
    """
    test_on, ref_on, test_off, ref_off = (totals[..., k] for k in range(_N_QUANTITIES))
    nan = np.full(test_on.shape, np.nan)
    rho_up = np.divide(test_on, ref_on, out=nan.copy(), where=ref_on != 0)
    rho_base = np.divide(test_off, ref_off, out=nan.copy(), where=ref_off != 0)
    valid = np.isfinite(rho_base) & (rho_base != 0) & np.isfinite(rho_up)
    if reference_floor is not None:
        valid &= (ref_on >= reference_floor[..., 1]) & (ref_off >= reference_floor[..., 3])
    return np.divide(rho_up, rho_base, out=nan.copy(), where=valid) - 1.0


def _summarise(
    uplift: npt.NDArray[np.float64],
    *,
    names: list[str],
    fallback: dict[str, float],
    boot_weight: dict[str, float],
) -> dict[str, CellUncertainty]:
    """Reduce each cell's resamples to a bootstrap sigma, and ramp between it and the fallback.

    The reported sigma is ``w*bootstrap + (1-w)*fallback`` where ``w`` is ``boot_weight`` (0 at the
    sparse end, 1 once the cell is well populated), or whichever component is finite when the other is
    not. The bootstrap reports NaN when there are fewer than two finite resamples.
    """
    cells = {}
    for i, name in enumerate(names):
        values = uplift[:, i]
        finite = np.isfinite(values)
        n_finite = int(finite.sum())
        frac = n_finite / len(values)
        kept = values[finite]
        usable = n_finite >= _MIN_RESAMPLES_FOR_SPREAD
        boot = float(kept.std(ddof=1)) if usable else float("nan")
        robust = float(np.subtract(*np.percentile(kept, _SIGMA_PERCENTILES[::-1])) / 2.0) if usable else float("nan")
        cells[name] = CellUncertainty(
            sigma=_blend(bootstrap=boot, fallback=fallback[name], weight=boot_weight[name]),
            sigma_bootstrap=boot,
            sigma_fallback=fallback[name],
            sigma_robust=robust,
            frac_resamples_finite=frac,
        )
    return cells


def _blend(*, bootstrap: float, fallback: float, weight: float) -> float:
    """Linear ramp ``weight*bootstrap + (1-weight)*fallback``, using whichever side is finite.

    A cell at the sparse end (``weight == 0``) reports the fallback alone, even when that is NaN:
    with so few records every resample that sees the cell is the same handful, so the bootstrap's
    std is float residue (~1e-17), which would read as near-certainty where there is none.
    """
    if weight == 0.0:
        return fallback
    if math.isfinite(bootstrap) and math.isfinite(fallback):
        return weight * bootstrap + (1.0 - weight) * fallback
    if math.isfinite(bootstrap):
        return bootstrap
    return fallback
