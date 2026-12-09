"""The regression leg's per-row reference: the cycle's own mean test power, corrected by the references.

Within one toggle cycle the references say how the wind differed between the on rows and the off rows. Each
reference signal is centred on its own cycle mean, so it carries only that within-cycle difference, and its
weight is fitted by least squares of the cycles' on-minus-off test power on the cycles' on-minus-off signals.
With every weight at zero this is the block leg; with one weight per reference it does what the reference-sum
leg does with a ratio, but the weights are the data's own and a reference's missing rows cost the leg none.
"""

from __future__ import annotations

import logging
from dataclasses import replace
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy.typing as npt
    import pandas as pd

    from wind_up.block_bootstrap import BootstrapResult

logger = logging.getLogger(__name__)

REGRESSION_COVARIATES: tuple[str, ...] = ("wind_speed", "direction")
# A fit needs this many cycles per fitted weight; with fewer the weights stay zero (the block leg).
_MIN_CYCLES_PER_WEIGHT = 2.0
_DIRECTION_HARMONICS = 2


class RegressionReference(NamedTuple):
    """The regression leg's per-row reference and what its fit cost.

    ``effective_weights`` is the fit's degrees of freedom (the trace of its hat matrix over the reference
    columns: the number of weights, less what the ridge took) and ``n_cycles`` the cycles it was fitted on.
    """

    total: npt.NDArray[np.float64]
    n_cycles: int
    effective_weights: float

    @property
    def sigma_inflation(self) -> float:
        """Return the factor a sigma from resampling with the weights held fixed is short by.

        The weights are fitted on the cycles the uplift is measured on, so the cycles' scatter about the fit
        is smaller than their true scatter by ``1 - p / n`` in variance, and the uplift carries the weights'
        own error, another ``1 / (1 - p / n)``: together ``1 / (1 - p / n)`` on sigma.
        """
        if self.n_cycles <= 0:
            return 1.0
        return 1.0 / (1.0 - min(self.effective_weights / self.n_cycles, 0.5))


def inflate_bootstrap(result: BootstrapResult, factor: float) -> BootstrapResult:
    """Return *result* with every cell's sigmas, and its resamples' spread about their mean, times *factor*."""
    if factor == 1.0:
        return result
    cells = {
        name: replace(
            cell,
            sigma=cell.sigma * factor,
            sigma_bootstrap=cell.sigma_bootstrap * factor,
            sigma_fallback=cell.sigma_fallback * factor,
            sigma_robust=cell.sigma_robust * factor,
        )
        for name, cell in result.cells.items()
    }
    resamples = {}
    for name, draws in result.resamples.items():
        finite = np.isfinite(draws)
        centre = float(draws[finite].mean()) if finite.any() else 0.0
        resamples[name] = centre + (draws - centre) * factor
    return replace(result, cells=cells, resamples=resamples)


def _circular_difference_deg(a: npt.NDArray[np.float64], b: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    return (a - b + 180.0) % 360.0 - 180.0


def _cycle_sum(values: npt.NDArray[Any], codes: npt.NDArray[np.int64], n_cycles: int) -> npt.NDArray[np.float64]:
    return np.bincount(codes, weights=values, minlength=n_cycles)


def _cycle_mean(
    values: npt.NDArray[np.float64], ok: npt.NDArray[np.bool_], codes: npt.NDArray[np.int64], n_cycles: int
) -> npt.NDArray[np.float64]:
    """Mean of *values* over the *ok* rows of each cycle; zero for a cycle without one."""
    counts = _cycle_sum(ok, codes, n_cycles)
    return _cycle_sum(np.where(ok, values, 0.0), codes, n_cycles) / np.maximum(counts, 1.0)


def ridge_weights(
    design: npt.NDArray[np.float64],
    target: npt.NDArray[np.float64],
    weights: npt.NDArray[np.float64],
    *,
    ridge: float,
) -> npt.NDArray[np.float64]:
    """Weighted least squares of *target* on *design*, every column but the first shrunk toward zero.

    The penalty on a column is ``ridge`` times its own weighted sum of squares, so ``ridge`` is a fraction
    of the data's information about that column whatever its units.
    """
    root = np.sqrt(weights)[:, None]
    a, b = design * root, target * root[:, 0]
    if ridge > 0 and design.shape[1] > 1:
        scale = np.sqrt((a[:, 1:] ** 2).sum(axis=0))
        penalty = np.zeros((design.shape[1] - 1, design.shape[1]))
        penalty[:, 1:] = np.diag(np.sqrt(ridge) * scale)
        a, b = np.vstack([a, penalty]), np.concatenate([b, np.zeros(len(penalty))])
    solution, *_ = np.linalg.lstsq(a, b, rcond=None)
    return solution


def effective_weights(design: npt.NDArray[np.float64], weights: npt.NDArray[np.float64], *, ridge: float) -> float:
    """Return the degrees of freedom :func:`ridge_weights` spends on every column of *design* but the first."""
    a = design * np.sqrt(weights)[:, None]
    gram = a.T @ a
    penalty = np.zeros(design.shape[1])
    penalty[1:] = ridge * np.diag(gram)[1:]
    hat = np.linalg.lstsq(gram + np.diag(penalty), gram, rcond=None)[0]
    return float(np.trace(hat)) - 1.0


def centred_features(
    *,
    codes: npt.NDArray[np.int64],
    n_cycles: int,
    cycle_power: npt.NDArray[np.float64],
    ref_power: npt.NDArray[np.float64],
    ref_ok: npt.NDArray[np.bool_],
    regime_edges_kw: Sequence[float],
    ref_wind_speed: npt.NDArray[np.float64] | None = None,
    ref_direction: npt.NDArray[np.float64] | None = None,
) -> npt.NDArray[np.float64]:
    """Return the rows x features matrix of reference signals, each centred on its own cycle mean.

    The rows are the campaign's used rows, ``codes`` their cycle (0..n_cycles-1) and ``cycle_power`` each
    cycle's mean test power. ``ref_power`` and ``ref_ok`` are rows x references: a signal is centred on
    its mean over the reference's usable rows of the cycle and is zero on the others. Per power regime
    (``cycle_power`` against ``regime_edges_kw``) every reference has its own power column and, with
    ``ref_wind_speed``, its own wind-speed column. With ``ref_direction`` (degrees) the usable references'
    mean direction change, scaled by the cycle power, enters alone and modulated by the first harmonics
    of the direction itself.
    """
    row_regime = np.digitize(cycle_power, list(regime_edges_kw))[codes]
    n_regimes = len(regime_edges_kw) + 1
    columns: list[npt.NDArray[np.float64]] = []
    signals = [ref_power] if ref_wind_speed is None else [ref_power, ref_wind_speed]
    for signal in signals:
        for j in range(signal.shape[1]):
            ok = ref_ok[:, j] & np.isfinite(signal[:, j])
            centred = np.where(ok, signal[:, j] - _cycle_mean(signal[:, j], ok, codes, n_cycles)[codes], 0.0)
            columns.extend(np.where(row_regime == k, centred, 0.0) for k in range(n_regimes))
    if ref_direction is not None:
        change, n_ok = np.zeros(len(codes)), np.zeros(len(codes))
        heading_sin, heading_cos = np.zeros(n_cycles), np.zeros(n_cycles)
        for j in range(ref_direction.shape[1]):
            ok = ref_ok[:, j] & np.isfinite(ref_direction[:, j])
            rad = np.deg2rad(np.where(ok, ref_direction[:, j], 0.0))
            mean_sin, mean_cos = (_cycle_mean(f(rad), ok, codes, n_cycles) for f in (np.sin, np.cos))
            mean = np.arctan2(mean_sin, mean_cos)
            change += np.where(ok, _circular_difference_deg(np.rad2deg(rad), np.rad2deg(mean)[codes]), 0.0)
            n_ok += ok
            heading_sin += mean_sin
            heading_cos += mean_cos
        heading = np.arctan2(heading_sin, heading_cos)[codes]
        scaled = change / np.maximum(n_ok, 1.0) * cycle_power[codes]
        columns.append(scaled)
        for harmonic in range(1, _DIRECTION_HARMONICS + 1):
            columns.extend([scaled * np.sin(harmonic * heading), scaled * np.cos(harmonic * heading)])
    return np.column_stack(columns) if columns else np.zeros((len(codes), 0))


def regression_reference_total(
    *,
    test_pw: npt.NDArray[np.float64],
    baseline: npt.NDArray[np.bool_],
    upgraded: npt.NDArray[np.bool_],
    ids: npt.NDArray[np.int64] | None,
    ref_power: npt.NDArray[np.float64],
    ref_ok: npt.NDArray[np.bool_],
    regime_edges_kw: Sequence[float],
    ridge: float,
    ref_wind_speed: npt.NDArray[np.float64] | None = None,
    ref_direction: npt.NDArray[np.float64] | None = None,
) -> RegressionReference:
    """Return the regression leg's per-row reference power; NaN on rows outside the used cycles.

    ``baseline`` and ``upgraded`` are the used rows of each state, every cycle holding both; ``ref_ok`` is
    rows x references, True where the reference may be read. A used row's reference is its cycle's mean test
    power plus the fitted weights times the row's centred reference signals (:func:`centred_features`).
    """
    out = np.full(len(test_pw), np.nan)
    rows = baseline | upgraded
    if ids is None or not rows.any():
        return RegressionReference(out, 0, 0.0)
    cycles, codes = np.unique(ids[rows], return_inverse=True)
    n_cycles = len(cycles)
    power, on = test_pw[rows], upgraded[rows]
    cycle_power = _cycle_sum(power, codes, n_cycles) / _cycle_sum(rows[rows], codes, n_cycles)
    features = centred_features(
        codes=codes,
        n_cycles=n_cycles,
        cycle_power=cycle_power,
        ref_power=ref_power[rows],
        ref_ok=ref_ok[rows],
        regime_edges_kw=regime_edges_kw,
        ref_wind_speed=None if ref_wind_speed is None else ref_wind_speed[rows],
        ref_direction=None if ref_direction is None else ref_direction[rows],
    )
    n_on = np.bincount(codes, weights=on, minlength=n_cycles)
    n_off = np.bincount(codes, weights=~on, minlength=n_cycles)

    def _contrast(values: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        on_mean = np.bincount(codes, weights=np.where(on, values, 0.0), minlength=n_cycles) / n_on
        return on_mean - np.bincount(codes, weights=np.where(on, 0.0, values), minlength=n_cycles) / n_off

    used_columns = np.flatnonzero(np.abs(features).sum(axis=0) > 0)
    weights = np.zeros(features.shape[1])
    effective = 0.0
    if len(used_columns) and n_cycles >= _MIN_CYCLES_PER_WEIGHT * (len(used_columns) + 1):
        contrasts = np.column_stack([_contrast(features[:, k]) for k in used_columns])
        on_power = np.bincount(codes, weights=np.where(on, power, 0.0), minlength=n_cycles) / n_on
        off_power = np.bincount(codes, weights=np.where(on, 0.0, power), minlength=n_cycles) / n_off
        # The first column is the uplift's own: a cycle's contrast grows with its power.
        design = np.column_stack([0.5 * (on_power + off_power), contrasts])
        weights[used_columns] = ridge_weights(design, on_power - off_power, n_on + n_off, ridge=ridge)[1:]
        effective = effective_weights(design, n_on + n_off, ridge=ridge)
    elif len(used_columns):
        logger.warning(
            "regression leg: %d cycles are too few to fit %d reference weights; the leg is the block leg",
            n_cycles,
            len(used_columns),
        )
    out[rows] = cycle_power[codes] + features @ weights
    return RegressionReference(out, n_cycles, effective)


def reference_frame(wide: pd.DataFrame, *, index: pd.DatetimeIndex, refs: Sequence[str]) -> npt.NDArray[np.float64]:
    """Return *wide* (timestamp x turbine) as an ``index`` x ``refs`` array, NaN where a reference has no value."""
    return wide.reindex(index=index, columns=list(refs)).to_numpy(dtype=float)
