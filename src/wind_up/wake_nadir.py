"""The wake-nadir shift step of :func:`wind_up.northing.north_farm`, described in ``docs/northing.md``."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from wind_up.circular_math import circ_diff, circ_median
from wind_up.layout import ROTOR_DIAMETER_COL, upwind_mask

if TYPE_CHECKING:
    from collections.abc import Mapping

    import numpy.typing as npt
    import pandas as pd

    from wind_up.layout import Layout

logger = logging.getLogger(__name__)

# Rows a 1-degree bin needs to contribute.
MIN_BIN_ROWS = 3
_MIN_POPULATED_BINS = 8
# Resolved pairs a turbine needs to take its own correction rather than its neighbours'.
MIN_RESOLVED_PAIRS = 2
# Turbines that must take their own correction for the others to inherit one; fewer, and the farm's pairs are pooled.
MIN_RESOLVED_TURBINES = 2
# Bins either side of the lowest one that the nadir's quadratic fit reads. A nadir closer than this to the
# sector's edge is fitted from one side only, and its pair does not vote on any correction.
_FIT_HALF_WINDOW = 5
# How far each pooled pair may sit from the pool's median for the farm to take the pooled correction.
POOLED_TOLERANCE_DEG = 3.0


def wake_nadir_offsets(
    layout: Layout,
    *,
    index: pd.DatetimeIndex,
    northed_direction: Mapping[str, npt.NDArray[np.float64]],
    power: Mapping[str, npt.NDArray[np.float64]],
    wind_speed: Mapping[str, npt.NDArray[np.float64]] | None = None,
    usable: Mapping[str, npt.NDArray[np.bool_]] | None = None,
    cutoff_diameters: float = 10.0,
    sector_half_width_deg: float = 15.0,
) -> dict[str, float]:
    """Return one northing correction per turbine, to add to its offsets, from where its wakes land.

    :param northed_direction: device name to its northed direction (deg) on ``index``
    :param power: device name to its power on ``index``
    :param wind_speed: device name to its nacelle wind speed on ``index``; combined with power where
        present and trustworthy, else power alone is used
    :param usable: device name to the rows valid for northing it; defaults to all rows
    :param cutoff_diameters: how far downstream, in the downstream turbine's rotor diameters, a pair counts
    :param sector_half_width_deg: half-width of the direction sector searched around each pair's bearing
    """
    devices = sorted(northed_direction)
    masks = usable if usable is not None else {d: np.ones(len(index), dtype=bool) for d in devices}

    pair_corrections: dict[str, list[float]] = {}
    for upstream in devices:
        pair_corrections[upstream] = [
            nadir
            for downstream in _downstream_of(layout, upstream=upstream, devices=devices, cutoff=cutoff_diameters)
            if (
                nadir := _pair_nadir(
                    upstream=upstream,
                    downstream=downstream,
                    beta=float(layout.bearing_deg[layout.index_of(downstream), layout.index_of(upstream)]),
                    northed_up=northed_direction[upstream],
                    power_up=power[upstream],
                    power_down=power[downstream],
                    ws_up=None if wind_speed is None else wind_speed.get(upstream),
                    ws_down=None if wind_speed is None else wind_speed.get(downstream),
                    keep=masks[upstream] & masks[downstream],
                    half_width=sector_half_width_deg,
                )
            )
            is not None
        ]

    return _corrections(layout, pair_corrections=pair_corrections, max_abs_deg=sector_half_width_deg - _FIT_HALF_WINDOW)


def _corrections(
    layout: Layout, *, pair_corrections: Mapping[str, list[float]], max_abs_deg: float
) -> dict[str, float]:
    """Return every turbine's correction from each turbine's resolved pair corrections.

    A pair correction larger than ``max_abs_deg`` votes on nothing. With fewer than
    ``MIN_RESOLVED_TURBINES`` turbines taking their own correction, the farm takes one pooled
    correction, so one turbine's pairs are not handed to every other turbine unchecked.
    """
    devices = sorted(pair_corrections)
    trusted = {turbine: [c for c in pairs if abs(c) <= max_abs_deg] for turbine, pairs in pair_corrections.items()}
    resolved = _own_corrections(trusted)
    if len(resolved) < MIN_RESOLVED_TURBINES:
        return dict.fromkeys(devices, _farm_correction(pair_corrections, max_abs_deg=max_abs_deg))
    corrections = _fill(layout, devices=devices, resolved=resolved)
    logger.info(
        "wake-nadir shift: %d of %d turbines take their own correction, the rest their neighbours'; "
        "shifts from %.1f to %.1f deg",
        len(resolved),
        len(devices),
        min(corrections.values()),
        max(corrections.values()),
    )
    return corrections


def _downstream_of(layout: Layout, *, upstream: str, devices: list[str], cutoff: float) -> list[str]:
    """Return the devices whose wake from ``upstream`` the shift reads.

    A device counts when it is within ``cutoff`` diameters and ``upstream`` sees free stream on the
    pair's bearing. When another turbine wakes ``upstream`` on that bearing, the downstream-over-upstream
    ratio mixes the two wakes, and its nadir sits off the bearing even with no northing error.
    """
    i_up = layout.index_of(upstream)
    out = []
    for downstream in devices:
        if downstream == upstream:
            continue
        i_down = layout.index_of(downstream)
        diameter = float(layout.frame[ROTOR_DIAMETER_COL].iloc[i_down])
        if layout.distance_m[i_down, i_up] > cutoff * diameter:
            continue
        bearing = float(layout.bearing_deg[i_down, i_up])
        if upwind_mask(layout, target=i_up, wind_direction_deg=bearing).any():
            continue
        out.append(downstream)
    return out


@dataclass(frozen=True)
class WakePairCurves:
    """One pair's binned wake against the upstream turbine's direction relative to the pair's bearing.

    Each ratio is downstream over upstream, divided by its out-of-wake level; NaN in a thin bin.
    ``nadir_deg`` is where the nadir sits relative to the bearing, ``None`` when it is not resolvable.
    """

    upstream: str
    downstream: str
    offset_deg: npt.NDArray[np.float64]
    power_ratio: npt.NDArray[np.float64]
    wind_speed_ratio: npt.NDArray[np.float64] | None
    nadir_deg: float | None


def wake_pairs(layout: Layout, *, devices: list[str], cutoff_diameters: float = 10.0) -> list[tuple[str, str]]:
    """Return every ``(upstream, downstream)`` pair the wake-nadir shift reads, nearest first per upstream."""
    out: list[tuple[str, str]] = []
    for upstream in sorted(devices):
        i_up = layout.index_of(upstream)
        downstream = _downstream_of(layout, upstream=upstream, devices=devices, cutoff=cutoff_diameters)
        out.extend((upstream, d) for d in sorted(downstream, key=lambda d: layout.distance_m[layout.index_of(d), i_up]))
    return out


def wake_pair_curves(
    layout: Layout,
    *,
    upstream: str,
    downstream: str,
    northed_direction: npt.NDArray[np.float64],
    power: Mapping[str, npt.NDArray[np.float64]],
    wind_speed: Mapping[str, npt.NDArray[np.float64]] | None = None,
    usable: Mapping[str, npt.NDArray[np.bool_]] | None = None,
    sector_half_width_deg: float = 15.0,
) -> WakePairCurves | None:
    """Return one pair's binned wake as :func:`wake_nadir_offsets` sees it, or ``None`` if too thinly sampled.

    :param northed_direction: the upstream turbine's northed direction (deg)
    :param power: device name to its power, on the same rows
    :param wind_speed: device name to its nacelle wind speed; the wind-speed ratio is ``None`` without it
    :param usable: device name to the rows valid for northing it; defaults to all rows
    """
    keep: npt.NDArray[np.bool_] = np.ones(len(northed_direction), dtype=bool)
    if usable is not None:
        keep = usable[upstream] & usable[downstream]
    ws_up = None if wind_speed is None else wind_speed.get(upstream)
    ws_down = None if wind_speed is None else wind_speed.get(downstream)
    binned = _pair_bins(
        beta=float(layout.bearing_deg[layout.index_of(downstream), layout.index_of(upstream)]),
        northed_up=northed_direction,
        power_up=power[upstream],
        power_down=power[downstream],
        keep=keep,
        half_width=sector_half_width_deg,
    )
    if binned is None:
        return None
    rows, bin_of, counts, populated = binned
    n_bins = len(counts)
    power_ratio = _ratio_curve(
        bin_of=bin_of, n_bins=n_bins, down=power[downstream][rows], up=power[upstream][rows], populated=populated
    )
    ws_ratio = None
    if ws_up is not None and ws_down is not None:
        up, down = ws_up[rows], ws_down[rows]
        finite = np.isfinite(up) & np.isfinite(down)
        ws_populated = populated & (np.bincount(bin_of[finite], minlength=n_bins) >= MIN_BIN_ROWS)
        ws_ratio = _ratio_curve(
            bin_of=bin_of[finite], n_bins=n_bins, down=down[finite], up=up[finite], populated=ws_populated
        )
    curve = _deficit_curve(
        bin_of=bin_of,
        n_bins=n_bins,
        power_up=power[upstream][rows],
        power_down=power[downstream][rows],
        ws_up=None if ws_up is None else ws_up[rows],
        ws_down=None if ws_down is None else ws_down[rows],
        populated=populated,
    )
    return WakePairCurves(
        upstream=upstream,
        downstream=downstream,
        offset_deg=np.arange(n_bins, dtype=float) - sector_half_width_deg + 0.5,
        power_ratio=power_ratio,
        wind_speed_ratio=ws_ratio,
        nadir_deg=_locate_nadir(curve, counts=counts, populated=populated, half_width=sector_half_width_deg),
    )


def _pair_bins(
    *,
    beta: float,
    northed_up: npt.NDArray[np.float64],
    power_up: npt.NDArray[np.float64],
    power_down: npt.NDArray[np.float64],
    keep: npt.NDArray[np.bool_],
    half_width: float,
) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.int64], npt.NDArray[np.int64], npt.NDArray[np.bool_]] | None:
    """Return the rows in the sector, their 1-deg bin, the bin counts and which bins are populated; ``None`` if thin."""
    offset = np.asarray(circ_diff(northed_up, np.full(len(northed_up), beta)), dtype=float)
    rows = keep & np.isfinite(offset) & np.isfinite(power_up) & np.isfinite(power_down) & (np.abs(offset) <= half_width)
    if int(rows.sum()) < _MIN_POPULATED_BINS * MIN_BIN_ROWS:
        return None
    n_bins = 2 * math.ceil(half_width)
    bin_of = np.clip((offset[rows] + half_width).astype(int), 0, n_bins - 1)
    counts = np.bincount(bin_of, minlength=n_bins)
    populated = counts >= MIN_BIN_ROWS
    if int(populated.sum()) < _MIN_POPULATED_BINS:
        return None
    return rows, bin_of, counts, populated


def _pair_nadir(
    *,
    upstream: str,
    downstream: str,
    beta: float,
    northed_up: npt.NDArray[np.float64],
    power_up: npt.NDArray[np.float64],
    power_down: npt.NDArray[np.float64],
    ws_up: npt.NDArray[np.float64] | None,
    ws_down: npt.NDArray[np.float64] | None,
    keep: npt.NDArray[np.bool_],
    half_width: float,
) -> float | None:
    """Return the correction (deg, to add to the offset) for one pair, or ``None`` if the nadir is not resolvable."""
    binned = _pair_bins(
        beta=beta, northed_up=northed_up, power_up=power_up, power_down=power_down, keep=keep, half_width=half_width
    )
    if binned is None:
        return None
    rows, bin_of, counts, populated = binned
    curve = _deficit_curve(
        bin_of=bin_of,
        n_bins=len(counts),
        power_up=power_up[rows],
        power_down=power_down[rows],
        ws_up=None if ws_up is None else ws_up[rows],
        ws_down=None if ws_down is None else ws_down[rows],
        populated=populated,
    )
    nadir_offset = _locate_nadir(curve, counts=counts, populated=populated, half_width=half_width)
    if nadir_offset is None:
        return None
    logger.info(
        "wake of %s on %s: nadir %.1f deg from the bearing, a correction of %+.1f deg to %s (%d rows)",
        upstream,
        downstream,
        nadir_offset,
        -nadir_offset,
        upstream,
        int(rows.sum()),
    )
    return -nadir_offset


def _deficit_curve(
    *,
    bin_of: npt.NDArray[np.int64],
    n_bins: int,
    power_up: npt.NDArray[np.float64],
    power_down: npt.NDArray[np.float64],
    ws_up: npt.NDArray[np.float64] | None,
    ws_down: npt.NDArray[np.float64] | None,
    populated: npt.NDArray[np.bool_],
) -> npt.NDArray[np.float64]:
    """Return the normalised deficit per bin, the mean of the power and wind-speed ratio curves; NaN if unpopulated."""
    curves = [_ratio_curve(bin_of=bin_of, n_bins=n_bins, down=power_down, up=power_up, populated=populated)]
    if ws_up is not None and ws_down is not None:
        finite = np.isfinite(ws_up) & np.isfinite(ws_down)
        ws_populated = populated & (np.bincount(bin_of[finite], minlength=n_bins) >= MIN_BIN_ROWS)
        if ws_populated.any():
            curves.append(
                _ratio_curve(
                    bin_of=bin_of[finite], n_bins=n_bins, down=ws_down[finite], up=ws_up[finite], populated=ws_populated
                )
            )
    stack = np.vstack(curves)
    combined = np.full(stack.shape[1], np.nan)
    filled = np.isfinite(stack).any(axis=0)
    combined[filled] = np.nanmean(stack[:, filled], axis=0)
    return combined


def _ratio_curve(
    *,
    bin_of: npt.NDArray[np.int64],
    n_bins: int,
    down: npt.NDArray[np.float64],
    up: npt.NDArray[np.float64],
    populated: npt.NDArray[np.bool_],
) -> npt.NDArray[np.float64]:
    """Downstream-over-upstream ratio of bin means, divided by its out-of-wake level; NaN elsewhere."""
    down_sum = np.bincount(bin_of, weights=down, minlength=n_bins)
    up_sum = np.bincount(bin_of, weights=up, minlength=n_bins)
    ratio = np.full(n_bins, np.nan)
    ok = populated & (up_sum > 0)
    ratio[ok] = down_sum[ok] / up_sum[ok]
    baseline = np.nanmax(ratio) if np.isfinite(ratio).any() else np.nan
    return ratio / baseline if baseline and np.isfinite(baseline) else ratio


def _locate_nadir(
    curve: npt.NDArray[np.float64],
    *,
    counts: npt.NDArray[np.int64],
    populated: npt.NDArray[np.bool_],
    half_width: float,
) -> float | None:
    """Return the nadir's offset (deg) from a weighted quadratic fit near the minimum, or ``None`` if unresolvable."""
    fit_half_window = _FIT_HALF_WINDOW
    min_nadir_depth = 0.02
    filled = np.where(populated, curve, np.nan)
    if not np.isfinite(filled).any():
        return None
    order = np.flatnonzero(populated)
    min_bin = int(order[np.nanargmin(filled[order])])
    if min_bin <= order[0] or min_bin >= order[-1]:
        return None

    lo, hi = max(order[0], min_bin - fit_half_window), min(order[-1], min_bin + fit_half_window)
    window = np.arange(lo, hi + 1)
    window = window[populated[window]]
    if len(window) < 3:  # noqa: PLR2004
        return None

    centres = window - half_width + 0.5
    values = curve[window]
    weights = np.sqrt(counts[window].astype(float))
    convex = _convex_vertex(centres, values, weights)
    if convex is None:
        return None
    vertex, a, b, c = convex
    depth = float(np.nanmax(curve[populated]) - (c - b * b / (4 * a)))
    if depth < min_nadir_depth:
        return None
    return float(vertex)


def _convex_vertex(
    centres: npt.NDArray[np.float64], values: npt.NDArray[np.float64], weights: npt.NDArray[np.float64]
) -> tuple[float, float, float, float] | None:
    """Weighted parabola fit; return ``(vertex, a, b, c)`` when convex with the vertex in range, else None."""
    a, b, c = (float(coeff) for coeff in np.polyfit(centres, values, 2, w=weights))
    if a <= 0:
        return None
    vertex = -b / (2 * a)
    if vertex < centres.min() or vertex > centres.max():
        return None
    return vertex, a, b, c


def _own_corrections(pair_corrections: Mapping[str, list[float]]) -> dict[str, float]:
    """Return the turbines that take their own correction, each the aggregate of its resolved pairs.

    A turbine needs ``MIN_RESOLVED_PAIRS`` resolved pairs, so one marginal curve cannot set it; the
    rest take their neighbours' correction.
    """
    return {
        turbine: _aggregate(pairs) for turbine, pairs in pair_corrections.items() if len(pairs) >= MIN_RESOLVED_PAIRS
    }


def _farm_correction(pair_corrections: Mapping[str, list[float]], *, max_abs_deg: float = np.inf) -> float:
    """Return one correction for the whole farm: the aggregate of its resolved pairs, or zero.

    For a farm where fewer than ``MIN_RESOLVED_TURBINES`` turbines take their own correction. Shifting every
    turbine alike keeps the agreement between turbines that changepoints-v-consensus found. Several pairs shift
    the farm only when each sits within ``POOLED_TOLERANCE_DEG`` of their aggregate. A lone pair
    shifts it with a warning.

    :param max_abs_deg: a pair with a larger correction is left out: its nadir is too near the edge
        of the sector for the fit to see both sides of it
    """
    resolved = [correction for pairs in pair_corrections.values() for correction in pairs]
    pooled = [correction for correction in resolved if abs(correction) <= max_abs_deg]
    if not pooled:
        if resolved:
            logger.warning(
                "no wake-nadir shift: the nadir of each of the farm's %d resolved wake pair(s) is more than "
                "%.0f deg from the bearing, too near the edge of the sector to trust",
                len(resolved),
                max_abs_deg,
            )
        return 0.0
    farm = _aggregate(pooled)
    if len(pooled) == 1:
        logger.warning(
            "wake-nadir shift: one farm-wide shift of %.1f deg rests on a single wake pair; check its plot", farm
        )
        return farm
    spread = float(np.max(np.abs(circ_diff(np.array(pooled, dtype=float), farm))))
    if spread > POOLED_TOLERANCE_DEG:
        logger.warning(
            "no wake-nadir shift: the farm's %d wake pairs disagree, up to %.1f deg from their median of %.1f deg",
            len(pooled),
            spread,
            farm,
        )
        return 0.0
    logger.info("wake-nadir shift: one farm-wide shift of %.1f deg from %d wake pairs", farm, len(pooled))
    return farm


def _aggregate(pairs: list[float]) -> float:
    """Combine a turbine's pair corrections by their circular median."""
    return float(circ_median(np.array(pairs, dtype=float), range_360=False))


def _fill(layout: Layout, *, devices: list[str], resolved: dict[str, float]) -> dict[str, float]:
    """Return every device's correction: its own where resolved, else inherited, else zero."""
    out: dict[str, float] = {}
    for device in devices:
        if device in resolved:
            out[device] = resolved[device]
            continue
        neighbours = _nearest_resolved(layout, device=device, resolved=resolved)
        if neighbours:
            out[device] = float(circ_median(np.array([resolved[n] for n in neighbours]), range_360=False))
        else:
            out[device] = 0.0
    return out


def _nearest_resolved(layout: Layout, *, device: str, resolved: dict[str, float]) -> list[str]:
    """Return up to four resolved turbines nearest ``device``."""
    i = layout.index_of(device)
    ranked = sorted((float(layout.distance_m[i, layout.index_of(n)]), n) for n in resolved)
    return [n for _, n in ranked[:4]]
