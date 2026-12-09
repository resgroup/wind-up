"""Step 1 input-data plots: every turbine and every record provided, before anything is chosen.

The analyst reviews these to confirm the data is fit for purpose and to define exclusions and the
operating-state labels. They are drawn before the test turbine's span or references are chosen, so
nothing is cut: no exclusion, change window or span is applied. The per-run plots in a run's
``01_changes`` folder show the same things for the test turbine and its references over the span.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import pandas as pd

from wind_up.diagnostics.context import infer_timebase
from wind_up.diagnostics.coverage import weekly_coverage
from wind_up.diagnostics.curves import monthly_power_factor
from wind_up.diagnostics.ops_relationships import ALL_TURBINES, plot_ops_relationships
from wind_up.diagnostics.style import apply_grid, save_fig, series_style

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

    from wind_up.schema import ColumnSchema

logger = logging.getLogger(__name__)

_KEPT = " (power > 0, fully available)"


def write_input_data_plots(
    scada_df: pd.DataFrame,
    *,
    columns: ColumnSchema,
    out_dir: Path,
    changeovers: Mapping[str, Sequence[pd.Timestamp]] | None = None,
    rated_power_kw: float | None = None,
    per_turbine_plots: bool = True,
) -> list[Path]:
    """Write the farm-wide input-data plots for every turbine in ``scada_df`` and return their paths.

    One operating-relationships figure per turbine, and the power factor and data coverage of every
    turbine over the whole record. A plot whose signal is absent is skipped.

    :param scada_df: long-format source-native SCADA, indexed by timestamp
    :param columns: the schema ``scada_df`` is keyed by
    :param out_dir: the folder written to
    :param changeovers: each turbine's changeover dates, marked on its operating-relationships figure
    :param rated_power_kw: the turbines' rated power, for the capacity factor under the power factor; without it
        the monthly mean power is drawn instead
    :param per_turbine_plots: one operating-relationships figure per turbine; when False, one figure of every
        turbine's records together, ``ops_relationships_all_turbines.png``, without changeovers
    """
    changeovers = changeovers or {}
    out_dir.mkdir(parents=True, exist_ok=True)
    index = pd.DatetimeIndex(pd.unique(scada_df.index)).sort_values()
    timebase = infer_timebase(index)
    turbines = sorted(str(t) for t in pd.unique(scada_df[columns.turbine]))
    by_turbine = {t: scada_df[scada_df[columns.turbine].astype(str) == t] for t in turbines}

    figures: dict[str, tuple[pd.DataFrame, Sequence[pd.Timestamp], str | None]] = (
        {t: (rows, changeovers.get(t, ()), None) for t, rows in by_turbine.items()}
        if per_turbine_plots
        else {ALL_TURBINES: (scada_df, (), f"All turbines: operating relationships over time, {_period(index)}{_KEPT}")}
    )
    written: list[Path] = []
    for turbine, (rows, marked, title) in figures.items():
        path = plot_ops_relationships(
            rows,
            turbine=turbine,
            columns=columns,
            timebase=timebase,
            out_dir=out_dir,
            title=title,
            changeovers=marked,
        )
        if path is not None:
            written.append(path)
    written.append(_plot_coverage(by_turbine, columns=columns, index=index, timebase=timebase, out_dir=out_dir))
    if columns.reactive_power is not None and columns.reactive_power in scada_df.columns:
        written.append(
            _plot_power_factor(by_turbine, columns=columns, index=index, out_dir=out_dir, rated_power_kw=rated_power_kw)
        )
    logger.info("Wrote %d input-data plots for %d turbines to %s", len(written), len(turbines), out_dir)
    return written


def _aligned(rows: pd.DataFrame, col: str, *, index: pd.DatetimeIndex) -> pd.Series:
    """One turbine's ``col`` on the farm's whole index, NaN where it has no record."""
    series = pd.Series(rows[col].to_numpy(dtype=float), index=pd.DatetimeIndex(rows.index))
    return series[~series.index.duplicated()].reindex(index)


def _period(index: pd.DatetimeIndex) -> str:
    return f"{index.min():%Y-%m-%d} to {index.max():%Y-%m-%d}"


def _plot_coverage(
    by_turbine: dict[str, pd.DataFrame],
    *,
    columns: ColumnSchema,
    index: pd.DatetimeIndex,
    timebase: pd.Timedelta,
    out_dir: Path,
) -> Path:
    """Weekly coverage of each turbine's active power over the whole record."""
    fig, ax = plt.subplots(figsize=(14, 6))
    for position, (turbine, rows) in enumerate(by_turbine.items()):
        present = _aligned(rows, columns.active_power, index=index).notna()
        weekly = weekly_coverage(present, timebase=timebase)
        colour, dash = series_style(position)
        ax.plot(weekly.index.to_numpy(), weekly.to_numpy(), linewidth=1.0, label=turbine, color=colour, linestyle=dash)
    ax.set_ylim(0, 105)
    ax.set_xlabel("date")
    ax.set_ylabel(f"weekly {columns.active_power} coverage [%]")
    ax.set_title(f"input data coverage, every turbine, {_period(index)} (all data provided)")
    apply_grid(ax)
    ax.legend(ncol=2, fontsize="small", loc="lower left")
    path = out_dir / "input_data_coverage.png"
    save_fig(fig, path)
    return path


def monthly_capacity_factor(active: pd.Series, *, rated_power_kw: float) -> pd.Series:
    """Monthly mean active power over the records present, as a fraction of ``rated_power_kw``."""
    return active.resample("MS").mean() / rated_power_kw


def _plot_power_factor(
    by_turbine: dict[str, pd.DataFrame],
    *,
    columns: ColumnSchema,
    index: pd.DatetimeIndex,
    out_dir: Path,
    rated_power_kw: float | None,
) -> Path:
    """Monthly active-power-weighted power factor of each turbine over the whole record, its capacity factor below."""
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(14, 10), sharex=True, layout="constrained")
    for position, (turbine, rows) in enumerate(by_turbine.items()):
        active = _aligned(rows, columns.active_power, index=index)
        reactive = _aligned(rows, columns.reactive_power, index=index)  # type: ignore[arg-type]  # checked by caller
        if rated_power_kw is None:
            output = active.resample("MS").mean()
        else:
            output = monthly_capacity_factor(active, rated_power_kw=rated_power_kw)
        colour, dash = series_style(position)
        style = {"linewidth": 1.0, "marker": ".", "markersize": 3, "color": colour, "linestyle": dash}
        monthly = monthly_power_factor(active, reactive)
        top.plot(monthly.index.to_numpy(), monthly.to_numpy(), label=turbine, **style)
        bottom.plot(output.index.to_numpy(), output.to_numpy(), **style)
    top.set_ylabel("power factor (active-power-weighted monthly mean)")
    top.set_title(f"power factor over time, every turbine, {_period(index)} (all data provided)")
    top.legend(ncol=2, fontsize="small", loc="lower left")
    if rated_power_kw is None:
        bottom.set_ylabel(f"monthly mean {columns.active_power}")
        bottom.set_title("mean power over the records present")
    else:
        bottom.set_ylabel("capacity factor")
        bottom.set_title(f"capacity factor: monthly mean power over the records present / {rated_power_kw:g} kW")
    bottom.set_xlabel("date")
    for ax in (top, bottom):
        apply_grid(ax)
    path = out_dir / "power_factor.png"
    save_fig(fig, path)
    return path
