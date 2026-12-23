"""The benchmark's tables: per method and group of cells, bias, spread, coverage, missing results and run time."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from pathlib import Path

# What is scored: the estimate and sigma fields of a method's entry, and the cell's truth it is compared with.
SCORED = {
    "campaign": ("campaign_uplift", "campaign_sigma", "truth_campaign"),
    "aep_farm": ("aep_uplift", "aep_sigma", "truth_aep_farm"),
    "aep_trial": ("aep_uplift", "aep_sigma", "truth_aep_trial"),
}
CELL_KEYS = ("cell_id", "draw_id", "site", "mode", "upgrade", "months", "arm")
GROUPINGS: dict[str, tuple[str, ...]] = {
    "by_shape": ("mode", "upgrade", "months"),
    "by_site_and_shape": ("site", "mode", "upgrade", "months"),
    "by_mode": ("mode",),
}
# Two-sided normal quantile of the stated interval.
INTERVAL = 0.90
INTERVAL_Z = 1.6448536269514722
PP = 100.0


def scores(records: list[dict[str, Any]]) -> pd.DataFrame:
    """Return one row per cell, method and scored uplift: the truth, the estimate, its sigma and the error.

    A method that reports no AEP uplift has no AEP rows. A failed cell or method, or one with no finite
    estimate, has rows with no estimate. Uplifts are fractions.
    """
    rows = []
    for record in records:
        key = {name: record.get(name) for name in CELL_KEYS}
        for method, entry in (record.get("methods") or {}).items():
            for scored, (estimate_field, sigma_field, truth_field) in SCORED.items():
                if scored != "campaign" and entry.get("aep_uplift") is None and method != "binned_power_curve":
                    continue
                estimate, sigma, truth = entry.get(estimate_field), entry.get(sigma_field), record.get(truth_field)
                rows.append(
                    {
                        **key,
                        "method": method,
                        "scored": scored,
                        "status": entry.get("status"),
                        "truth": truth,
                        "estimate": estimate,
                        "sigma": sigma,
                        "error": None if estimate is None or truth is None else estimate - truth,
                        "wall_time_s": entry.get("wall_time_s"),
                    }
                )
    frame = pd.DataFrame(rows)
    for column in ("truth", "estimate", "sigma", "error", "wall_time_s"):
        if column in frame:
            frame[column] = pd.to_numeric(frame[column], errors="coerce")
    return frame


def summary(scored: pd.DataFrame, *, by: tuple[str, ...]) -> pd.DataFrame:
    """Return, per method, scored uplift and ``by`` group, the figures of merit in percentage points.

    ``bias_pp`` is the mean error and ``bias_se_pp`` its standard error from the means of the campaign
    draws, since cells of one draw share turbines and dates; ``spread_pp`` the standard deviation of
    the error; ``coverage`` the share of truths inside the stated interval of :data:`INTERVAL`;
    ``no_result`` the share of cells with no estimate.
    """
    rows = []
    for group_key, group in scored.groupby(["method", "scored", *by], sort=True, dropna=False):
        measured = group.dropna(subset=["error"])
        error = measured["error"].to_numpy(dtype=float) * PP
        draw_means = measured.groupby("draw_id")["error"].mean().to_numpy(dtype=float) * PP
        with_sigma = measured[measured["sigma"] > 0]
        inside = (with_sigma["error"].abs() <= INTERVAL_Z * with_sigma["sigma"]).to_numpy(dtype=bool)
        rows.append(
            {
                **dict(zip(("method", "scored", *by), group_key, strict=True)),
                "cells": len(group),
                "draws": group["draw_id"].nunique(),
                "no_result": 1.0 - len(measured) / len(group),
                "truth_pp": float(measured["truth"].mean() * PP) if len(measured) else np.nan,
                "bias_pp": float(error.mean()) if len(error) else np.nan,
                "bias_se_pp": float(draw_means.std(ddof=1) / np.sqrt(len(draw_means)))
                if len(draw_means) > 1
                else np.nan,
                "spread_pp": float(error.std(ddof=1)) if len(error) > 1 else np.nan,
                "rmse_pp": float(np.sqrt((error**2).mean())) if len(error) else np.nan,
                "sigma_pp": float(with_sigma["sigma"].median() * PP) if len(with_sigma) else np.nan,
                "coverage": float(inside.mean()) if len(inside) else np.nan,
                "median_time_s": float(group["wall_time_s"].median()),
            }
        )
    return pd.DataFrame(rows)


def write_tables(records: list[dict[str, Any]], *, out_dir: Path) -> Path:
    """Write ``scores.csv``, one CSV per grouping of :data:`GROUPINGS` and ``summary.md`` into ``out_dir``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    scored = scores(records)
    scored.to_csv(out_dir / "scores.csv", index=False)
    lines = [
        "# AEP benchmark tables",
        "",
        f"{len(records)} cells finished, {sum(r.get('status') == 'failed' for r in records)} failed. "
        f"Uplifts in percentage points; coverage is of the stated {INTERVAL:.0%} interval.",
    ]
    if scored.empty:
        (out_dir / "summary.md").write_text("\n".join(lines) + "\n")
        return out_dir
    for name, by in GROUPINGS.items():
        table = summary(scored, by=by)
        table.to_csv(out_dir / f"{name}.csv", index=False)
        lines += ["", f"## {name.replace('_', ' ')}", "", table.round(3).to_markdown(index=False)]
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n")
    return out_dir
