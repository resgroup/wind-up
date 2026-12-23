"""Run one cell: inject the upgrade, run the methods through ``wind_up.run``, score against the truths."""

from __future__ import annotations

import logging
import math
import time
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

import wind_up
from benchmarking.aep_benchmark.cells import EXPECTED_UPLIFT, Cell, Settings, upgrade_callables
from benchmarking.aep_benchmark.draw import (
    TIMEBASE,
    TOGGLE_CYCLE,
    Draw,
    cell_seed,
    draw_cell,
    random_order_toggle_frame,
)
from benchmarking.baselines.hot_context import hot_turbine_type
from benchmarking.baselines.naive_ratio import NaiveRatioMethod
from benchmarking.baselines.prepost_matrix.execute import (
    SITES,
    _read_scada,
    _site_reanalysis,
    _site_scada_path,
    site_operating_state,
)
from benchmarking.campaigns.composed import wind_up_method
from benchmarking.campaigns.rollout import centroid
from benchmarking.synthetic.generator import generate_dataset
from benchmarking.synthetic.ground_truth import true_farm_uplift
from benchmarking.synthetic.sources.hill_of_towie import long_to_wind_up_format
from wind_up import AnalysisSpec, Change, WindFarmFacts
from wind_up.facts import Reanalysis
from wind_up.methods import BinnedPowerCurveMethod
from wind_up.methods.toggle_energy_ratio import ToggleEnergyRatioMethod
from wind_up.northing_step import northed_records

if TYPE_CHECKING:
    from collections.abc import Mapping
    from pathlib import Path

    from benchmarking.campaigns.rollout import RolloutSite
    from wind_up.analysis import AnalysisOutput
    from wind_up.method import Method

logger = logging.getLogger(__name__)

UPGRADE = "upgrade"
BINNED = "binned_power_curve"
ERA5 = "ERA5"
METHOD_DIRNAME = "methods"
BINNED_OPTIONS: dict[str, Any] = {
    "years_for_lt_distribution": 5,
    "years_for_detrend": 3,
    "ws_bin_width": 1.0,
    "reanalysis_method": "node_with_best_ws_corr",
    "require_ref_wake_free": False,
}
SENVION_TURBINE_TYPE = {
    "turbine_type": "Senvion",
    "normal_operation_pitch_range": (-10, 40),
    "normal_operation_genrpm_range": (800, 2000),
}
# The columns of a method's per-reference rows a record keeps.
PER_REFERENCE_KEPT = ("subject", "test_wtg", "ref", "reference", "report", "uplift_frc", "unc_one_sigma_frc")
_ROUND = 8


def describe_cell(cell: Cell, *, settings: Settings) -> dict[str, Any]:
    """Return ``cell``'s draw as record fields, without running anything."""
    draw = draw_cell(cell, settings=settings)
    return {
        "trial": list(draw.trial),
        "campaign_start": str(draw.start),
        "campaign_end": str(draw.end),
        "records_start": str(draw.records_start),
        "draw_seed": draw.seed,
    }


def execute_cell(cell: Cell, *, detail_dir: Path, cell_dir: Path, settings: Settings) -> dict[str, Any]:
    """Run ``cell`` and return its record fields: the truths, and each method's estimates, time and warnings.

    Reads the site's SCADA from the detail directory's ``sources/`` and its reanalysis from the cache.
    Northing is found once; the binned power curve gets the facts with the offsets, the other methods
    the same facts with the north-calibrated direction among the records.
    """
    site = SITES[cell.site]()
    draw = draw_cell(cell, settings=settings)
    names = [t for t in site.coords if t not in site.excluded]
    scada = _read_scada(_site_scada_path(detail_dir, cell.site), start=draw.records_start, end=draw.end)
    scada = scada[scada[site.columns.turbine].isin(names)]
    scada, states = site_operating_state(cell.site, scada)

    timing, frame = _timing(cell, draw=draw, settings=settings)
    upgrades = upgrade_callables(cell.upgrade, rated_power_kw=site.rated_power_kw)
    synthetic = generate_dataset(
        scada_df=scada,
        test_wtgs=list(draw.trial),
        upgrades=upgrades,
        mode=cell.mode,  # type: ignore[arg-type]
        upgrade_timing=draw.start if frame is None else frame,
        rated_power_kw=site.rated_power_kw,
        columns=site.columns,
    ).synthetic_df
    record: dict[str, Any] = truths(scada, synthetic, site=site, names=names, draw=draw, upgrades=upgrades, frame=frame)

    facts = WindFarmFacts(
        records=synthetic,
        columns=site.columns,
        timebase=TIMEBASE,
        turbines=_turbines(site, names),
        changes=[
            Change(
                name=UPGRADE,
                kind="modification",
                turbines=draw.trial,
                timing=timing,
                toggle_cycle=None if frame is None else TOGGLE_CYCLE,
                toggle_datum=None if frame is None else draw.start,
                expected_uplift=EXPECTED_UPLIFT,
            )
        ],
        operating_states=states,
        reanalysis=[_reanalysis(site)],
    )
    start = time.perf_counter()
    northed = wind_up.run(facts, [], methods=[])
    record["northing_s"] = time.perf_counter() - start
    record["north_offsets"] = [
        {"turbine": turbine, "start": str(start_), "offset": float(offset)}
        for turbine, start_, offset in northed.facts.north_offsets
    ]
    record["run_warnings"] = _warnings(northed.warnings)
    record["methods"] = {}
    with_direction = replace(northed.facts, records=northed_records(northed.facts))
    for method, analysis in _methods(cell, site=site, cell_dir=cell_dir):
        start = time.perf_counter()
        method_facts = northed.facts if method.name == BINNED else with_direction
        result = wind_up.run(method_facts, [analysis], methods=[method])
        entry: dict[str, Any] = {"wall_time_s": time.perf_counter() - start}
        if method.name in result.failures:
            entry |= {"status": "failed", "error": result.failures[method.name]}
        else:
            (output,) = result.outputs[method.name]
            entry |= method_record(output, energy=record["trial_on_energy"])
        record["methods"][method.name] = entry
        logger.info("%s %s: %s in %.0f s", cell.cell_id, method.name, entry["status"], entry["wall_time_s"])
    return record


def _timing(cell: Cell, *, draw: Draw, settings: Settings) -> tuple[Any, pd.DataFrame | None]:
    """Return the modification's timing and, for a toggle, the frame of its states."""
    if cell.mode == "prepost":
        return draw.start, None
    frame = random_order_toggle_frame(draw.start, draw.end, seed=cell_seed(cell, master_seed=settings.master_seed))
    return [(draw.start, frame)], frame


def _turbines(site: RolloutSite, names: list[str]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "name": names,
            "latitude": [site.coords[t][0] for t in names],
            "longitude": [site.coords[t][1] for t in names],
            "rated_power_kw": site.rated_power_kw,
            "rotor_diameter_m": site.rotor_diameter_m,
        }
    )


def _reanalysis(site: RolloutSite) -> Reanalysis:
    latitude, longitude = centroid(dict(site.coords))
    return Reanalysis(name=ERA5, latitude=latitude, longitude=longitude, records=_site_reanalysis(site))


def _methods(cell: Cell, *, site: RolloutSite, cell_dir: Path) -> list[tuple[Method, AnalysisSpec]]:
    """Return each method ``cell`` runs with the analysis it answers.

    The binned power curve reports the AEP and campaign uplifts; the others the campaign uplift.
    """
    out_dir = cell_dir / METHOD_DIRNAME
    both = AnalysisSpec(name=cell.cell_id, changes=UPGRADE, report=("aep", "campaign"))
    campaign = AnalysisSpec(name=cell.cell_id, changes=UPGRADE, report="campaign")
    kwargs: dict[str, Any] = {"turbine_type": SENVION_TURBINE_TYPE}
    if cell.site == "hot":
        kwargs = {"turbine_type": hot_turbine_type(), "to_v0_records": long_to_wind_up_format}
    methods: list[tuple[Method, AnalysisSpec]] = [
        (
            BinnedPowerCurveMethod(
                name=BINNED,
                options=BINNED_OPTIONS,
                site_name=site.name,
                out_dir=out_dir / BINNED,
                save_plots=False,
                **kwargs,
            ),
            both,
        )
    ]
    if cell.mode == "toggle":
        methods.append((ToggleEnergyRatioMethod(out_dir=out_dir / "toggle_energy_ratio"), campaign))
    else:
        power_model = wind_up_method(out_dir=out_dir / "power_model", screen_cache={}, era5_label=ERA5)
        params = {**power_model.model_params, "n_jobs": 1}  # type: ignore[attr-defined]
        single = replace(power_model, name="power_model", save_plots=False, model_params=params)  # type: ignore[type-var]
        methods.append((single, campaign))
    methods.append((NaiveRatioMethod(out_dir=out_dir / "naive_ratio"), campaign))
    return methods


# --- truths ------------------------------------------------------------------------------------


def truths(
    original: pd.DataFrame,
    synthetic: pd.DataFrame,
    *,
    site: RolloutSite,
    names: list[str],
    draw: Draw,
    upgrades: list,
    frame: pd.DataFrame | None,
) -> dict[str, Any]:
    """Return a cell's ground truths and how representative its trial turbines are.

    Each truth is synthetic energy over original energy, less one, over records finite on both sides:

    - ``truth_campaign``: the trial turbines over every record with the upgrade on;
    - ``truth_campaign_changed``: the same over the records the upgrade changed alone;
    - ``truth_aep_farm``: every turbine carrying the upgrade from the first record, over every record;
    - ``truth_aep_trial``: the same over the trial turbines.

    ``trial_on_energy`` is each trial turbine's original energy over its records with the upgrade on,
    in kW records.

    :param original: the SCADA before the upgrade
    :param synthetic: the SCADA the methods get
    :param names: every turbine in the records
    :param frame: the toggle frame; ``None`` for a prepost campaign
    """
    columns = site.columns
    turbine = original[columns.turbine]
    on = (
        np.asarray(original.index >= draw.start)
        if frame is None
        else frame["toggle_on"].reindex(original.index, fill_value=False).to_numpy(dtype=bool)
    )
    campaign_masks = {t: on[(turbine == t).to_numpy()] for t in draw.trial}
    everywhere = generate_dataset(
        scada_df=original,
        test_wtgs=names,
        upgrades=upgrades,
        mode="prepost",
        upgrade_timing=original.index.min(),
        rated_power_kw=site.rated_power_kw,
        columns=columns,
    ).synthetic_df
    whole = {t: np.ones(int((turbine == t).sum()), dtype=bool) for t in names}

    def uplift(frame_: pd.DataFrame, turbines: list[str], masks: dict | None) -> float:
        return true_farm_uplift(frame_, original, test_wtgs=turbines, masks=masks, columns=columns)

    power = original[columns.active_power]
    speed = original[columns.wind_speed]
    is_trial = turbine.isin(draw.trial)
    on_energy = {
        t: float(np.nansum(power[(turbine == t).to_numpy()].to_numpy(dtype=float)[campaign_masks[t]]))
        for t in draw.trial
    }
    return {
        "trial_on_energy": on_energy,
        "truth_campaign": uplift(synthetic, list(draw.trial), campaign_masks),
        "truth_campaign_changed": uplift(synthetic, list(draw.trial), None),
        "truth_aep_farm": uplift(everywhere, names, whole),
        "truth_aep_trial": uplift(everywhere, list(draw.trial), whole),
        "n_turbines": len(names),
        "record_years": float((original.index.max() - original.index.min()) / pd.Timedelta(days=365.25)),
        "trial_mean_power_ratio": float(power[is_trial].mean() / power.mean()),
        "trial_mean_wind_speed_ratio": float(speed[is_trial].mean() / speed.mean()),
    }


# --- what a method gave ------------------------------------------------------------------------


def method_record(output: AnalysisOutput, *, energy: Mapping[str, float] | None = None) -> dict[str, Any]:
    """Return a method's output as record fields; ``status`` is ``no result`` when it gave no finite uplift.

    A method that measured every subject and gave no campaign uplift for them together gets the mean
    of the subjects' uplifts weighted by ``energy``, with the sigma of independent subjects where each
    has one; ``campaign_from`` then says ``per_turbine``.

    :param energy: each subject's energy weight
    """
    estimates = {
        name: _number(getattr(output, name))
        for name in ("campaign_uplift", "campaign_sigma", "aep_uplift", "aep_sigma")
    }
    campaign_from = "method"
    if estimates["campaign_uplift"] is None and energy:
        combined = _combined(output.per_turbine, energy=energy)
        if combined is not None:
            estimates["campaign_uplift"], estimates["campaign_sigma"] = combined
            campaign_from = "per_turbine"
    measured = estimates["campaign_uplift"] is not None or estimates["aep_uplift"] is not None
    plans = output.plans or {}
    return {
        "status": "ok" if measured else "no result",
        **estimates,
        "campaign_from": campaign_from,
        "per_turbine": _rows(output.per_turbine),
        "per_reference": _rows(output.per_reference, keep=PER_REFERENCE_KEPT),
        "references": {subject: list(plan.power_references) for subject, plan in plans.items()},
        "plans": {
            subject: {"start": str(plan.start), "end": str(plan.end), "pre_days": plan.pre / pd.Timedelta(days=1)}
            for subject, plan in plans.items()
        },
        "warnings": _warnings(output.warnings),
    }


def _combined(per_turbine: pd.DataFrame | None, *, energy: Mapping[str, float]) -> tuple[float, float | None] | None:
    """Return the energy-weighted campaign uplift of the subjects and its sigma, or None unless all are measured."""
    if per_turbine is None or "campaign_uplift" not in per_turbine:
        return None
    rows = per_turbine[per_turbine["turbine"].isin(list(energy))]
    if "placebo" in rows:
        rows = rows[~rows["placebo"].astype(bool)]
    rows = rows.set_index("turbine")
    uplifts = pd.to_numeric(rows["campaign_uplift"], errors="coerce")
    total = sum(energy.values())
    if set(rows.index) != set(energy) or not np.isfinite(uplifts).all() or total <= 0:
        return None
    weights = pd.Series(energy).reindex(rows.index) / total
    sigmas = pd.to_numeric(rows.get("campaign_sigma", pd.Series(np.nan, index=rows.index)), errors="coerce")
    sigma = float(np.sqrt(((weights * sigmas) ** 2).sum())) if np.isfinite(sigmas).all() else None
    return round(float((weights * uplifts).sum()), _ROUND), None if sigma is None else round(sigma, _ROUND)


def _number(value: object) -> float | None:
    number = float(value)  # type: ignore[arg-type]
    return round(number, _ROUND) if math.isfinite(number) else None


def _rows(frame: pd.DataFrame | None, *, keep: tuple[str, ...] | None = None) -> list[dict[str, Any]]:
    if frame is None:
        return []
    if keep is not None:
        frame = frame[[c for c in frame.columns if c in keep]]
    return [
        {
            str(key): (None if isinstance(value, float) and not math.isfinite(value) else value)
            for key, value in row.items()
        }
        for row in frame.to_dict("records")
    ]


def _warnings(warnings: Any) -> list[dict[str, Any]]:  # noqa: ANN401
    return [{"severity": w.severity, "step": w.step, "turbine": w.turbine, "message": w.message} for w in warnings]
