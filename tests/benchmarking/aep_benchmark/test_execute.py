"""Tests for the AEP benchmark's truths and method records."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from benchmarking.aep_benchmark.draw import Draw, random_order_toggle_frame
from benchmarking.aep_benchmark.execute import method_record, truths
from benchmarking.campaigns.rollout import RolloutSite
from benchmarking.synthetic import HOT_COLUMNS
from benchmarking.synthetic.generator import generate_dataset
from benchmarking.synthetic.upgrades import ConstantCpChange
from wind_up import AnalysisSpec
from wind_up.analysis import AnalysisOutput

START = pd.Timestamp("2020-01-01", tz="UTC")
CHANGE = START + pd.Timedelta(days=2)
END = START + pd.Timedelta(days=4)
NAMES = ["T01", "T02", "T03"]
SITE = RolloutSite(
    name="tiny",
    coords={name: (57.0, -3.0 + 0.01 * i) for i, name in enumerate(NAMES)},
    rotor_diameter_m=82.0,
    rated_power_kw=2300.0,
    columns=HOT_COLUMNS,
    data_start=START,
    data_end=END,
)
DRAW = Draw(trial=("T01",), start=CHANGE, end=END, records_start=START, seed=0)
# Mean power per turbine; T01 runs at rated for the first day, where a Cp change does nothing.
POWER = {"T01": 1000.0, "T02": 500.0, "T03": 800.0}


def _scada() -> pd.DataFrame:
    index = pd.date_range(START, END, freq="10min", inclusive="left")
    frames = []
    for name in NAMES:
        power = np.full(len(index), POWER[name])
        if name == "T01":
            power[index < START + pd.Timedelta(days=1)] = 2300.0
            power[index >= END - pd.Timedelta(days=1)] = 2300.0
        frames.append(
            pd.DataFrame(
                {
                    HOT_COLUMNS.turbine: name,
                    HOT_COLUMNS.active_power: power,
                    HOT_COLUMNS.wind_speed: 8.0,
                    HOT_COLUMNS.wind_speed_sd: 0.8,
                    HOT_COLUMNS.gen_rpm: 1400.0,
                },
                index=index,
            )
        )
    return pd.concat(frames)


def _truths(frame: pd.DataFrame | None) -> dict:
    scada = _scada()
    upgrades = [ConstantCpChange(delta=0.1)]
    synthetic = generate_dataset(
        scada_df=scada,
        test_wtgs=["T01"],
        upgrades=upgrades,
        mode="prepost" if frame is None else "toggle",
        upgrade_timing=CHANGE if frame is None else frame,
        rated_power_kw=2300.0,
    ).synthetic_df
    return truths(scada, synthetic, site=SITE, names=NAMES, draw=DRAW, upgrades=upgrades, frame=frame)


def test_the_campaign_truth_counts_every_record_with_the_upgrade_on() -> None:
    out = _truths(None)
    gain = 0.1 * 1000.0 * 1.0  # region-2 fraction is 1 at 1000 kW to within rounding
    assert out["truth_campaign_changed"] == pytest.approx(gain / 1000.0, rel=1e-3)
    assert out["truth_campaign"] == pytest.approx(gain / (1000.0 + 2300.0), rel=1e-3)


def test_the_aep_truths_upgrade_every_turbine_over_every_record() -> None:
    out = _truths(None)
    trial_energy = 2 * 1000.0 + 2 * 2300.0
    assert out["truth_aep_trial"] == pytest.approx(2 * 100.0 / trial_energy, rel=1e-3)
    farm_gain = 2 * 100.0 + 4 * 50.0 + 4 * 80.0
    assert out["truth_aep_farm"] == pytest.approx(farm_gain / (trial_energy + 4 * 500.0 + 4 * 800.0), rel=1e-3)
    assert out["n_turbines"] == 3


def test_a_toggles_campaign_truth_is_over_its_on_records() -> None:
    frame = random_order_toggle_frame(CHANGE, CHANGE + pd.Timedelta(days=1), seed=1)
    out = _truths(frame)
    assert out["truth_campaign"] == pytest.approx(0.1, rel=1e-3)
    assert out["truth_aep_trial"] == pytest.approx(_truths(None)["truth_aep_trial"])


def test_how_representative_the_trial_is() -> None:
    out = _truths(None)
    farm_mean = (2 * 1000.0 + 2 * 2300.0 + 4 * 500.0 + 4 * 800.0) / 12
    assert out["trial_mean_power_ratio"] == pytest.approx(1650.0 / farm_mean)
    assert out["trial_mean_wind_speed_ratio"] == pytest.approx(1.0)


def test_a_method_record_says_whether_there_is_a_result() -> None:
    analysis = AnalysisSpec(name="a", changes="upgrade")
    measured = method_record(AnalysisOutput(analysis=analysis, campaign_uplift=0.03, campaign_sigma=0.01))
    assert (measured["status"], measured["campaign_uplift"], measured["aep_uplift"]) == ("ok", 0.03, None)
    per_turbine = pd.DataFrame({"turbine": ["T1"], "campaign_uplift": [np.nan]})
    empty = method_record(AnalysisOutput(analysis=analysis, per_turbine=per_turbine))
    assert empty["status"] == "no result"
    assert empty["per_turbine"] == [{"turbine": "T1", "campaign_uplift": None}]


def test_subjects_measured_one_by_one_are_combined_by_energy() -> None:
    analysis = AnalysisSpec(name="a", changes="upgrade")
    per_turbine = pd.DataFrame(
        {
            "turbine": ["T1", "T2", "T3"],
            "campaign_uplift": [0.02, 0.04, 0.5],
            "campaign_sigma": [0.01, 0.02, 0.1],
            "placebo": [False, False, True],
        }
    )
    energy = {"T1": 300.0, "T2": 100.0}
    record = method_record(AnalysisOutput(analysis=analysis, per_turbine=per_turbine), energy=energy)
    assert (record["status"], record["campaign_from"]) == ("ok", "per_turbine")
    assert record["campaign_uplift"] == pytest.approx(0.025)
    assert record["campaign_sigma"] == pytest.approx((0.0075**2 + 0.005**2) ** 0.5)
    missing = per_turbine.assign(campaign_uplift=[0.02, np.nan, 0.5])
    assert method_record(AnalysisOutput(analysis=analysis, per_turbine=missing), energy=energy)["status"] == "no result"
    given = AnalysisOutput(analysis=analysis, per_turbine=per_turbine, campaign_uplift=0.03)
    assert method_record(given, energy=energy)["campaign_from"] == "method"


def test_the_trial_turbines_energy_with_the_upgrade_on_is_recorded() -> None:
    assert _truths(None)["trial_on_energy"] == {"T01": pytest.approx(144 * 1000.0 + 144 * 2300.0)}
