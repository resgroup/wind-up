"""The toggle energy ratio's regression leg: its fitted reference, and the method run with it."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest

from benchmarking.synthetic import ColumnSchema
from tests.wind_up.record_states import counter_states
from wind_up.block_bootstrap import BootstrapResult, CellUncertainty
from wind_up.methods.toggle_energy_ratio import ToggleEnergyRatioMethod
from wind_up.methods.toggle_regression import (
    RegressionReference,
    effective_weights,
    inflate_bootstrap,
    regression_reference_total,
    ridge_weights,
)
from wind_up.subject import SubjectMeasurement, SubjectRecords

if TYPE_CHECKING:
    from pathlib import Path

_RATED_KW = 2300.0
_CYCLE = pd.Timedelta(hours=2)
_DATUM = pd.Timestamp("2026-01-01", tz="UTC")
_UPLIFT = 0.02
_COLUMNS = ColumnSchema(
    turbine="device_id",
    active_power="power",
    wind_speed="ws",
    wind_speed_sd="ws_sd",
    gen_rpm="rpm",
    availability="avail",
    nacelle_position="yaw",
)


def _campaign(n_refs: int, *, seed: int = 3, days: int = 28) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return a toggle campaign whose references each see the test turbine's wind through their own gain and noise."""
    rng = np.random.default_rng(seed)
    index = pd.date_range("2026-01-03", periods=6 * 24 * days, freq="10min", tz="UTC", name="timestamp")
    ws = 8.5 + 2.5 * np.sin(np.arange(len(index)) / 37.0) + np.cumsum(rng.normal(0, 0.25, len(index))) % 3
    toggle_on = np.asarray(((index - _DATUM) // pd.Timedelta(hours=1)) % 2 == 1)
    toggle_df = pd.DataFrame({"toggle_on": toggle_on, "toggle_off": ~toggle_on}, index=index)
    frames = []
    for i, name in enumerate(["T0", *[f"R{k}" for k in range(1, n_refs + 1)]]):
        local = ws * (1 + 0.02 * i) + rng.normal(0, 0.1 + 0.15 * i, len(index))
        power = np.clip(_RATED_KW * ((local - 3) / 9) ** 3, 0, _RATED_KW)
        if name == "T0":
            power = power * np.where(toggle_on, 1 + _UPLIFT, 1.0)
        yaw = 200.0 + 20 * np.sin(np.arange(len(index)) / 90.0) + rng.normal(0, 3, len(index))
        frames.append(
            pd.DataFrame(
                {"device_id": name, "power": power, "ws": local, "ws_sd": 1.0, "rpm": 1500.0, "avail": 600.0}
                | {"yaw": yaw},
                index=index,
            )
        )
    return pd.concat(frames), toggle_df


def _measure(
    scada: pd.DataFrame, toggle_df: pd.DataFrame, *, out_dir: Path | None = None, **options: object
) -> SubjectMeasurement:
    records = SubjectRecords.from_frame(
        counter_states(scada, columns=_COLUMNS), subject="T0", timing=toggle_df, turbine_col="device_id"
    )
    method = ToggleEnergyRatioMethod(bin_power="cycle", n_resamples=200, out_dir=out_dir, **options)  # type: ignore[arg-type]
    return method.measure(records, columns=_COLUMNS, toggle_cycle=_CYCLE, toggle_datum=_DATUM, rated_power_kw=_RATED_KW)


def test_ridge_weights_recover_and_shrink() -> None:
    rng = np.random.default_rng(0)
    design = rng.normal(size=(400, 3))
    target = design @ np.array([0.5, 2.0, -1.0])
    weights = np.ones(400)
    np.testing.assert_allclose(ridge_weights(design, target, weights, ridge=0.0), [0.5, 2.0, -1.0], atol=1e-9)
    shrunk = ridge_weights(design, target, weights, ridge=1.0)
    assert abs(shrunk[1]) < 2.0
    assert abs(shrunk[2]) < 1.0


def test_the_fit_spends_a_degree_of_freedom_per_weight_less_what_the_ridge_takes() -> None:
    rng = np.random.default_rng(0)
    design = rng.normal(size=(300, 6))
    weights = rng.uniform(1, 3, 300)
    assert effective_weights(design, weights, ridge=0.0) == pytest.approx(5.0)
    assert 0.0 < effective_weights(design, weights, ridge=1.0) < 5.0


def test_sigma_inflation_grows_with_the_weights_per_cycle() -> None:
    total = np.zeros(1)
    assert RegressionReference(total, 0, 0.0).sigma_inflation == 1.0
    assert RegressionReference(total, 1000, 0.0).sigma_inflation == 1.0
    assert RegressionReference(total, 1000, 100.0).sigma_inflation == pytest.approx(1 / 0.9)
    assert RegressionReference(total, 100, 90.0).sigma_inflation == pytest.approx(2.0)


def test_inflating_a_bootstrap_widens_its_sigmas_and_its_resamples_alike() -> None:
    draws = np.array([0.01, 0.03, np.nan, 0.02])
    cell = CellUncertainty(
        sigma=0.01, sigma_bootstrap=0.01, sigma_fallback=0.02, sigma_robust=0.01, frac_resamples_finite=0.75
    )
    result = BootstrapResult(n_blocks=5, cells={"overall": cell}, resamples={"overall": draws})
    assert inflate_bootstrap(result, 1.0) is result
    wider = inflate_bootstrap(result, 1.5)
    assert wider.cells["overall"].sigma == pytest.approx(0.015)
    assert wider.cells["overall"].frac_resamples_finite == 0.75
    np.testing.assert_allclose(wider.resamples["overall"], [0.005, 0.035, np.nan, 0.02])


def test_without_references_the_reference_is_the_cycle_mean() -> None:
    ids = np.repeat(np.arange(5), 4)
    power = np.arange(20, dtype=float)
    upgraded = np.tile([True, True, False, False], 5)
    baseline = ~upgraded
    baseline[-4:] = upgraded[-4:] = False
    total = regression_reference_total(
        test_pw=power,
        baseline=baseline,
        upgraded=upgraded,
        ids=ids,
        ref_power=np.zeros((20, 0)),
        ref_ok=np.zeros((20, 0), dtype=bool),
        regime_edges_kw=[],
        ridge=0.0,
    ).total
    np.testing.assert_allclose(total[:16], np.repeat([1.5, 5.5, 9.5, 13.5], 4))
    assert np.isnan(total[16:]).all()


def test_a_proportional_reference_explains_the_wind_within_a_cycle() -> None:
    rng = np.random.default_rng(1)
    n_cycles = 200
    ids = np.repeat(np.arange(n_cycles), 4)
    upgraded = np.tile([True, True, False, False], n_cycles)
    wind = rng.uniform(200, 1800, len(ids))
    power = wind * np.where(upgraded, 1.03, 1.0)
    total = regression_reference_total(
        test_pw=power,
        baseline=~upgraded,
        upgraded=upgraded,
        ids=ids,
        ref_power=(2.0 * wind)[:, None],
        ref_ok=np.ones((len(ids), 1), dtype=bool),
        regime_edges_kw=[],
        ridge=0.0,
    ).total
    uplift = (power[upgraded].sum() / total[upgraded].sum()) / (power[~upgraded].sum() / total[~upgraded].sum()) - 1
    block = (power[upgraded].sum() / power[~upgraded].sum()) - 1
    assert uplift == pytest.approx(0.03, abs=1e-3)
    assert abs(uplift - 0.03) < abs(block - 0.03)


def test_regression_leg_measures_the_uplift_more_tightly_than_the_block_leg(tmp_path: Path) -> None:
    scada, toggle_df = _campaign(4)
    block = _measure(scada[scada["device_id"] == "T0"], toggle_df)
    for covariates in ((), ("wind_speed", "direction")):
        out = _measure(
            scada, toggle_df, reference_leg="regression", regression_covariates=covariates, out_dir=tmp_path / "run"
        )
        assert out.sigma_overall is not None
        assert block.sigma_overall is not None
        assert out.sigma_overall < 0.7 * block.sigma_overall
        assert abs(out.p50_overall - _UPLIFT) < 4 * out.sigma_overall
    assert list((tmp_path / "run").rglob("*.csv"))


def test_regression_leg_takes_more_references_than_the_subset_search() -> None:
    scada, toggle_df = _campaign(10, days=42)
    with pytest.raises(ValueError, match="subset estimates"):
        _measure(scada, toggle_df)
    out = _measure(scada, toggle_df, reference_leg="regression")
    assert np.isfinite(out.p50_overall)
    assert out.sigma_overall is not None
    assert np.isfinite(out.sigma_overall)


def test_regression_leg_reads_no_more_than_its_cap_of_references() -> None:
    scada, toggle_df = _campaign(6, days=28)
    capped = _measure(scada, toggle_df, reference_leg="regression", regression_max_references=3)
    kept = scada[scada["device_id"].isin(["T0", "R1", "R2", "R3"])]
    first_three = _measure(kept, toggle_df, reference_leg="regression")
    every = _measure(scada, toggle_df, reference_leg="regression")
    assert capped.p50_overall == first_three.p50_overall
    assert capped.sigma_overall == first_three.sigma_overall
    assert capped.p50_overall != every.p50_overall


def test_the_cap_keeps_the_first_references_given_not_the_first_by_name() -> None:
    scada, toggle_df = _campaign(6, days=28)
    records = SubjectRecords.from_frame(
        counter_states(scada, columns=_COLUMNS), subject="T0", timing=toggle_df, turbine_col="device_id"
    )
    given = ["R6", "R5", "R4", "R3", "R2", "R1"]
    method = ToggleEnergyRatioMethod(
        bin_power="cycle", n_resamples=200, reference_leg="regression", regression_max_references=3
    )
    capped = method.measure(
        dataclasses.replace(records, candidate_references=given),
        columns=_COLUMNS,
        toggle_cycle=_CYCLE,
        toggle_datum=_DATUM,
        rated_power_kw=_RATED_KW,
    )
    last_three = _measure(
        scada[scada["device_id"].isin(["T0", "R4", "R5", "R6"])], toggle_df, reference_leg="regression"
    )
    first_three = _measure(
        scada[scada["device_id"].isin(["T0", "R1", "R2", "R3"])], toggle_df, reference_leg="regression"
    )
    assert capped.p50_overall == pytest.approx(last_three.p50_overall, rel=1e-9)  # the same fit, columns reordered
    assert capped.p50_overall != pytest.approx(first_three.p50_overall, rel=1e-6)


def test_a_reference_missing_from_one_state_adds_nothing_to_the_regression_leg() -> None:
    """Its signal is centred on the rows it has, so its on-minus-off contrast is zero: gaps are not read as wind."""
    rng = np.random.default_rng(0)
    n_cycles, per = 300, 12
    n = n_cycles * per
    ids = np.repeat(np.arange(n_cycles), per)
    on = np.tile(np.r_[np.zeros(6, dtype=bool), np.ones(6, dtype=bool)], n_cycles)
    wind = 1000 + 300 * np.sin(np.arange(n) / 40) + rng.normal(0, 60, n)
    test = wind * np.where(on, 1.02, 1.0) + rng.normal(0, 30, n)
    refs = np.column_stack([wind * 0.9 + rng.normal(0, 40, n), wind * 1.1 + rng.normal(0, 40, n)])

    def reference(ref_power: np.ndarray, ref_ok: np.ndarray) -> np.ndarray:
        return regression_reference_total(
            test_pw=test,
            baseline=~on,
            upgraded=on,
            ids=ids,
            ref_power=ref_power,
            ref_ok=ref_ok,
            regime_edges_kw=[],
            ridge=0.02,
        )[0]

    whole = np.ones((n, 2), dtype=bool)
    one_sided = whole.copy()
    one_sided[on, 1] = False
    np.testing.assert_allclose(reference(refs, one_sided), reference(refs[:, :1], whole[:, :1]), rtol=1e-9)
    assert not np.allclose(reference(refs, whole), reference(refs[:, :1], whole[:, :1]))


def test_a_reference_outage_costs_the_regression_leg_no_rows() -> None:
    scada, toggle_df = _campaign(2)
    holed = scada.copy()
    outage = (holed["device_id"] == "R1") & (holed.index < holed.index[0] + pd.Timedelta(days=7))
    holed.loc[outage, "power"] = np.nan
    whole = _measure(scada, toggle_df, reference_leg="regression")
    partial = _measure(holed, toggle_df, reference_leg="regression")
    assert whole.labeled_rows is not None
    assert partial.labeled_rows is not None
    assert partial.labeled_rows["used"].sum() == whole.labeled_rows["used"].sum()
    assert np.isfinite(partial.p50_overall)


@pytest.mark.parametrize(
    "options",
    [
        {"reference_leg": "other"},
        {"regression_covariates": ("pitch",)},
        {"regression_ridge": -0.1},
        {"regression_regimes": (0.6, 0.25)},
        {"regression_regimes": (-0.2, 0.5)},
        {"regression_regimes": (0.5, 1.5)},
        {"regression_regimes": (0.5, float("nan"))},
        {"regression_max_references": 0},
    ],
)
def test_bad_regression_options_are_refused(options: dict[str, object]) -> None:
    with pytest.raises(ValueError, match=r"reference_leg|regression_"):
        ToggleEnergyRatioMethod(**options)  # type: ignore[arg-type]
