"""Tests for the northing step: discovering and applying each turbine's north offsets."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest

from benchmarking.synthetic import HOT_COLUMNS
from wind_up import northing_step
from wind_up.change import Change
from wind_up.circular_math import circ_diff
from wind_up.facts import Reanalysis, WindFarmFacts
from wind_up.labels import NORTHING, Label
from wind_up.layout import Layout
from wind_up.northing_step import (
    ERA5_WD_COL,
    NORTH_TABLE_YAML,
    _usable_masks,
    discover_north_offsets,
    era5_direction,
    north_scada,
    northed_records,
    northing_rows,
)
from wind_up.operating_state import VALID_NORTHING_COL

if TYPE_CHECKING:
    from pathlib import Path

_COLUMNS = HOT_COLUMNS
_TURBINES = ("T01", "T02", "T03", "T04")
_START = pd.Timestamp("2018-01-01", tz="UTC")
_RATED = 2300.0


def _index(days: int = 120) -> pd.DatetimeIndex:
    return pd.date_range(start=_START, periods=days * 144, freq="600s", tz="UTC")


def _scada(
    index: pd.DatetimeIndex, offsets: dict[str, list[tuple[pd.Timestamp, float]]]
) -> tuple[pd.DataFrame, np.ndarray]:
    """Long SCADA whose turbines report the site direction minus their own north offset."""
    rng = np.random.default_rng(0)
    site_wd = np.cumsum(rng.normal(0.0, 2.0, len(index))) % 360.0
    frames = []
    for i, turbine in enumerate(_TURBINES):
        applied = np.full(len(index), offsets[turbine][0][1], dtype=float)
        for when, value in offsets[turbine][1:]:
            applied[index >= when] = value
        scatter = np.random.default_rng(10 + i).normal(0.0, 6.0, len(index))
        frames.append(
            pd.DataFrame(
                {
                    _COLUMNS.turbine: turbine,
                    _COLUMNS.active_power: 1200.0,
                    _COLUMNS.active_power_min: 1100.0,
                    _COLUMNS.wind_speed: 9.0,
                    _COLUMNS.wind_speed_sd: 1.0,
                    _COLUMNS.gen_rpm: 1500.0,
                    _COLUMNS.availability: 600.0,
                    _COLUMNS.nacelle_position: (site_wd + scatter - applied) % 360.0,
                },
                index=index,
            )
        )
    return pd.concat(frames), site_wd


def _spread_across_turbines(directions: np.ndarray) -> float:
    """Median absolute disagreement between each turbine's direction and the first turbine's."""
    reference = np.repeat(directions[:, [0]], directions.shape[1], axis=1)
    return float(np.nanmedian(np.abs(circ_diff(directions, reference))))


def _northed(frame: pd.DataFrame, turbine: str) -> np.ndarray:
    rows = frame[frame[_COLUMNS.turbine] == turbine]
    return rows[_COLUMNS.northed("nacelle_position")].to_numpy(dtype=float)


def _waked_scada(
    *, residual_deg: float, rows: int = 8000, seed: int = 0
) -> tuple[pd.DataFrame, pd.DatetimeIndex, np.ndarray, Layout]:
    """Two turbines where A wakes B; both report the true wind carrying a constant ``residual_deg``.

    B's power and wind speed reach their nadir at the geometric nadir, so wake-nadir-shift can read
    the residual back off the wake and null it. Reanalysis equals the reported direction, so reanalysis-anchor
    leaves the residual in place and only wake-nadir-shift can remove it.
    """
    layout = Layout.from_frame(
        pd.DataFrame(
            {"name": ["A", "B"], "latitude": [55.0, 55.0], "longitude": [-0.0064, 0.0], "rotor_diameter_m": 82.0}
        )
    )
    beta = float(layout.bearing_deg[layout.index_of("B"), layout.index_of("A")])
    rng = np.random.default_rng(seed)
    true_a = beta + rng.uniform(-25.0, 25.0, size=rows)
    deficit = np.exp(-0.5 * (circ_diff(true_a, beta) / 3.0) ** 2)
    index = pd.date_range(start=_START, periods=rows, freq="600s", tz="UTC")
    reported = (true_a + residual_deg) % 360.0
    power = {"A": np.full(rows, 1000.0), "B": 1000.0 * (1.0 - 0.4 * deficit)}
    wind_speed = {"A": np.full(rows, 9.0), "B": 9.0 * (1.0 - 0.15 * deficit)}
    frames = [
        pd.DataFrame(
            {
                _COLUMNS.turbine: name,
                _COLUMNS.active_power: power[name],
                _COLUMNS.wind_speed: wind_speed[name],
                _COLUMNS.wind_speed_sd: 1.0,
                _COLUMNS.availability: 600.0,
                _COLUMNS.nacelle_position: reported,
            },
            index=index,
        )
        for name in ("A", "B")
    ]
    return pd.concat(frames), index, true_a, layout


class TestWakeNadirShiftInTheHarness:
    """The harness builds power, wind speed and a layout, so wake-nadir-shift runs on discovery."""

    def test_wake_nadir_shift_recovers_an_injected_offset(self) -> None:
        residual = 6.0
        scada, index, true_a, layout = _waked_scada(residual_deg=residual)
        era5 = pd.Series((true_a + residual) % 360.0, index=index)

        with_geo = north_scada(
            scada, columns=_COLUMNS, north_offsets=None, rated_power_kw=_RATED, layout=layout, era5_wd=era5
        )
        without_geo = north_scada(
            scada, columns=_COLUMNS, north_offsets=None, rated_power_kw=_RATED, layout=None, era5_wd=era5
        )

        # No wake geometry: A's northed direction keeps the injected residual.
        assert circ_diff(_northed(without_geo, "A"), true_a).mean() == pytest.approx(residual, abs=2.0)
        # Wake-nadir-shift reads the residual off the wake and removes it.
        assert circ_diff(_northed(with_geo, "A"), true_a).mean() == pytest.approx(0.0, abs=2.0)

    def test_writes_the_wake_nadir_bubble_plot(self, tmp_path: Path) -> None:
        scada, index, true_a, layout = _waked_scada(residual_deg=6.0)
        era5 = pd.Series((true_a + 6.0) % 360.0, index=index)

        north_scada(
            scada,
            columns=_COLUMNS,
            north_offsets=None,
            rated_power_kw=_RATED,
            layout=layout,
            era5_wd=era5,
            out_dir=tmp_path,
        )

        assert (tmp_path / "wake_nadir_bubble.png").is_file()
        assert (tmp_path / "wake_nadir_pair_A_B.png").is_file()

    def test_writing_the_plots_norths_the_farm_only_once(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        """The bubble plot reuses the wake-nadir-shift corrections rather than northing the farm a second time."""
        scada, index, true_a, layout = _waked_scada(residual_deg=6.0)
        era5 = pd.Series((true_a + 6.0) % 360.0, index=index)
        calls = []
        real_north_farm = northing_step.north_farm

        def counting_north_farm(*args: object, **kwargs: object) -> object:
            calls.append(1)
            return real_north_farm(*args, **kwargs)

        monkeypatch.setattr(northing_step, "north_farm", counting_north_farm)

        north_scada(
            scada,
            columns=_COLUMNS,
            north_offsets=None,
            rated_power_kw=_RATED,
            layout=layout,
            era5_wd=era5,
            out_dir=tmp_path,
        )

        assert len(calls) == 1


class TestDiscovery:
    """``north_offsets=None`` means discover from the data."""

    def test_writes_a_northed_companion_leaving_the_original_untouched(self) -> None:
        index = _index()
        offsets = {t: [(_START, 20.0 * i)] for i, t in enumerate(_TURBINES)}
        scada, site_wd = _scada(index, offsets)
        era5 = pd.Series(site_wd, index=index)

        out = north_scada(scada, columns=_COLUMNS, north_offsets=None, rated_power_kw=_RATED, layout=None, era5_wd=era5)

        assert _COLUMNS.northed("nacelle_position") in out.columns
        assert np.allclose(
            out[_COLUMNS.nacelle_position].to_numpy(dtype=float),
            scada[_COLUMNS.nacelle_position].to_numpy(dtype=float),
        )

    def test_recovers_each_turbines_offset(self) -> None:
        index = _index()
        offsets = {"T01": [(_START, 0.0)], "T02": [(_START, 25.0)], "T03": [(_START, -40.0)], "T04": [(_START, 12.0)]}
        scada, site_wd = _scada(index, offsets)
        era5 = pd.Series(site_wd, index=index)

        out = north_scada(scada, columns=_COLUMNS, north_offsets=None, rated_power_kw=_RATED, layout=None, era5_wd=era5)

        for turbine in _TURBINES:
            assert circ_diff(_northed(out, turbine), site_wd).mean() == pytest.approx(0.0, abs=2.0), turbine

    def test_recovers_a_step_change_mid_campaign(self) -> None:
        index = _index()
        step_at = _START + pd.Timedelta(days=70)
        offsets = {t: [(_START, 5.0 * i)] for i, t in enumerate(_TURBINES)}
        offsets["T03"] = [(_START, 10.0), (step_at, 55.0)]
        scada, site_wd = _scada(index, offsets)
        era5 = pd.Series(site_wd, index=index)

        out = north_scada(scada, columns=_COLUMNS, north_offsets=None, rated_power_kw=_RATED, layout=None, era5_wd=era5)

        assert circ_diff(_northed(out, "T03"), site_wd).mean() == pytest.approx(0.0, abs=2.0)

    def test_discovery_without_reanalysis_raises(self) -> None:
        index = _index(days=30)
        scada, _ = _scada(index, {t: [(_START, 0.0)] for t in _TURBINES})
        with pytest.raises(ValueError, match="era5_wd"):
            north_scada(scada, columns=_COLUMNS, north_offsets=None, rated_power_kw=_RATED, layout=None, era5_wd=None)

    @pytest.mark.parametrize("role", ["active_power", "availability"])
    def test_discovery_without_a_column_it_reads_raises_naming_it(self, role: str) -> None:
        """A missing input is reported as the missing column, not as a bare KeyError from pandas."""
        index = _index(days=30)
        scada, era5 = _scada(index, {t: [(_START, 0.0)] for t in _TURBINES})
        missing = str(getattr(_COLUMNS, role))
        with pytest.raises(ValueError, match=missing):
            north_scada(
                scada.drop(columns=[missing]),
                columns=_COLUMNS,
                north_offsets=None,
                rated_power_kw=_RATED,
                layout=None,
                era5_wd=pd.Series(era5, index=index),
            )


class TestStepTwoValidity:
    """A frame labelled by step 2 is northed from the rows valid for northing that are generating."""

    def test_rows_not_valid_for_northing_are_not_learnt_from(self) -> None:
        index = _index()
        offsets = {"T01": [(_START, 0.0)], "T02": [(_START, 25.0)], "T03": [(_START, -40.0)], "T04": [(_START, 12.0)]}
        scada, site_wd = _scada(index, offsets)
        scada[VALID_NORTHING_COL] = True
        corrupt = (scada[_COLUMNS.turbine] == "T03").to_numpy() & (scada.index >= _START + pd.Timedelta(days=60))
        scada.loc[corrupt, _COLUMNS.nacelle_position] = (
            scada.loc[corrupt, _COLUMNS.nacelle_position].to_numpy(dtype=float) + 90.0
        ) % 360.0
        scada.loc[corrupt, VALID_NORTHING_COL] = False

        out = north_scada(
            scada.drop(columns=[_COLUMNS.availability]),
            columns=_COLUMNS,
            north_offsets=None,
            rated_power_kw=_RATED,
            layout=None,
            era5_wd=pd.Series(site_wd, index=index),
        )

        # the corrupted rows found no changepoint, so they keep the 90 degrees
        later = index >= _START + pd.Timedelta(days=60)
        assert circ_diff(_northed(out, "T03")[later], site_wd[later]).mean() == pytest.approx(90.0, abs=2.0)

    def test_northing_rows_also_need_the_turbine_generating(self) -> None:
        frame = pd.DataFrame(
            {
                _COLUMNS.turbine: "T01",
                _COLUMNS.active_power: [1000.0, 50.0, 1000.0],
                VALID_NORTHING_COL: [True, True, False],
            }
        )
        assert list(northing_rows(frame, columns=_COLUMNS, rated_power_kw=_RATED)) == [True, False, False]

    def test_with_the_reanalysis_and_no_nacelle_position_no_row_is_learned_from(self) -> None:
        index = _index(days=2)
        scada, site_wd = _scada(index, {t: [(_START, 0.0)] for t in _TURBINES})
        scada[VALID_NORTHING_COL] = True
        era5 = pd.Series(site_wd, index=index)
        without = scada.drop(columns=[_COLUMNS.nacelle_position])
        assert not northing_rows(without, columns=_COLUMNS, rated_power_kw=_RATED, era5_wd=era5).any()
        no_role = dataclasses.replace(_COLUMNS, nacelle_position=None)
        assert not northing_rows(scada, columns=no_role, rated_power_kw=_RATED, era5_wd=era5).any()

    def test_with_the_reanalysis_northing_rows_are_the_rows_discovery_learns_from(self) -> None:
        index = _index(days=10)
        scada, site_wd = _scada(index, {t: [(_START, 0.0)] for t in _TURBINES})
        rng = np.random.default_rng(3)
        scada[VALID_NORTHING_COL] = rng.random(len(scada)) > 0.2
        scada.loc[rng.random(len(scada)) < 0.05, _COLUMNS.active_power] = 10.0
        scada.loc[rng.random(len(scada)) < 0.05, _COLUMNS.nacelle_position] = np.nan
        era5 = pd.Series(site_wd, index=index)
        era5.iloc[:100] = np.nan
        rows = northing_rows(scada, columns=_COLUMNS, rated_power_kw=_RATED, era5_wd=era5)
        usable = _usable_masks(
            scada,
            columns=_COLUMNS,
            turbines=list(_TURBINES),
            index=index,
            reference_deg=era5.to_numpy(),
            rated_power_kw=_RATED,
            timebase_s=600.0,
        )
        for turbine in _TURBINES:
            mine = (scada[_COLUMNS.turbine] == turbine).to_numpy()
            direction = scada.loc[mine, _COLUMNS.nacelle_position].to_numpy(dtype=float)
            np.testing.assert_array_equal(rows[mine], usable[turbine] & np.isfinite(direction))


class TestEra5Direction:
    def test_returns_the_direction_carried_onto_the_index(self) -> None:
        index = _index(days=2)
        hourly = pd.date_range(start=_START, periods=48, freq="h", tz="UTC")
        era5 = pd.DataFrame({ERA5_WD_COL: np.arange(48, dtype=float), "wind_speed_100m": 9.0}, index=hourly)
        out = era5_direction(era5, index)
        assert out.index.equals(index)
        # interpolated to the centre of the first 10-minute period
        assert out.iloc[0] == pytest.approx(5 / 60, abs=1e-3)

    def test_other_columns_are_ignored(self) -> None:
        index = _index(days=2)
        hourly = pd.date_range(start=_START, periods=48, freq="h", tz="UTC")
        era5 = pd.DataFrame({ERA5_WD_COL: 10.0, "wind_speed_100m": 9.0, "not_era5": 1.0}, index=hourly)
        assert era5_direction(era5, index).iloc[0] == pytest.approx(10.0)

    def test_without_the_direction_column_raises_naming_it(self) -> None:
        index = _index(days=2)
        hourly = pd.date_range(start=_START, periods=48, freq="h", tz="UTC")
        era5 = pd.DataFrame({"wind_speed_100m": 9.0}, index=hourly)
        with pytest.raises(ValueError, match=ERA5_WD_COL):
            era5_direction(era5, index)


class TestDeclared:
    """A supplied table is applied exactly; nothing is discovered."""

    def test_applies_the_declared_offsets(self) -> None:
        index = _index(days=30)
        scada, _ = _scada(index, {t: [(_START, 0.0)] for t in _TURBINES})
        declared = [("T02", _START, 33.0)]

        out = north_scada(
            scada, columns=_COLUMNS, north_offsets=declared, rated_power_kw=_RATED, layout=None, era5_wd=None
        )

        raw = scada[scada[_COLUMNS.turbine] == "T02"][_COLUMNS.nacelle_position].to_numpy(dtype=float)
        assert _northed(out, "T02") == pytest.approx((raw + 33.0) % 360.0)
        # a turbine with no declared correction is copied through unchanged
        untouched = scada[scada[_COLUMNS.turbine] == "T01"][_COLUMNS.nacelle_position].to_numpy(dtype=float)
        assert _northed(out, "T01") == pytest.approx(untouched % 360.0)

    def test_an_empty_list_applies_no_correction_but_still_writes_the_column(self) -> None:
        index = _index(days=30)
        offsets = {t: [(_START, 30.0)] for t in _TURBINES}
        scada, _ = _scada(index, offsets)

        out = north_scada(scada, columns=_COLUMNS, north_offsets=[], rated_power_kw=_RATED, layout=None, era5_wd=None)

        assert _COLUMNS.northed("nacelle_position") in out.columns
        for turbine in _TURBINES:
            raw = scada[scada[_COLUMNS.turbine] == turbine][_COLUMNS.nacelle_position].to_numpy(dtype=float)
            assert _northed(out, turbine) == pytest.approx(raw % 360.0), turbine

    def test_an_empty_list_needs_no_reanalysis(self) -> None:
        index = _index(days=30)
        scada, _ = _scada(index, {t: [(_START, 0.0)] for t in _TURBINES})
        # would raise if this branch tried to discover
        north_scada(scada, columns=_COLUMNS, north_offsets=[], rated_power_kw=_RATED, layout=None, era5_wd=None)

    def test_a_table_starting_after_the_data_raises(self) -> None:
        index = _index(days=30)
        scada, _ = _scada(index, {t: [(_START, 0.0)] for t in _TURBINES})
        late = [("T01", _START + pd.Timedelta(days=5), 12.0)]

        with pytest.raises(ValueError, match="after the data starts"):
            north_scada(scada, columns=_COLUMNS, north_offsets=late, rated_power_kw=_RATED, layout=None, era5_wd=None)

    def test_a_turbine_with_no_declared_offset_is_left_alone(self) -> None:
        index = _index(days=30)
        scada, _ = _scada(index, {t: [(_START, 0.0)] for t in _TURBINES})
        only_t01 = [("T01", _START, 12.0)]

        out = north_scada(
            scada, columns=_COLUMNS, north_offsets=only_t01, rated_power_kw=_RATED, layout=None, era5_wd=None
        )

        raw = scada[scada[_COLUMNS.turbine] == "T02"][_COLUMNS.nacelle_position].to_numpy(dtype=float)
        assert _northed(out, "T02") == pytest.approx(raw % 360.0)


def _facts(
    scada: pd.DataFrame,
    *,
    site_wd: np.ndarray,
    labels: tuple[Label, ...] = (),
    north_offsets: tuple[tuple[str, pd.Timestamp, float], ...] = (),
    reanalysis_names: tuple[str, ...] = ("ERA5",),
) -> WindFarmFacts:
    """Facts over ``scada`` whose reanalysis direction is the site direction, sampled hourly."""
    index = pd.DatetimeIndex(scada.index.unique()).sort_values()
    hourly = pd.Series(site_wd, index=index).resample("h").first()
    era5 = pd.DataFrame({ERA5_WD_COL: hourly, "wind_speed_100m": 9.0})
    turbines = pd.DataFrame(
        {
            "name": list(_TURBINES),
            "latitude": [55.0 + 0.004 * i for i in range(len(_TURBINES))],
            "longitude": 0.0,
            "rated_power_kw": _RATED,
        }
    )
    return WindFarmFacts(
        records=scada,
        columns=_COLUMNS,
        timebase=pd.Timedelta(minutes=10),
        turbines=turbines,
        changes=[Change(name="upgrade", kind="modification", turbines=["T01"], timing=_START + pd.Timedelta(days=60))],
        labels=labels,
        north_offsets=north_offsets,
        reanalysis=[Reanalysis(name=name, latitude=55.0, longitude=0.0, records=era5) for name in reanalysis_names],
    )


def _offsets_of(found: list[tuple[str, pd.Timestamp, float]], turbine: str) -> list[float]:
    return [offset for who, _, offset in found if who == turbine]


class TestFromFacts:
    """Discovery and application read the facts: their records, validity, turbines and reanalysis."""

    def test_discovers_each_turbines_offset(self) -> None:
        index = _index()
        offsets = {"T01": [(_START, 0.0)], "T02": [(_START, 25.0)], "T03": [(_START, -40.0)], "T04": [(_START, 12.0)]}
        scada, site_wd = _scada(index, offsets)

        found = discover_north_offsets(_facts(scada, site_wd=site_wd))

        for turbine, expected in (("T01", 0.0), ("T02", 25.0), ("T03", -40.0), ("T04", 12.0)):
            (offset,) = _offsets_of(found, turbine)
            assert circ_diff(offset, expected) == pytest.approx(0.0, abs=2.0), turbine

    def test_records_withheld_from_northing_are_not_learnt_from(self) -> None:
        index = _index()
        step_at = _START + pd.Timedelta(days=70)
        offsets = {t: [(_START, 0.0)] for t in _TURBINES}
        offsets["T03"] = [(_START, 0.0), (step_at, 55.0)]
        scada, site_wd = _scada(index, offsets)
        scada["after_step"] = (scada[_COLUMNS.turbine] == "T03").to_numpy() & (scada.index >= step_at)
        withheld = Label(name="after step", column="after_step", withholds={NORTHING})

        found = discover_north_offsets(_facts(scada, site_wd=site_wd, labels=(withheld,)))

        (offset,) = _offsets_of(found, "T03")
        assert offset == pytest.approx(0.0, abs=2.0)

    def test_without_a_reanalysis_node_named_among_several_raises(self) -> None:
        scada, site_wd = _scada(_index(days=30), {t: [(_START, 0.0)] for t in _TURBINES})
        facts = _facts(scada, site_wd=site_wd, reanalysis_names=("ERA5", "MERRA2"))
        with pytest.raises(ValueError, match="name one of"):
            discover_north_offsets(facts)
        with pytest.raises(ValueError, match="no reanalysis node called"):
            discover_north_offsets(facts, reanalysis="CERRA")

    def test_without_reanalysis_raises(self) -> None:
        scada, site_wd = _scada(_index(days=30), {t: [(_START, 0.0)] for t in _TURBINES})
        with pytest.raises(ValueError, match="no reanalysis"):
            discover_north_offsets(_facts(scada, site_wd=site_wd, reanalysis_names=()))

    @pytest.mark.parametrize("per_turbine_plots", [True, False])
    def test_per_turbine_plots_are_optional(self, tmp_path: Path, *, per_turbine_plots: bool) -> None:
        scada, site_wd = _scada(_index(days=30), {t: [(_START, 0.0)] for t in _TURBINES})

        discover_north_offsets(_facts(scada, site_wd=site_wd), out_dir=tmp_path, per_turbine_plots=per_turbine_plots)

        assert (tmp_path / "farm_northing.png").exists()
        assert (tmp_path / NORTH_TABLE_YAML).exists()
        assert (tmp_path / "T01_northing.png").exists() is per_turbine_plots

    def test_northed_records_apply_the_declared_offsets(self) -> None:
        scada, site_wd = _scada(_index(days=30), {t: [(_START, 0.0)] for t in _TURBINES})
        facts = _facts(scada, site_wd=site_wd, north_offsets=(("T02", _START, 25.0),))

        out = northed_records(facts)

        raw = scada[scada[_COLUMNS.turbine] == "T02"][_COLUMNS.nacelle_position].to_numpy(dtype=float)
        assert circ_diff(_northed(out, "T02"), raw + 25.0) == pytest.approx(0.0, abs=1e-9)
        raw_t01 = scada[scada[_COLUMNS.turbine] == "T01"][_COLUMNS.nacelle_position].to_numpy(dtype=float)
        assert circ_diff(_northed(out, "T01"), raw_t01) == pytest.approx(0.0, abs=1e-9)
        assert _COLUMNS.northed("nacelle_position") not in scada.columns
