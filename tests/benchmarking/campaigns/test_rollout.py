"""Tests for the synthetic trial-then-rollout campaign generator."""

from __future__ import annotations

import datetime as dt
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest

from benchmarking.campaigns.declaration import SyntheticCampaign, layout_from_coords
from benchmarking.campaigns.loader import read_installation_windows
from benchmarking.campaigns.rollout import (
    AEROUP_DELTAS,
    AEROUP_WS_POINTS,
    TRIAL_MAX_TEST_TURBINES,
    RolloutSite,
    aeroup_upgrade,
    bank_holidays,
    draw_rollout,
    draw_tiles,
    hot_site,
    installation_schedule,
    installation_table,
    is_working_day,
    rollout_campaign,
)
from benchmarking.synthetic import HOT_COLUMNS

if TYPE_CHECKING:
    from pathlib import Path

SEEDS = range(8)
DAY = pd.Timedelta(days=1)


def _day(window_edge: pd.Timestamp) -> dt.date:
    return window_edge.date()


def _working_days_in(first: dt.date, last: dt.date) -> int:
    return sum(is_working_day(d.date()) for d in pd.date_range(first, last, freq="D"))


def small_site() -> RolloutSite:
    """Six turbines on a line 400 m apart, with five years of data."""
    return RolloutSite(
        name="line",
        coords={f"T{i:02d}": (57.5 + i * 0.0036, -3.25) for i in range(1, 7)},
        rotor_diameter_m=82.0,
        rated_power_kw=2300.0,
        columns=HOT_COLUMNS,
        data_start=pd.Timestamp("2016-01-01", tz="UTC"),
        data_end=pd.Timestamp("2021-01-01", tz="UTC"),
    )


# --- the calendar ------------------------------------------------------------------------------


def test_bank_holidays_are_the_scottish_and_english_ones() -> None:
    assert bank_holidays(2019) == {
        dt.date(2019, 1, 1),
        dt.date(2019, 1, 2),  # Scotland
        dt.date(2019, 4, 19),  # Good Friday
        dt.date(2019, 4, 22),  # Easter Monday, England and Wales
        dt.date(2019, 5, 6),  # early May: first Monday
        dt.date(2019, 5, 27),  # spring: last Monday of May
        dt.date(2019, 8, 5),  # summer: first Monday of August, Scotland
        dt.date(2019, 8, 26),  # summer: last Monday of August, England and Wales
        dt.date(2019, 12, 2),  # St Andrew's Day, Scotland: 30 November, a Saturday
        dt.date(2019, 12, 25),
        dt.date(2019, 12, 26),
    }


def test_bank_holidays_substitute_weekend_days() -> None:
    # 2022: 1 and 2 January on a weekend, Christmas Day on a Sunday
    assert {dt.date(2022, 1, 3), dt.date(2022, 1, 4)} <= bank_holidays(2022)
    assert {dt.date(2022, 12, 26), dt.date(2022, 12, 27)} <= bank_holidays(2022)
    # 2021: 2 January on a Saturday
    assert dt.date(2021, 1, 4) in bank_holidays(2021)
    # 2020: Boxing Day on a Saturday; St Andrew's Day on a Monday
    assert {dt.date(2020, 12, 28), dt.date(2020, 11, 30)} <= bank_holidays(2020)


def test_bank_holidays_carry_one_off_moves() -> None:
    assert dt.date(2020, 5, 8) in bank_holidays(2020)
    assert dt.date(2020, 5, 4) not in bank_holidays(2020)


def test_working_days_skip_weekends_bank_holidays_and_the_christmas_shutdown() -> None:
    assert is_working_day(dt.date(2019, 5, 7))
    assert not is_working_day(dt.date(2019, 5, 4))  # Saturday
    assert not is_working_day(dt.date(2019, 5, 6))  # early May bank holiday
    assert not is_working_day(dt.date(2019, 4, 22))  # Easter Monday, England and Wales
    assert not is_working_day(dt.date(2019, 12, 2))  # St Andrew's Day, Scotland
    assert not is_working_day(dt.date(2019, 12, 24))  # shutdown starts
    assert not is_working_day(dt.date(2019, 12, 30))  # a weekday inside the shutdown
    assert not is_working_day(dt.date(2020, 1, 2))  # shutdown ends
    assert is_working_day(dt.date(2020, 1, 3))
    assert is_working_day(dt.date(2019, 12, 23))


# --- the installation schedule -------------------------------------------------------------------------


def test_one_team_works_turbines_back_to_back_on_working_days() -> None:
    order = ["T01", "T02", "T03"]
    installations = installation_schedule(
        order, start=dt.date(2019, 12, 18), n_teams=1, working_days=(5, 5), rng=np.random.default_rng(0)
    )
    assert list(installations) == order
    # 18-20 and 23 Dec, then 3 Jan: the weekend and the shutdown are skipped
    assert installations["T01"] == (pd.Timestamp("2019-12-18", tz="UTC"), pd.Timestamp("2020-01-04", tz="UTC"))
    # the team moves on the next working day
    assert installations["T02"][0] == pd.Timestamp("2020-01-06", tz="UTC")


@pytest.mark.parametrize("n_teams", [1, 2, 3])
def test_schedule_respects_teams_and_working_days(n_teams: int) -> None:
    order = [f"T{i:02d}" for i in range(1, 13)]
    installations = installation_schedule(
        order, start=dt.date(2019, 3, 30), n_teams=n_teams, working_days=(5, 12), rng=np.random.default_rng(3)
    )
    assert set(installations) == set(order)
    for start, end in installations.values():
        first, last = _day(start), _day(end - DAY)
        assert is_working_day(first)
        assert is_working_day(last)
        assert 5 <= _working_days_in(first, last) <= 12
    days = pd.date_range(pd.Timestamp("2019-03-30", tz="UTC"), max(e for _, e in installations.values()), freq="D")
    busy = [sum(s <= d < e for s, e in installations.values()) for d in days]
    assert max(busy) == n_teams
    # the first turbines start together on the first working day
    assert sorted(s for s, _ in installations.values())[n_teams - 1] == pd.Timestamp("2019-04-01", tz="UTC")


def test_installation_table_round_trips_through_the_loader(tmp_path: Path) -> None:
    installations = installation_schedule(
        ["T03", "T01"], start=dt.date(2019, 6, 3), n_teams=1, working_days=(5, 12), rng=np.random.default_rng(1)
    )
    path = tmp_path / "installation_windows.csv"
    installation_table(installations).to_csv(path, index=False)
    assert read_installation_windows(path) == ({t: [w] for t, w in installations.items()}, {})


# --- the trial-then-rollout draw ---------------------------------------------------------------


@pytest.mark.parametrize("seed", SEEDS)
def test_trial_is_a_compliant_design_of_at_most_three_turbines(seed: int) -> None:
    draw = draw_rollout(hot_site(), seed=seed, full_rollout=False)
    assert 1 <= len(draw.trial) <= TRIAL_MAX_TEST_TURBINES
    assert set(draw.installations) == set(draw.trial)
    assert draw.rollout == ()


@pytest.mark.parametrize("seed", SEEDS)
def test_trial_start_leaves_the_pre_and_post_data(seed: int) -> None:
    site = hot_site()
    draw = draw_rollout(site, seed=seed, full_rollout=False, tile=seed)
    assert site.data_start + pd.DateOffset(months=24) <= draw.trial_start
    assert draw.last_trial_end + pd.DateOffset(months=12) <= site.data_end
    assert min(s for s, _ in draw.installations.values()) == draw.trial_start


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("pre_months", [6, 12, 24])
def test_the_data_starts_the_pre_length_before_the_trial(seed: int, pre_months: int) -> None:
    site = hot_site()
    draw = draw_rollout(site, seed=seed, full_rollout=False, tile=seed)
    assert draw.data_start(pre_months) == draw.trial_start - pd.DateOffset(months=pre_months)
    assert draw.data_start(pre_months) >= site.data_start
    assert draw.data_window(pre_months=pre_months, post_months=6) == (draw.data_start(pre_months), draw.data_end(6))


def test_the_data_start_is_floored_at_the_site_start() -> None:
    draw = draw_rollout(hot_site(), seed=0, full_rollout=False, tile=0)
    assert draw.data_start(60) == hot_site().data_start


def _tiles(n: int) -> list:
    return draw_tiles(hot_site(), seeds=[100 + i for i in range(n)], full_rollouts=[i % 2 == 0 for i in range(n)])


def test_tiles_spread_the_trials_over_the_data() -> None:
    starts = sorted(d.trial_start for d in _tiles(8))
    site = hot_site()
    assert starts[0] < site.data_start + pd.DateOffset(months=25)
    assert starts[-1] > site.data_end - pd.DateOffset(months=24)
    gaps = np.diff([s.value for s in starts]) / DAY.value
    assert gaps.max() < 365


def test_a_tile_prefers_turbines_no_earlier_tile_tested() -> None:
    first, second = _tiles(2)
    assert len(set(second.trial) & set(first.trial)) < len(second.trial) / 2


def test_an_excluded_turbine_is_neither_tested_nor_a_reference() -> None:
    eastern = {"T16", "T17", "T18", "T19", "T20", "T21"}
    for draw in _tiles(8):
        assert not eastern & set(draw.trial)
        assert not eastern & set(rollout_campaign(draw, multiplier=1.0, post_months=6).candidate_references)


def test_a_tile_depends_only_on_the_tiles_up_to_it() -> None:
    assert _tiles(3)[2] == _tiles(6)[2]


@pytest.mark.parametrize("seed", SEEDS)
def test_full_rollout_works_every_other_turbine_after_the_lag(seed: int) -> None:
    site = hot_site()
    draw = draw_rollout(site, seed=seed, full_rollout=True)
    assert set(draw.rollout) == set(site.coords) - set(draw.trial)
    assert set(draw.installations) == set(site.coords)
    rollout_start = min(draw.installations[t][0] for t in draw.rollout)
    assert draw.last_trial_end + pd.DateOffset(months=6) <= rollout_start
    assert rollout_start <= draw.last_trial_end + pd.DateOffset(months=9)


def test_a_season_shift_moves_every_installation_window_by_whole_months() -> None:
    draw = draw_rollout(hot_site(), seed=3, full_rollout=True, tile=1)
    assert draw.shifted(0) == draw
    shifted = draw.shifted(3)
    assert (shifted.trial, shifted.rollout) == (draw.trial, draw.rollout)
    for turbine, (start, end) in draw.installations.items():
        assert shifted.installations[turbine] == (start + pd.DateOffset(months=3), end + pd.DateOffset(months=3))


def test_a_season_shift_that_leaves_too_little_data_wraps_by_a_year() -> None:
    site = hot_site()
    starts = {d.trial_start: d for d in _tiles(8)}
    draw = starts[max(starts)]
    shifted = draw.shifted(9)
    assert shifted.trial_start.month == (draw.trial_start + pd.DateOffset(months=9)).month
    assert shifted.trial_start == draw.trial_start + pd.DateOffset(months=-3)
    assert shifted.last_trial_end + pd.DateOffset(months=12) <= site.data_end


def test_every_season_shift_of_every_tile_fits_the_data() -> None:
    site = hot_site()
    for draw in _tiles(8):
        for months in (3, 6, 9):
            shifted = draw.shifted(months)
            assert shifted.trial_start >= site.data_start + pd.DateOffset(months=24)
            assert shifted.last_trial_end + pd.DateOffset(months=12) <= site.data_end


def test_the_same_seed_gives_the_same_draw() -> None:
    assert draw_rollout(hot_site(), seed=5, full_rollout=True) == draw_rollout(hot_site(), seed=5, full_rollout=True)
    assert draw_rollout(hot_site(), seed=5, full_rollout=True) != draw_rollout(hot_site(), seed=6, full_rollout=True)


def test_a_small_site_still_draws_one_trial_turbine() -> None:
    for seed in SEEDS:
        assert len(draw_rollout(small_site(), seed=seed, full_rollout=False).trial) >= 1


# --- the campaign ------------------------------------------------------------------------------


def test_aeroup_upgrade_scales_the_shape() -> None:
    assert aeroup_upgrade(1.0).deltas == AEROUP_DELTAS
    assert aeroup_upgrade(-1.0).deltas == tuple(-d for d in AEROUP_DELTAS)
    assert aeroup_upgrade(1.0).ws_points == AEROUP_WS_POINTS


def test_rollout_campaign_declares_installations_and_leaves_the_span_to_the_selector() -> None:
    site = hot_site()
    draw = draw_rollout(site, seed=2, full_rollout=True)
    campaign = rollout_campaign(draw, multiplier=1.0, post_months=12)
    assert sorted(campaign.upgraded_turbines) == sorted(draw.trial)
    assert campaign.upgrade_timing is None
    assert campaign.analysis_period is None
    assert set(campaign.candidate_references) == set(site.coords) - set(draw.trial) - site.excluded
    assert campaign.north_offsets is None
    assert campaign.changes == [aeroup_upgrade(1.0)]
    # rollout installations after the data end are not declared, nor injected
    end = draw.data_end(12)
    assert all(start < end for windows in campaign.installation_windows.values() for start, _ in windows)
    assert set(campaign.other_upgraded) == {t for t in draw.rollout if draw.installations[t][0] < end}


def test_a_zero_multiplier_injects_nothing() -> None:
    draw = draw_rollout(hot_site(), seed=2, full_rollout=True)
    assert rollout_campaign(draw, multiplier=0.0, post_months=6).changes == []


@pytest.mark.parametrize("post_months", [1, 2, 3, 6, 9, 12])
def test_data_end_is_the_last_trial_end_plus_the_post_length(post_months: int) -> None:
    draw = draw_rollout(hot_site(), seed=4, full_rollout=False)
    assert draw.data_end(post_months) == draw.last_trial_end + pd.DateOffset(months=post_months)


def test_other_upgraded_turbines_are_injected_from_their_own_installation_end() -> None:
    coords = {"T01": (57.50, -3.25), "T02": (57.504, -3.25), "T03": (57.508, -3.25)}
    index = pd.date_range("2020-01-01", periods=10, freq="1D", tz="UTC")
    scada = pd.concat(
        [
            pd.DataFrame(
                {
                    HOT_COLUMNS.turbine: wtg,
                    HOT_COLUMNS.active_power: 900.0,
                    HOT_COLUMNS.active_power_min: 850.0,
                    HOT_COLUMNS.wind_speed: 8.0,
                    HOT_COLUMNS.wind_speed_sd: 1.0,
                    HOT_COLUMNS.gen_rpm: 1500.0,
                },
                index=index,
            )
            for wtg in coords
        ]
    )
    campaign = SyntheticCampaign(
        upgraded_turbines=["T01"],
        upgrade_timing=None,
        candidate_references=["T02", "T03"],
        changes=[aeroup_upgrade(1.0)],
        layout=layout_from_coords(coords, rotor_diameter_m=82.0),
        north_offsets=None,
        rated_power_kw=2300.0,
        analysis_period=None,
        installation_windows={
            "T01": [(index[1], index[2])],
            "T02": [(index[4], index[6])],
        },
        other_upgraded=["T02"],
    )
    data = campaign.generate(scada)
    changed = data.synthetic_df[HOT_COLUMNS.active_power] != data.original_df[HOT_COLUMNS.active_power]
    by_turbine = changed.groupby(data.synthetic_df[HOT_COLUMNS.turbine])
    first_changed = by_turbine.apply(lambda s: s[s].index.min())
    assert first_changed["T01"] == index[2]
    assert first_changed["T02"] == index[6]
    assert not changed[(data.synthetic_df[HOT_COLUMNS.turbine] == "T03").to_numpy()].any()


def test_a_greenbyte_site_starts_at_the_farms_data_start(tmp_path: Path) -> None:
    from benchmarking.campaigns.rollout import greenbyte_site  # noqa: PLC0415
    from benchmarking.synthetic.sources.greenbyte import PENMANSHIEL  # noqa: PLC0415

    rows = [
        f"Penmanshiel,Penmanshiel {n:02d},T{n:02d},X,Senvion,MM82,2050,80,82,55.9{n},-2.2{n},100,UK,01/09/2016"
        for n in range(1, 4)
    ]
    header = (
        "Wind Farm,Title,Alternative Title,Identity,Manufacturer,Model,Rated power (kW),Hub Height (m),"
        "Rotor Diameter (m),Latitude,Longitude,Elevation (m),Country,Commercial Operations Date"
    )
    (tmp_path / PENMANSHIEL.static_file).write_text("\n".join([header, *rows]) + "\n", encoding="utf-8-sig")
    site = greenbyte_site(PENMANSHIEL, data_dir=tmp_path)
    assert site.data_start == PENMANSHIEL.data_start
    assert site.data_end == pd.Timestamp("2022-01-01", tz="UTC")


def test_the_campaign_lists_the_sites_excluded_turbines() -> None:
    site = hot_site()
    campaign = rollout_campaign(draw_rollout(site, seed=0, full_rollout=False), multiplier=1.0, post_months=6)
    assert campaign.excluded_turbines == sorted(site.excluded)
    assert not set(campaign.excluded_turbines) & set(campaign.candidate_references)


def test_an_installation_row_with_a_blank_date_is_refused_by_name(tmp_path: Path) -> None:
    path = tmp_path / "installation_windows.csv"
    path.write_text("Turbine,First date of installation,Last date of installation\nT01,2019-03-01,\n")
    with pytest.raises(ValueError, match="T01"):
        read_installation_windows(path)
