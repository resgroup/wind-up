"""Tests for the AEP benchmark's cells."""

from __future__ import annotations

from collections import Counter

import pytest

from benchmarking.aep_benchmark.cells import (
    MAIN_UPGRADE,
    SMALL,
    UPGRADES,
    Settings,
    benchmark_cells,
    cost_hours,
    fit_draws,
    upgrade_callables,
)


def test_a_draw_is_a_star_around_the_main_case() -> None:
    cells = benchmark_cells(Settings(draws={"kel": 1}))
    assert len({c.cell_id for c in cells}) == len(cells) == 22
    assert Counter((c.mode, c.arm) for c in cells) == {
        ("prepost", "main"): 1,
        ("prepost", "length"): 3,
        ("prepost", "upgrade"): 7,
        ("toggle", "main"): 1,
        ("toggle", "length"): 3,
        ("toggle", "upgrade"): 7,
    }
    by_mode = {mode: [c for c in cells if c.mode == mode] for mode in ("prepost", "toggle")}
    assert sorted(c.months for c in by_mode["prepost"] if c.upgrade == MAIN_UPGRADE) == [3, 6, 9, 12]
    assert sorted(c.months for c in by_mode["toggle"] if c.upgrade == MAIN_UPGRADE) == [1, 2, 3, 6]
    assert {c.months for c in by_mode["prepost"] if c.arm == "upgrade"} == {6}
    assert {c.months for c in by_mode["toggle"] if c.arm == "upgrade"} == {3}
    assert {c.upgrade for c in cells} == set(UPGRADES)


def test_cells_come_draw_by_draw_over_the_sites() -> None:
    cells = benchmark_cells(Settings(draws={"hot": 2, "kel": 1}))
    draws = list(dict.fromkeys(c.draw_id for c in cells))
    assert draws == ["hot_s00", "kel_s00", "hot_s01"]
    assert [c.site for c in cells[:4]] == ["hot", "kel", "hot", "kel"]
    assert len(cells) == 66


def test_the_small_size_is_the_main_case_and_its_placebo() -> None:
    assert [c.cell_id for c in benchmark_cells(SMALL)] == [
        "kel_s00_prepost_cp_p3_L6",
        "kel_s00_prepost_cp_0_L6",
        "kel_s00_toggle_cp_p3_L3",
        "kel_s00_toggle_cp_0_L3",
    ]


def test_settings_survive_json() -> None:
    settings = Settings(draws={"hot": 3, "pen": 2})
    assert Settings.from_json(settings.to_json()) == settings


def test_the_draws_fitted_stay_inside_the_budget_and_share_by_site_size() -> None:
    costs = dict.fromkeys(((s, m) for s in ("hot", "pen", "kel") for m in ("prepost", "toggle")), 3600.0)
    settings = fit_draws(wall_days=1.0, workers=10, fill=1.0, costs=costs)
    assert cost_hours(settings, costs) <= 240.0
    assert settings.draws["hot"] >= settings.draws["pen"] >= settings.draws["kel"] >= 1
    bigger = fit_draws(wall_days=10.0, workers=10, fill=1.0, costs=costs)
    assert all(bigger.draws[site] > settings.draws[site] for site in settings.draws)
    assert 0.5 * 2400.0 < cost_hours(bigger, costs) <= 2400.0


@pytest.mark.parametrize("upgrade", UPGRADES)
def test_every_upgrade_variant_has_callables(upgrade: str) -> None:
    (change,) = upgrade_callables(upgrade, rated_power_kw=2050.0)
    assert change.description["kind"]


def test_a_rated_power_variant_scales_the_sites_rating() -> None:
    (change,) = upgrade_callables("rated_p5", rated_power_kw=2000.0)
    assert change.new_rated_power_kw == pytest.approx(2100.0)


def test_an_unknown_upgrade_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown upgrade"):
        upgrade_callables("bigger blades", rated_power_kw=2050.0)
