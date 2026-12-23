"""The benchmark's cells: a star of campaign lengths and upgrade variants around one main case, per draw."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from itertools import zip_longest
from typing import Any, Literal

from benchmarking.campaigns.rollout import aeroup_upgrade
from benchmarking.synthetic.upgrades import ConstantCpChange, RatedPowerChange

Mode = Literal["prepost", "toggle"]
MODES: tuple[Mode, ...] = ("prepost", "toggle")
SITE_KEYS = ("hot", "pen", "kel")

MAIN_UPGRADE = "cp_p3"
# Months of campaign: after the changeover (prepost), of toggling (toggle).
MAIN_MONTHS: dict[str, int] = {"prepost": 6, "toggle": 3}
LENGTH_MONTHS: dict[str, tuple[int, ...]] = {"prepost": (3, 6, 9, 12), "toggle": (1, 2, 3, 6)}
CONSTANT_CP = {"cp_m3": -0.03, "cp_0": 0.0, "cp_p1": 0.01, "cp_p3": 0.03, "cp_p5": 0.05}
RATED_POWER = {"rated_m5": 0.95, "rated_p5": 1.05}
AEROUP = "aeroup"
UPGRADES: tuple[str, ...] = (*CONSTANT_CP, AEROUP, *RATED_POWER)
# What a campaign of each upgrade declares it expects, a fraction; it sets the wake reach planned for.
EXPECTED_UPLIFT = 0.03


def upgrade_callables(upgrade: str, *, rated_power_kw: float) -> list:
    """Return the synthetic upgrade callables of the variant ``upgrade`` for a turbine of this rating."""
    if upgrade in CONSTANT_CP:
        return [ConstantCpChange(delta=CONSTANT_CP[upgrade])]
    if upgrade == AEROUP:
        return [aeroup_upgrade(1.0)]
    if upgrade in RATED_POWER:
        return [RatedPowerChange(new_rated_power_kw=RATED_POWER[upgrade] * rated_power_kw)]
    msg = f"unknown upgrade {upgrade!r}; one of {UPGRADES}"
    raise ValueError(msg)


@dataclass(frozen=True)
class Settings:
    """What a study runs.

    :param draws: per site key, how many campaign draws
    :param master_seed: the seed every draw's seed derives from
    :param modes: the modes run
    :param upgrades: the upgrade variants of the upgrade arm; the main upgrade is always run
    :param length_months: per mode, the campaign lengths of the length arm
    """

    draws: dict[str, int]
    master_seed: int = 20261222
    modes: tuple[str, ...] = MODES
    upgrades: tuple[str, ...] = UPGRADES
    length_months: dict[str, tuple[int, ...]] = field(default_factory=lambda: dict(LENGTH_MONTHS))

    def to_json(self) -> dict[str, Any]:
        """Return the settings as JSON-ready values."""
        out = asdict(self)
        out["modes"] = list(self.modes)
        out["upgrades"] = list(self.upgrades)
        out["length_months"] = {mode: list(months) for mode, months in self.length_months.items()}
        return out

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> Settings:
        """Return the settings :meth:`to_json` wrote."""
        return cls(
            draws=dict(data["draws"]),
            master_seed=int(data["master_seed"]),
            modes=tuple(data["modes"]),
            upgrades=tuple(data["upgrades"]),
            length_months={mode: tuple(months) for mode, months in data["length_months"].items()},
        )


@dataclass(frozen=True)
class Cell:
    """One campaign of one upgrade.

    :param site: the site key
    :param seed_index: which of the site's draws
    :param mode: prepost or toggle
    :param upgrade: the upgrade variant, one of :data:`UPGRADES`
    :param months: the campaign's length in months
    :param arm: ``main``, ``length`` or ``upgrade``
    """

    site: str
    seed_index: int
    mode: str
    upgrade: str
    months: int
    arm: str

    @property
    def cell_id(self) -> str:
        """Return the cell's name, unique in a study."""
        return f"{self.site}_s{self.seed_index:02d}_{self.mode}_{self.upgrade}_L{self.months}"

    @property
    def draw_id(self) -> str:
        """Return the name of the campaign draw the cell shares with the others of its site and seed."""
        return f"{self.site}_s{self.seed_index:02d}"


def benchmark_cells(settings: Settings) -> list[Cell]:
    """Return every cell of ``settings``, draw by draw, the sites of a draw taking turns.

    Per draw and mode: the main upgrade at every length of the length arm, and every other upgrade
    variant at the mode's main length. A partial study covers every site, and cells run together are
    of different sites.
    """
    cells: list[Cell] = []
    for seed_index in range(max(settings.draws.values(), default=0)):
        per_site = [
            _draw_cells(site, seed_index, settings=settings)
            for site in SITE_KEYS
            if settings.draws.get(site, 0) > seed_index
        ]
        for together in zip_longest(*per_site):
            cells += [cell for cell in together if cell is not None]
    return cells


def _draw_cells(site: str, seed_index: int, *, settings: Settings) -> list[Cell]:
    cells = []
    for mode in settings.modes:
        main = MAIN_MONTHS[mode]
        lengths = sorted({main, *settings.length_months.get(mode, ())})
        cells += [
            Cell(site, seed_index, mode, MAIN_UPGRADE, months, "main" if months == main else "length")
            for months in lengths
        ]
        cells += [
            Cell(site, seed_index, mode, upgrade, main, "upgrade")
            for upgrade in settings.upgrades
            if upgrade != MAIN_UPGRADE
        ]
    return cells


# A cell's wall time on one worker, in seconds, by site and mode: laptop timings of 2026-12-23, rounded up.
# The binned power curve's test-reference pairs set it, about 30 s each; a toggle compares every
# turbine of the farm with every other.
CELL_COST_S: dict[tuple[str, str], float] = {
    ("hot", "prepost"): 2400.0,
    ("hot", "toggle"): 5400.0,
    ("pen", "prepost"): 2400.0,
    ("pen", "toggle"): 7200.0,
    ("kel", "prepost"): 1200.0,
    ("kel", "toggle"): 1300.0,
}
# How the draws are shared between the sites: by the turbines each may test.
SITE_WEIGHT = {"hot": 15, "pen": 14, "kel": 6}
SMALL = Settings(draws={"kel": 1}, upgrades=(MAIN_UPGRADE, "cp_0"), length_months={})
TIMING = Settings(draws=dict.fromkeys(SITE_KEYS, 1))


def cost_hours(settings: Settings, costs: dict[tuple[str, str], float] = CELL_COST_S) -> float:
    """Return the worker hours ``settings`` cost at ``costs``."""
    return sum(costs[(cell.site, cell.mode)] for cell in benchmark_cells(settings)) / 3600.0


def fit_draws(
    *, wall_days: float, workers: int, fill: float = 0.85, costs: dict[tuple[str, str], float] = CELL_COST_S
) -> Settings:
    """Return the full star with the most draws, shared by :data:`SITE_WEIGHT`, that fit the budget.

    :param wall_days: the wall time allowed
    :param workers: cells run at once
    :param fill: the share of the budget to plan for, the rest being slack for slow cells
    """
    budget = wall_days * 24.0 * workers * fill
    least = min(SITE_WEIGHT.values())
    best = Settings(draws=dict.fromkeys(SITE_WEIGHT, 0))
    scale = 1
    while True:
        draws = {site: max(1, round(scale * weight / least)) for site, weight in SITE_WEIGHT.items()}
        candidate = Settings(draws=draws)
        if cost_hours(candidate, costs) > budget:
            return best
        best = candidate
        scale += 1
