"""A cell's campaign: its trial turbines, its dates and its toggle states."""

from __future__ import annotations

import zlib
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from benchmarking.aep_benchmark.cells import EXPECTED_UPLIFT, Cell, Settings
from benchmarking.baselines.prepost_matrix.cells import campaign_seed
from benchmarking.baselines.prepost_matrix.execute import SITES
from benchmarking.campaigns.rollout import TILE_STEP, draw_tiles, site_rose

if TYPE_CHECKING:
    from benchmarking.campaigns.rollout import RolloutSite

TIMEBASE = pd.Timedelta(minutes=10)
TOGGLE_BLOCK = pd.Timedelta(minutes=20)
TOGGLE_CYCLE = 2 * TOGGLE_BLOCK
# The records a cell gives the methods reach this far back from the campaign's end.
RECORD_YEARS = 5
# A campaign starts at least this long after the site's first record, and its longest length fits before the last.
MIN_HISTORY_MONTHS = 36
LONGEST_CAMPAIGN_MONTHS = 12
# The last record published, where it is earlier than the site's last calendar year.
LAST_RECORD = {"kel": pd.Timestamp("2021-07-01", tz="UTC"), "pen": pd.Timestamp("2021-07-01", tz="UTC")}


@dataclass(frozen=True)
class Draw:
    """A drawn campaign.

    :param trial: the trial turbines
    :param start: the changeover (prepost) or the first toggle record (toggle)
    :param end: the end of the campaign and of the records, exclusive
    :param records_start: the first record given to the methods
    :param seed: the draw's seed
    """

    trial: tuple[str, ...]
    start: pd.Timestamp
    end: pd.Timestamp
    records_start: pd.Timestamp
    seed: int


def site_end(site_key: str, site: RolloutSite) -> pd.Timestamp:
    """Return the end of the site's records, exclusive."""
    return min(site.data_end, LAST_RECORD.get(site_key, site.data_end))


def campaign_start(site_key: str, site: RolloutSite, *, seed_index: int) -> pd.Timestamp:
    """Return draw ``seed_index``'s campaign start, a midnight; successive draws spread over the allowed days."""
    first = (site.data_start + pd.DateOffset(months=MIN_HISTORY_MONTHS)).normalize()
    last = (site_end(site_key, site) - pd.DateOffset(months=LONGEST_CAMPAIGN_MONTHS)).normalize()
    days = max((last - first).days, 0)
    fraction = ((seed_index + 1) * TILE_STEP) % 1.0
    return first + pd.Timedelta(days=int(fraction * days))


@lru_cache(maxsize=8)
def _trials(site_key: str, *, master_seed: int, count: int) -> tuple[tuple[tuple[str, ...], int], ...]:
    site = SITES[site_key]()
    seeds = [campaign_seed(master_seed, site=site_key, seed_index=i) for i in range(count)]
    tiles = draw_tiles(
        site, rose=site_rose(site), expected_uplift=EXPECTED_UPLIFT, seeds=seeds, full_rollouts=[False] * count
    )
    return tuple((tile.trial, seed) for tile, seed in zip(tiles, seeds, strict=True))


def draw_cell(cell: Cell, *, settings: Settings) -> Draw:
    """Return ``cell``'s campaign; cells of one site and seed share trial turbines and start."""
    site = SITES[cell.site]()
    trial, seed = _trials(cell.site, master_seed=settings.master_seed, count=cell.seed_index + 1)[cell.seed_index]
    start = campaign_start(cell.site, site, seed_index=cell.seed_index)
    end = min(start + pd.DateOffset(months=cell.months), site_end(cell.site, site))
    return Draw(
        trial=tuple(sorted(trial)),
        start=start,
        end=end,
        records_start=max(site.data_start, end - pd.DateOffset(years=RECORD_YEARS)),
        seed=seed,
    )


def cell_seed(cell: Cell, *, master_seed: int) -> int:
    """Return a seed of ``cell``'s own, the same on every machine."""
    return zlib.crc32(f"{master_seed}:{cell.cell_id}".encode())


def random_order_toggle_frame(
    start: pd.Timestamp,
    end: pd.Timestamp,
    *,
    seed: int,
    block: pd.Timedelta = TOGGLE_BLOCK,
    timebase: pd.Timedelta = TIMEBASE,
) -> pd.DataFrame:
    """Return a toggle frame over ``[start, end)``: each cycle of two blocks is one on and one off, in a random order.

    :param start: the first record, a boundary of the cycle grid
    :param end: the end, exclusive
    :param seed: the seed of the order
    :param block: the time in each state per cycle
    :param timebase: the records' spacing
    :return: boolean ``toggle_on`` and ``toggle_off`` on the records' timestamps
    """
    index = pd.date_range(start, end, freq=timebase, inclusive="left")
    blocks = np.asarray((index - start) // block)
    cycles = blocks // 2
    on_first = np.random.default_rng(seed).integers(0, 2, size=int(cycles.max()) + 1 if len(index) else 0).astype(bool)
    toggle_on = (blocks % 2 == 0) == on_first[cycles]
    return pd.DataFrame({"toggle_on": toggle_on, "toggle_off": ~toggle_on}, index=index)
