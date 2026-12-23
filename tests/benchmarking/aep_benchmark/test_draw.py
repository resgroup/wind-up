"""Tests for the AEP benchmark's toggle frame and seeds."""

from __future__ import annotations

import pandas as pd

from benchmarking.aep_benchmark.cells import Cell
from benchmarking.aep_benchmark.draw import cell_seed, random_order_toggle_frame

START = pd.Timestamp("2020-03-01", tz="UTC")


def test_each_cycle_is_one_on_block_and_one_off_block() -> None:
    frame = random_order_toggle_frame(START, START + pd.Timedelta(days=30), seed=3)
    assert (frame["toggle_on"] ^ frame["toggle_off"]).all()
    cycle = (frame.index - START) // pd.Timedelta(minutes=40)
    block = (frame.index - START) // pd.Timedelta(minutes=20)
    assert (frame["toggle_on"].groupby(cycle).sum() == 2).all()
    per_block = frame["toggle_on"].groupby(block)
    assert (per_block.min() == per_block.max()).all()
    on_first = frame["toggle_on"].groupby(cycle).first()
    assert 0.4 < on_first.mean() < 0.6


def test_the_order_follows_the_seed() -> None:
    end = START + pd.Timedelta(days=5)
    pd.testing.assert_frame_equal(
        random_order_toggle_frame(START, end, seed=1), random_order_toggle_frame(START, end, seed=1)
    )
    assert not random_order_toggle_frame(START, end, seed=1).equals(random_order_toggle_frame(START, end, seed=2))


def test_the_frame_covers_the_campaign_alone() -> None:
    frame = random_order_toggle_frame(START, START + pd.Timedelta(hours=2), seed=0)
    assert frame.index[0] == START
    assert frame.index[-1] == START + pd.Timedelta(minutes=110)


def test_a_cells_seed_is_its_own() -> None:
    one = Cell("kel", 0, "toggle", "cp_p3", 3, "main")
    other = Cell("kel", 0, "toggle", "cp_0", 3, "upgrade")
    assert cell_seed(one, master_seed=1) == cell_seed(one, master_seed=1)
    assert cell_seed(one, master_seed=1) != cell_seed(other, master_seed=1)
