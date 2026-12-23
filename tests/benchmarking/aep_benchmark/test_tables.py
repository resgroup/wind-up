"""Tests for the AEP benchmark's tables."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest

from benchmarking.aep_benchmark.tables import scores, summary, write_tables

if TYPE_CHECKING:
    from pathlib import Path


def _record(draw: int, *, campaign: float | None, aep: float | None, sigma: float = 0.01) -> dict[str, Any]:
    return {
        "cell_id": f"kel_s{draw:02d}_prepost_cp_p3_L6",
        "draw_id": f"kel_s{draw:02d}",
        "site": "kel",
        "mode": "prepost",
        "upgrade": "cp_p3",
        "months": 6,
        "arm": "main",
        "status": "ok",
        "truth_campaign": 0.03,
        "truth_aep_farm": 0.02,
        "truth_aep_trial": 0.025,
        "methods": {
            "binned_power_curve": {
                "status": "ok" if campaign is not None else "no result",
                "campaign_uplift": campaign,
                "campaign_sigma": sigma,
                "aep_uplift": aep,
                "aep_sigma": sigma,
                "wall_time_s": 100.0,
            },
            "naive_ratio": {"status": "ok", "campaign_uplift": 0.05, "campaign_sigma": None, "wall_time_s": 1.0},
        },
    }


RECORDS = [
    _record(0, campaign=0.04, aep=0.03),
    _record(1, campaign=0.02, aep=0.01),
    _record(2, campaign=0.06, aep=0.05),
    _record(3, campaign=None, aep=None),
]


def test_scores_have_a_row_per_cell_method_and_scored_uplift() -> None:
    scored = scores(RECORDS)
    assert len(scored) == 4 * (3 + 1)
    assert set(scored.loc[scored["method"] == "naive_ratio", "scored"]) == {"campaign"}
    row = scored[(scored["cell_id"] == "kel_s00_prepost_cp_p3_L6") & (scored["scored"] == "aep_trial")].iloc[0]
    assert row["error"] == pytest.approx(0.005)


def test_the_summary_gives_bias_spread_coverage_and_missing_results() -> None:
    table = summary(scores(RECORDS), by=("mode",)).set_index(["method", "scored"])
    campaign = table.loc[("binned_power_curve", "campaign")]
    assert campaign["cells"] == 4
    assert campaign["no_result"] == pytest.approx(0.25)
    assert campaign["bias_pp"] == pytest.approx(1.0)
    assert campaign["spread_pp"] == pytest.approx(2.0)
    assert campaign["bias_se_pp"] == pytest.approx(2.0 / 3**0.5)
    assert campaign["coverage"] == pytest.approx(2 / 3)
    assert campaign["median_time_s"] == pytest.approx(100.0)
    naive = table.loc[("naive_ratio", "campaign")]
    assert naive["bias_pp"] == pytest.approx(2.0)
    assert naive["coverage"] != naive["coverage"]


def test_tables_are_written_even_with_no_cells(tmp_path: Path) -> None:
    assert (write_tables([], out_dir=tmp_path / "none") / "summary.md").exists()
    out = write_tables(RECORDS, out_dir=tmp_path / "some")
    assert {p.name for p in out.iterdir()} >= {"scores.csv", "by_shape.csv", "by_mode.csv", "summary.md"}
    assert "binned_power_curve" in (out / "summary.md").read_text()
