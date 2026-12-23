import logging
import math
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import numpy as np
import pandas as pd
import pytest
from matplotlib import pyplot as plt
from pandas.testing import assert_frame_equal

from wind_up_v0 import main_analysis
from wind_up_v0.constants import TIMESTAMP_COL
from wind_up_v0.main_analysis import (
    NoComparisonRecordsError,
    _calc_test_ref_results,
    _comparison_records,
    _drop_comparison_exclusions,
    _keep_only_ref_toggle_off,
    _pp_results_of_comparable_pair,
    _require_uplift_and_uncertainty,
    _results_per_test_ref_to_df,
    _show_input_data_timeline,
    _test_ref_results_or_skip,
    _toggle_pairing_filter,
)
from wind_up_v0.models import PlotConfig, WindUpConfig

if TYPE_CHECKING:
    from wind_up_v0.interface import AssessmentInputs


def test_toggle_pairing_filter_method_none() -> None:
    pre_tstamps = pd.date_range(start="2021-01-01 00:00:00", tz="UTC", periods=9, freq="10min")
    post_tstamps = pd.date_range(start=pre_tstamps.max() + pd.Timedelta("10min"), tz="UTC", periods=9, freq="10min")
    detrend_ws_col = "ref_ws_detrended"
    test_pw_col = "test_pw_clipped"
    ref_wd_col = "ref_YawAngleMean"

    pre_df = pd.DataFrame(
        data={
            detrend_ws_col: [5.1, 5.1, 5.1, 0.0, 0.0, 0.0, np.nan, 5.1, 5.1],
            test_pw_col: [5.1, 5.1, np.nan, 0.0, 0.0, 0.0, 5.1, 5.1, 5.1],
            ref_wd_col: [5.1, 5.1, 5.1, 0.0, 0.0, 0.0, 5.1, 5.1, np.nan],
            "some_col_with_nans": [np.nan] * 9,
        },
        index=pre_tstamps,
    )

    post_df = pd.DataFrame(
        data={
            detrend_ws_col: [5.1, 5.1, 5.1, 0.0, 0.0, 0.0, np.nan, 5.1, 5.1],
            test_pw_col: [5.1, 5.1, np.nan, 0.0, 0.0, 0.0, 5.1, 5.1, 5.1],
            ref_wd_col: [5.1, 5.1, 5.1, 0.0, 0.0, 0.0, 5.1, 5.1, np.nan],
            "some_col_with_nans": [np.nan] * 9,
        },
        index=post_tstamps,
    )

    filt_pre_df, filt_post_df = _toggle_pairing_filter(
        pre_df=pre_df,
        post_df=post_df,
        pairing_filter_method="none",
        pairing_filter_timedelta_seconds=0,
        detrend_ws_col=detrend_ws_col,
        test_pw_col=test_pw_col,
        ref_wd_col=ref_wd_col,
        timebase_s=600,
    )
    assert_frame_equal(filt_pre_df, pre_df)
    assert_frame_equal(filt_post_df, post_df)


def test_toggle_pairing_filter_method_none_reports_zero_removed(caplog: pytest.LogCaptureFixture) -> None:
    # 'none' is a no-op, so it must report 0 rows removed even when the inputs contain NaN rows in the
    # required columns. before/after are both measured on the dropna basis, so the count can never go
    # negative (regression: it previously logged "removed -N [-M%]" because 'after' counted the raw
    # frame incl. NaN rows while 'before' counted only the valid rows).
    tstamps = pd.date_range(start="2021-01-01 00:00:00", tz="UTC", periods=9, freq="10min")
    detrend_ws_col, test_pw_col, ref_wd_col = "ref_ws_detrended", "test_pw_clipped", "ref_YawAngleMean"
    df = pd.DataFrame(
        data={
            detrend_ws_col: [5.1, 5.1, 5.1, 0.0, 0.0, 0.0, np.nan, 5.1, 5.1],
            test_pw_col: [5.1, 5.1, np.nan, 0.0, 0.0, 0.0, 5.1, 5.1, 5.1],
            ref_wd_col: [5.1, 5.1, 5.1, 0.0, 0.0, 0.0, 5.1, 5.1, np.nan],  # 3 distinct rows NaN in required cols
        },
        index=tstamps,
    )
    with caplog.at_level(logging.INFO, logger="wind_up_v0.main_analysis"):
        _toggle_pairing_filter(
            pre_df=df,
            post_df=df,
            pairing_filter_method="none",
            pairing_filter_timedelta_seconds=0,
            detrend_ws_col=detrend_ws_col,
            test_pw_col=test_pw_col,
            ref_wd_col=ref_wd_col,
            timebase_s=600,
        )
    removed_msgs = [r.message for r in caplog.records if "pairing filter" in r.message]
    assert len(removed_msgs) == 2  # one for pre_df, one for post_df
    assert all("removed 0 " in m for m in removed_msgs), removed_msgs
    assert not any("removed -" in m for m in removed_msgs), removed_msgs


def test_toggle_pairing_filter_method_any_within_timedelta() -> None:
    pre_tstamps = pd.date_range(start="2021-01-01 00:00:00", tz="UTC", periods=9, freq="10min")
    post_tstamps = pd.date_range(start=pre_tstamps.max() + pd.Timedelta("10min"), tz="UTC", periods=9, freq="10min")
    detrend_ws_col = "ref_ws_detrended"
    test_pw_col = "test_pw_clipped"
    ref_wd_col = "ref_YawAngleMean"

    pre_df = pd.DataFrame(
        data={
            detrend_ws_col: [5.1, 5.1, 5.1, 0.0, 0.0, 0.0, np.nan, 5.1, 5.1],
            test_pw_col: [5.1, 5.1, np.nan, 0.0, 0.0, 0.0, 5.1, 5.1, 5.1],
            ref_wd_col: [5.1, 5.1, 5.1, 0.0, 0.0, 0.0, 5.1, 5.1, np.nan],
            "some_col_with_nans": [np.nan] * 9,
        },
        index=pre_tstamps,
    )
    pre_df.index.name = TIMESTAMP_COL
    post_df = pd.DataFrame(
        data={
            detrend_ws_col: [5.1, 5.1, 5.1, 0.0, 0.0, 0.0, np.nan, 5.1, 5.1],
            test_pw_col: [5.1, 5.1, np.nan, 0.0, 0.0, 0.0, 5.1, 5.1, 5.1],
            ref_wd_col: [5.1, 5.1, 5.1, 0.0, 0.0, 0.0, 5.1, 5.1, np.nan],
            "some_col_with_nans": [np.nan] * 9,
        },
        index=post_tstamps,
    )
    post_df.index.name = TIMESTAMP_COL

    pairing_filter_timedelta_seconds = 50 * 60
    exp_filt_pre_df = pre_df.copy()
    exp_filt_pre_df = exp_filt_pre_df.dropna(subset=[detrend_ws_col, test_pw_col, ref_wd_col])
    exp_filt_post_df = post_df.copy()
    exp_filt_post_df = exp_filt_post_df.dropna(subset=[detrend_ws_col, test_pw_col, ref_wd_col])
    a = exp_filt_pre_df.copy()
    b = exp_filt_post_df.copy()
    # Set the tolerance in minutes (change this value according to your requirements)
    tolerance_minutes = 50

    def copy_of_make_extended_time_index(
        original_index: pd.DatetimeIndex,
        timebase: pd.Timedelta,
        max_timedelta_seconds: int,
    ) -> pd.DatetimeIndex:
        extended_index = original_index
        timedelta_multiple = -math.floor(max_timedelta_seconds / timebase.total_seconds())
        max_timedelta_multiple = math.floor(max_timedelta_seconds / timebase.total_seconds())
        while timedelta_multiple <= max_timedelta_multiple:
            shifted_index = original_index + (timebase * timedelta_multiple)
            extended_index = extended_index.union(shifted_index)
            timedelta_multiple += 1
        return extended_index.sort_values().drop_duplicates()

    exp_filt_pre_df = a[
        [x in copy_of_make_extended_time_index(b.index, pd.Timedelta("10min"), tolerance_minutes * 60) for x in a.index]
    ]
    exp_filt_post_df = b[
        [x in copy_of_make_extended_time_index(a.index, pd.Timedelta("10min"), tolerance_minutes * 60) for x in b.index]
    ]
    filt_pre_df, filt_post_df = _toggle_pairing_filter(
        pre_df=pre_df,
        post_df=post_df,
        pairing_filter_method="any_within_timedelta",
        pairing_filter_timedelta_seconds=pairing_filter_timedelta_seconds,
        detrend_ws_col=detrend_ws_col,
        test_pw_col=test_pw_col,
        ref_wd_col=ref_wd_col,
        timebase_s=600,
    )
    assert_frame_equal(filt_pre_df, exp_filt_pre_df)
    assert_frame_equal(filt_post_df, exp_filt_post_df)


@pytest.mark.parametrize(
    ("test_name", "ref_name", "expected"),
    [
        ("MRG_T01", "MRG_T06", True),  # a test wtg as reference: its upgraded rows are dropped
        ("MRG_T01", "MRG_T04", True),  # a ref wtg with a real toggle signal is still filtered
        ("MRG_T01", "MRG_T02", False),  # a placebo toggle changed nothing, so all rows are kept
        ("MRG_T03", "MRG_T02", False),
        ("MRG_T01", "MRG_T01", False),  # self-reference keeps everything
    ],
)
def test_keep_only_ref_toggle_off_skips_placebo_wtgs(
    test_marge_config: WindUpConfig, test_name: str, ref_name: str, *, expected: bool
) -> None:
    """A placebo-toggled reference must not lose its toggle_on rows when it serves as a reference."""
    test_marge_config.toggle.toggle_file_per_turbine = True
    test_marge_config.toggle.placebo_toggle_wtgs = ["MRG_T02", "MRG_T03"]
    assert _keep_only_ref_toggle_off(cfg=test_marge_config, test_name=test_name, ref_name=ref_name) is expected


def test_keep_only_ref_toggle_off_is_false_without_per_turbine_toggle(test_marge_config: WindUpConfig) -> None:
    test_marge_config.toggle.toggle_file_per_turbine = False
    assert not _keep_only_ref_toggle_off(cfg=test_marge_config, test_name="MRG_T01", ref_name="MRG_T06")


def test_show_input_data_timeline_shows_the_figure(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    def fake_timeline(**_: object) -> plt.Figure:
        fig = plt.figure()
        fig.suptitle("Wind-Up Assessment Timeline")
        return fig

    shown_titles: list[str] = []

    def fake_show() -> None:
        shown_titles.extend(plt.figure(n).get_suptitle() for n in plt.get_fignums())

    monkeypatch.setattr(main_analysis, "plot_input_data_timeline", fake_timeline)
    monkeypatch.setattr(plt, "show", fake_show)
    plt.close("all")
    inputs = SimpleNamespace(plot_cfg=PlotConfig(show_plots=True, save_plots=False, plots_dir=tmp_path))

    _show_input_data_timeline(cast("AssessmentInputs", inputs))

    assert shown_titles == ["Wind-Up Assessment Timeline"]
    assert plt.get_fignums() == []


def test_drop_comparison_exclusions_drops_the_reference_rows_at_the_excluded_timestamps() -> None:
    index = pd.date_range("2020-01-01", periods=4, freq="10min", tz="UTC")
    ref_df = pd.DataFrame({"ref_pw": [1.0, 2.0, 3.0, 4.0]}, index=index)
    kept = _drop_comparison_exclusions(ref_df, excluded=index[[1, 3]])
    assert_frame_equal(kept, ref_df.iloc[[0, 2]])


class TestComparisonRecords:
    COLS = ("ws", "pw", "wd")

    def _frame(self, start: str, periods: int) -> pd.DataFrame:
        index = pd.date_range(start, periods=periods, freq="10min", tz="UTC")
        return pd.DataFrame(dict.fromkeys(self.COLS, 1.0), index=index)

    def _records(
        self, pre_df: pd.DataFrame, post_df: pd.DataFrame, cfg: WindUpConfig
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        return _comparison_records(
            pre_df=pre_df, post_df=post_df, cfg=cfg, required_cols=list(self.COLS), test_name="T1", ref_name="T2"
        )

    def test_a_side_with_no_valid_record_cannot_be_compared(self, test_marge_config: WindUpConfig) -> None:
        pre_df = self._frame("2024-01-01", 6)
        post_df = self._frame("2024-01-01 01:00", 6).assign(pw=np.nan)
        with pytest.raises(NoComparisonRecordsError, match="T1 cannot be compared using T2: 6 valid records before"):
            self._records(pre_df, post_df, test_marge_config)

    def test_a_toggle_with_no_paired_records_cannot_be_compared(self, test_marge_config: WindUpConfig) -> None:
        cfg = test_marge_config
        assert cfg.toggle is not None
        cfg.toggle.pairing_filter_method = "any_within_timedelta"
        cfg.toggle.pairing_filter_timedelta_seconds = 3600
        pre_df, post_df = self._frame("2024-01-01", 6), self._frame("2024-02-01", 6)
        with pytest.raises(NoComparisonRecordsError, match="0 valid records before and 0 after"):
            self._records(pre_df, post_df, cfg)

    def test_paired_toggle_records_are_returned(self, test_marge_config: WindUpConfig) -> None:
        cfg = test_marge_config
        assert cfg.toggle is not None
        cfg.toggle.pairing_filter_method = "any_within_timedelta"
        cfg.toggle.pairing_filter_timedelta_seconds = 3600
        pre_df, post_df = self._records(self._frame("2024-01-01", 6), self._frame("2024-01-01 01:00", 6), cfg)
        assert len(pre_df) == len(post_df) == 6


class TestRequireUpliftAndUncertainty:
    @staticmethod
    def _results(*, uplift: float, sigma: float) -> dict:
        return {"uplift_frc": uplift, "unc_one_sigma_frc": sigma, "pp_valid_hours_pre": 0.0, "pp_valid_hours_post": 1.5}

    @pytest.mark.parametrize(
        ("uplift", "sigma"),
        [
            (np.nan, np.nan),
            (0.01, np.nan),
            (np.nan, 0.01),
            (0.01, 0.0),
            (np.inf, 0.01),
            (0.01, np.inf),
            (-np.inf, 0.01),
        ],
    )
    def test_a_pair_with_no_valid_uplift_or_uncertainty_cannot_be_compared(self, uplift: float, sigma: float) -> None:
        match = (
            r"T1 cannot be compared using T2: its uplift \(.*\) or its uncertainty \(.*\) is not valid, with 0.0 valid"
        )
        with pytest.raises(NoComparisonRecordsError, match=match):
            _require_uplift_and_uncertainty(self._results(uplift=uplift, sigma=sigma), test_name="T1", ref_name="T2")

    def test_a_pair_with_both_passes(self) -> None:
        _require_uplift_and_uncertainty(self._results(uplift=-0.01, sigma=0.02), test_name="T1", ref_name="T2")

    def test_power_performance_results_that_are_not_valid_leave_the_pair_out_with_a_warning(
        self, test_marge_config: WindUpConfig, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """From the power performance analysis's results to the pair being skipped, through the real call chain."""
        results = self._results(uplift=np.nan, sigma=np.nan)
        monkeypatch.setattr(
            main_analysis,
            "pre_post_pp_analysis_with_reversal_and_bootstrapping",
            lambda **_: (results, pd.DataFrame()),
        )
        monkeypatch.setattr(main_analysis, "_calc_test_ref_results", _pp_results_of_comparable_pair)
        main_analysis.result_manager.stored_warnings = []
        warned: list[str] = []
        monkeypatch.setattr(main_analysis.result_manager, "warning", warned.append)
        test_wtg = test_marge_config.test_wtgs[0]
        assert _test_ref_results_or_skip(test_wtg=test_wtg, ref_name="T2") is None
        assert len(warned) == 1
        assert f"{test_wtg.name} cannot be compared using T2" in warned[0]
        assert f"T2 is left out for {test_wtg.name}" in warned[0]

    def test_valid_power_performance_results_are_returned(
        self, test_marge_config: WindUpConfig, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        results = self._results(uplift=0.01, sigma=0.02)
        monkeypatch.setattr(
            main_analysis,
            "pre_post_pp_analysis_with_reversal_and_bootstrapping",
            lambda **_: (results, pd.DataFrame()),
        )
        pp_results, _ = _pp_results_of_comparable_pair(test_wtg=test_marge_config.test_wtgs[0], ref_name="T2")
        assert pp_results == results


def test_no_compared_pair_is_a_clear_error() -> None:
    with pytest.raises(ValueError, match="no test turbine could be compared"):
        _results_per_test_ref_to_df([])


def test_a_reference_with_no_records_cannot_be_compared(
    test_marge_config: WindUpConfig, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(main_analysis, "_get_ref_df", lambda **_: pd.DataFrame())
    cfg = test_marge_config
    test_wtg = cfg.test_wtgs[0]
    with pytest.raises(NoComparisonRecordsError, match="the reference has no records"):
        _calc_test_ref_results(
            test_df=pd.DataFrame(),
            pre_df=pd.DataFrame(),
            post_df=pd.DataFrame(),
            long_term_df=None,
            wf_df=pd.DataFrame(),
            wf_waking_state=pd.DataFrame(),
            test_wtg=test_wtg,
            ref_name=cfg.ref_wtgs[0].name,
            test_pw_col="test_pw_clipped",
            test_ws_col="test_ws_est_blend",
            pc_per_ttype={test_wtg.turbine_type.turbine_type: pd.DataFrame()},
            cfg=cfg,
            plot_cfg=PlotConfig(show_plots=False, save_plots=False, plots_dir=tmp_path),
            random_seed=0,
        )


class TestSkippedPair:
    def test_a_pair_that_cannot_be_compared_is_skipped_and_its_warnings_cleared(
        self, test_marge_config: WindUpConfig, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def no_records(**_: object) -> dict:
            main_analysis.result_manager.warning("a warning raised while trying the pair")
            msg = "T1 cannot be compared using T2: 0 valid records before and 5 after"
            raise NoComparisonRecordsError(msg)

        monkeypatch.setattr(main_analysis, "_calc_test_ref_results", no_records)
        main_analysis.result_manager.stored_warnings = []
        result = _test_ref_results_or_skip(test_wtg=test_marge_config.test_wtgs[0], ref_name="T2")
        assert result is None
        assert main_analysis.result_manager.stored_warnings == []

    def test_a_compared_pair_returns_its_results(
        self, test_marge_config: WindUpConfig, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(main_analysis, "_calc_test_ref_results", lambda **kwargs: {"ref": kwargs["ref_name"]})
        result = _test_ref_results_or_skip(test_wtg=test_marge_config.test_wtgs[0], ref_name="T2")
        assert result == {"ref": "T2"}


def _toggled_detrend_df(on: list[object], off: list[object]) -> pd.DataFrame:
    index = pd.date_range("2024-01-01", periods=len(on), freq="10min", tz="UTC", name=TIMESTAMP_COL)
    return pd.DataFrame({"test_toggle_on": on, "test_toggle_off": off}, index=index)


def test_detrend_rows_from_the_first_toggle_on_are_kept_only_where_toggled_off() -> None:
    df = _toggled_detrend_df(
        on=[np.nan, False, True, False, False, True], off=[np.nan, False, False, True, False, False]
    )
    kept = main_analysis._drop_toggled_detrend_rows(df)  # noqa: SLF001
    assert list(kept.index) == [df.index[0], df.index[1], df.index[3]]


def test_detrend_rows_that_never_see_a_toggle_on_are_all_kept() -> None:
    df = _toggled_detrend_df(on=[np.nan, np.nan, False], off=[np.nan, np.nan, False])
    assert_frame_equal(main_analysis._drop_toggled_detrend_rows(df), df)  # noqa: SLF001
