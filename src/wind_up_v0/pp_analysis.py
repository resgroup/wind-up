"""Pre-Post Analysis Module."""

from __future__ import annotations

import contextlib
import functools
import logging
import math
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from scipy.stats import norm, t
from tqdm.auto import tqdm

from wind_up_v0.confidence import percent_label, percentile_labels, validate_confidence_level
from wind_up_v0.plots.pp_analysis_plots import plot_pp_data_coverage, plot_pre_post_pp_analysis
from wind_up_v0.result_manager import result_manager

if TYPE_CHECKING:
    from wind_up_v0.models import PlotConfig, Turbine, WindUpConfig
logger = logging.getLogger(__name__)


# The key, within the results of an analysis, of the results weighted by the post period's hours, and the suffix
# those results take beside the long term ones in the results of a test-reference pair.
CAMPAIGN_RESULTS = "campaign_results"
CAMPAIGN_SUFFIX = "_campaign"


@functools.lru_cache(maxsize=16)
def _bins_dtype(bin_edges: tuple[float, ...]) -> pd.CategoricalDtype:
    return pd.cut(np.array(bin_edges), bins=np.array(bin_edges), retbins=False).dtype


def _cut(values: np.ndarray, *, bin_edges: np.ndarray) -> pd.Categorical:
    """Bin `values` as `pd.cut(values, bins=bin_edges)` does."""
    dtype = _bins_dtype(tuple(bin_edges.tolist()))
    bin_after = np.searchsorted(bin_edges, values, side="left")
    codes = np.where((bin_after == 0) | (bin_after == len(bin_edges)), -1, bin_after - 1)
    return pd.Categorical.from_codes(codes, dtype=dtype)


def _pp_raw_df_with_pandas(
    pre_or_post_df: pd.DataFrame,
    pre_or_post: str,
    *,
    ws_col: str,
    ws_bin_edges: np.ndarray,
    pw_col: str,
    timebase_s: int,
) -> pd.DataFrame:
    return (
        pre_or_post_df.loc[:, [pw_col, ws_col]]
        .dropna()
        .groupby(
            by=pd.cut(pre_or_post_df[ws_col], bins=ws_bin_edges, retbins=False),
            observed=False,
        )
        .agg(
            count=pd.NamedAgg(column=pw_col, aggfunc=len),
            ws_mean=pd.NamedAgg(column=ws_col, aggfunc="mean"),
            ws_std=pd.NamedAgg(column=ws_col, aggfunc="std"),
            pw_mean=pd.NamedAgg(column=pw_col, aggfunc="mean"),
            pw_std=pd.NamedAgg(column=pw_col, aggfunc="std"),
        )
        .assign(
            ws_std=lambda x: x["ws_std"].fillna(0),
            pw_std=lambda x: x["pw_std"].fillna(0),
            hours=lambda x: x["count"] * timebase_s / 3600,
            ws_sem=lambda x: x["ws_std"] / np.sqrt(x["count"].clip(lower=1)),
            pw_sem=lambda x: x["pw_std"] / np.sqrt(x["count"].clip(lower=1)),
        )
        .pipe(lambda d: d.set_axis(d.columns.map(lambda x: f"{x}_{pre_or_post}"), axis="columns"))
        .assign(
            bin_left=lambda x: [i.left for i in x.index],
            bin_mid=lambda x: [i.mid for i in x.index],
            bin_right=lambda x: [i.right for i in x.index],
            bin_closed_right=lambda x: [i.closed_right for i in x.index],
        )
        .set_index("bin_mid", drop=False)
        .rename_axis(f"{ws_col}_bin_mid", axis=0)
    )


def _pp_raw_df(
    pre_or_post_df: pd.DataFrame,
    pre_or_post: str,
    *,
    ws_col: str,
    ws_bin_edges: np.ndarray,
    pw_col: str,
    timebase_s: int,
) -> pd.DataFrame:
    """Bin `pw_col` by `ws_col`, on numpy arrays for float64 columns with a unique index, otherwise with pandas."""
    if not (pre_or_post_df.index.is_unique and all(pre_or_post_df[x].dtype == np.float64 for x in (pw_col, ws_col))):
        return _pp_raw_df_with_pandas(
            pre_or_post_df,
            pre_or_post,
            ws_col=ws_col,
            ws_bin_edges=ws_bin_edges,
            pw_col=pw_col,
            timebase_s=timebase_s,
        )
    pw = pre_or_post_df[pw_col].to_numpy()
    ws = pre_or_post_df[ws_col].to_numpy()
    is_kept = ~(np.isnan(pw) | np.isnan(ws))
    data = pd.DataFrame({pw_col: pw[is_kept], ws_col: ws[is_kept]})
    # only the rows kept are binned
    grouped = data.groupby(by=_cut(data[ws_col].to_numpy(), bin_edges=ws_bin_edges), observed=False)
    count = grouped.size().to_numpy()
    mean_df = grouped.mean()
    std_df = grouped.std().fillna(0)
    sqrt_count = np.sqrt(np.maximum(count, 1))
    bins = _bins_dtype(tuple(ws_bin_edges.tolist())).categories
    return pd.DataFrame(
        {
            f"count_{pre_or_post}": count,
            f"ws_mean_{pre_or_post}": mean_df[ws_col].to_numpy(),
            f"ws_std_{pre_or_post}": std_df[ws_col].to_numpy(),
            f"pw_mean_{pre_or_post}": mean_df[pw_col].to_numpy(),
            f"pw_std_{pre_or_post}": std_df[pw_col].to_numpy(),
            f"hours_{pre_or_post}": count * timebase_s / 3600,
            f"ws_sem_{pre_or_post}": std_df[ws_col].to_numpy() / sqrt_count,
            f"pw_sem_{pre_or_post}": std_df[pw_col].to_numpy() / sqrt_count,
            "bin_left": bins.left,
            "bin_mid": bins.mid,
            "bin_right": bins.right,
            "bin_closed_right": bins.closed_right,
        },
        index=pd.Index(bins.mid, name=f"{ws_col}_bin_mid"),
    )


def _calc_rated_ws(*, pp_df: pd.DataFrame, pw_col: str, rated_power: float) -> float:
    return pp_df.loc[pp_df[pw_col] >= rated_power * 0.995, "bin_mid"].min() + 1


def _ffill_bfill(values: np.ndarray) -> np.ndarray:
    """Fill missing values with the previous value, then those still missing with the next value."""
    positions = np.arange(len(values))
    is_valid = ~np.isnan(values)
    filled = values[np.maximum.accumulate(np.where(is_valid, positions, 0))]
    is_valid = ~np.isnan(filled)
    next_valid = np.minimum.accumulate(np.where(is_valid, positions, len(values) - 1)[::-1])[::-1]
    return filled[next_valid]


def _interpolate_forward(values: np.ndarray) -> np.ndarray:
    """Fill missing values linearly by position, as `pd.Series.interpolate()` does, leaving leading gaps missing."""
    is_valid = ~np.isnan(values)
    if is_valid.all() or not is_valid.any():
        return values
    positions = np.arange(len(values))
    filled = values.copy()
    filled[~is_valid] = np.interp(positions[~is_valid], positions[is_valid], values[is_valid])
    filled[: np.argmax(is_valid)] = np.nan
    return filled


def _clip_lower(values: np.ndarray, lower: float) -> np.ndarray:
    return np.where(np.isnan(values) | (values >= lower), values, lower)


def _clip_upper(values: np.ndarray, upper: float) -> np.ndarray:
    return np.where(np.isnan(values) | (values <= upper), values, upper)


def _clip_lower_and_upper(values: np.ndarray, *, lower: float, upper: np.ndarray) -> np.ndarray:
    """Clip as `pd.Series.clip` does with a scalar lower bound and an array upper bound, missing meaning no bound."""
    clipped = _clip_lower(values, lower)
    if np.isnan(upper).all():
        return clipped
    return np.where((values <= np.where(np.isnan(upper), np.inf, upper)) | np.isnan(clipped), clipped, upper)


def _cook_pp_with_pandas(
    pp_df: pd.DataFrame,
    *,
    pre_or_post: str,
    ws_bin_width: float,
    rated_power: float,
    clip_to_rated: bool,
    site_mean_pc_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    pp_df = pp_df.copy()

    valid_col = f"{pre_or_post}_valid"
    raw_pw_col = f"pw_mean_{pre_or_post}_raw"
    raw_hours_col = f"hours_{pre_or_post}_raw"
    pw_col = f"pw_mean_{pre_or_post}"
    pw_sem_col = f"pw_sem_{pre_or_post}"
    hours_col = f"hours_{pre_or_post}"
    ws_col = f"ws_mean_{pre_or_post}"
    pw_at_mid_col = f"pw_at_mid_{pre_or_post}"
    pw_sem_at_mid_col = f"pw_sem_at_mid_{pre_or_post}"

    pp_df[raw_pw_col] = pp_df[pw_col]
    pp_df[raw_hours_col] = pp_df[hours_col]

    # IEC minimum would be 1 hrs_per_mps but using 3 b/c typically higher noise with turbine side-by-side
    hrs_per_mps = 3
    pp_df[valid_col] = pp_df[f"hours_{pre_or_post}"] > (ws_bin_width * hrs_per_mps)
    pp_df.loc[~pp_df[valid_col], [pw_col, hours_col, ws_col, pw_sem_col]] = np.nan
    pp_df[hours_col] = pp_df[hours_col].fillna(0)
    pp_df[ws_col] = pp_df[ws_col].fillna(pp_df["bin_mid"])

    # data which would have been at rated can be gap filled
    rated_ws = _calc_rated_ws(pp_df=pp_df, pw_col=raw_pw_col, rated_power=rated_power)
    empty_rated_bins_fill_value = rated_power
    if not clip_to_rated:
        with contextlib.suppress(IndexError):
            empty_rated_bins_fill_value = pp_df.loc[
                (pp_df["bin_mid"] >= rated_ws) & ~pp_df[pw_col].isna(), pw_col
            ].iloc[-1]
    pp_df.loc[(pp_df["bin_mid"] >= rated_ws) & pp_df[pw_col].isna(), pw_col] = empty_rated_bins_fill_value

    # For bins with insufficient data, fill power with site mean power curve if provided
    if site_mean_pc_df is not None:
        pp_df.loc[~pp_df[valid_col], pw_col] = np.interp(
            pp_df.loc[~pp_df[valid_col], "bin_mid"], site_mean_pc_df["bin_mid"], site_mean_pc_df["pw_clipped"]
        )

    # Clip power below zero and above rated if requested
    pp_df[pw_col] = pp_df[pw_col].clip(lower=0)
    if clip_to_rated:
        pp_df[pw_col] = pp_df[pw_col].clip(upper=rated_power)

    pp_df[pw_sem_col] = pp_df[pw_sem_col].ffill().bfill()

    # missing data at low wind speed can be filled with 0
    pp_df.loc[pp_df.index[pp_df[pw_col].isna().cummin()], [pw_col, pw_sem_col]] = 0

    # revisit in future, an alternative is filling in with SCADA power curve
    pp_df[pw_col] = pp_df[pw_col].interpolate()

    # interpolate power and ci to bin mid
    pp_df[pw_at_mid_col] = np.interp(pp_df["bin_mid"], pp_df[ws_col], pp_df[pw_col])
    pp_df[pw_at_mid_col] = pp_df[pw_at_mid_col].clip(lower=0)
    if clip_to_rated:
        pp_df[pw_at_mid_col] = pp_df[pw_at_mid_col].clip(upper=rated_power)
    pp_df[pw_sem_at_mid_col] = pp_df[pw_sem_col] / pp_df[pw_col] * pp_df[pw_at_mid_col]
    pp_df[pw_sem_at_mid_col] = pp_df[pw_sem_at_mid_col].fillna(0)
    pp_df[pw_sem_at_mid_col] = pp_df[pw_sem_at_mid_col].clip(lower=0, upper=pp_df[pw_sem_col])

    if pp_df[[col for col in pp_df.columns if col != raw_pw_col]].isna().any().any():
        msg = "pp_df has missing values"
        result_manager.warning(msg)

    return pp_df


def _cook_pp(
    pp_df: pd.DataFrame,
    *,
    pre_or_post: str,
    ws_bin_width: float,
    rated_power: float,
    clip_to_rated: bool,
    site_mean_pc_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Cook `pp_df` on numpy arrays when its columns are float64 and its index unique, otherwise with pandas."""
    valid_col = f"{pre_or_post}_valid"
    raw_pw_col = f"pw_mean_{pre_or_post}_raw"
    raw_hours_col = f"hours_{pre_or_post}_raw"
    pw_col = f"pw_mean_{pre_or_post}"
    pw_sem_col = f"pw_sem_{pre_or_post}"
    hours_col = f"hours_{pre_or_post}"
    ws_col = f"ws_mean_{pre_or_post}"
    pw_at_mid_col = f"pw_at_mid_{pre_or_post}"
    pw_sem_at_mid_col = f"pw_sem_at_mid_{pre_or_post}"

    if not (
        pp_df.index.is_unique
        and all(pp_df[x].dtype == np.float64 for x in (pw_col, hours_col, ws_col, pw_sem_col))
        and pp_df["bin_mid"].dtype in {np.dtype(np.float64), np.dtype(np.int64)}
    ):
        return _cook_pp_with_pandas(
            pp_df,
            pre_or_post=pre_or_post,
            ws_bin_width=ws_bin_width,
            rated_power=rated_power,
            clip_to_rated=clip_to_rated,
            site_mean_pc_df=site_mean_pc_df,
        )
    raw_pw = pp_df[pw_col].to_numpy()
    raw_hours = pp_df[hours_col].to_numpy()
    bin_mid = pp_df["bin_mid"].to_numpy()

    # IEC minimum would be 1 hrs_per_mps but using 3 b/c typically higher noise with turbine side-by-side
    hrs_per_mps = 3
    valid = raw_hours > (ws_bin_width * hrs_per_mps)
    pw = np.where(valid, raw_pw, np.nan)
    hours = np.where(valid, raw_hours, 0)
    ws = np.where(valid, pp_df[ws_col].to_numpy(), np.nan)
    ws = np.where(np.isnan(ws), bin_mid, ws)
    pw_sem = np.where(valid, pp_df[pw_sem_col].to_numpy(), np.nan)

    # data which would have been at rated can be gap filled
    bin_mids_at_rated = bin_mid[raw_pw >= rated_power * 0.995]
    rated_ws = bin_mids_at_rated.min() + 1 if len(bin_mids_at_rated) > 0 else np.nan
    empty_rated_bins_fill_value = rated_power
    if not clip_to_rated:
        with contextlib.suppress(IndexError):
            empty_rated_bins_fill_value = pw[(bin_mid >= rated_ws) & ~np.isnan(pw)][-1]
    pw = np.where((bin_mid >= rated_ws) & np.isnan(pw), empty_rated_bins_fill_value, pw)

    # For bins with insufficient data, fill power with site mean power curve if provided
    if site_mean_pc_df is not None:
        pw = np.where(valid, pw, np.interp(bin_mid, site_mean_pc_df["bin_mid"], site_mean_pc_df["pw_clipped"]))

    # Clip power below zero and above rated if requested
    pw = _clip_lower(pw, 0)
    if clip_to_rated:
        pw = _clip_upper(pw, rated_power)

    pw_sem = _ffill_bfill(pw_sem)

    # missing data at low wind speed can be filled with 0
    missing_at_low_ws = np.logical_and.accumulate(np.isnan(pw))
    pw = np.where(missing_at_low_ws, 0, pw)
    pw_sem = np.where(missing_at_low_ws, 0, pw_sem)

    # revisit in future, an alternative is filling in with SCADA power curve
    pw = _interpolate_forward(pw)

    # interpolate power and ci to bin mid
    pw_at_mid = _clip_lower(np.interp(bin_mid, ws, pw), 0)
    if clip_to_rated:
        pw_at_mid = _clip_upper(pw_at_mid, rated_power)
    with np.errstate(divide="ignore", invalid="ignore"):
        pw_sem_at_mid = pw_sem / pw * pw_at_mid
    pw_sem_at_mid = np.where(np.isnan(pw_sem_at_mid), 0, pw_sem_at_mid)
    pw_sem_at_mid = _clip_lower_and_upper(pw_sem_at_mid, lower=0, upper=pw_sem)

    new_cols = {
        raw_pw_col: raw_pw,
        raw_hours_col: raw_hours,
        valid_col: valid,
        pw_col: pw,
        hours_col: hours,
        ws_col: ws,
        pw_sem_col: pw_sem,
        pw_at_mid_col: pw_at_mid,
        pw_sem_at_mid_col: pw_sem_at_mid,
    }
    cols = {col: new_cols.get(col, pp_df[col].array) for col in pp_df.columns} | new_cols
    pp_df = pd.DataFrame(cols, index=pp_df.index)

    if any(pd.isna(values).any() for col, values in cols.items() if col != raw_pw_col):
        msg = "pp_df has missing values"
        result_manager.warning(msg)

    return pp_df


def _add_uplift_cols_to_pp_df(pp_df: pd.DataFrame, *, confidence_level: float, t_values: np.ndarray) -> pd.DataFrame:
    low_label, high_label = percentile_labels(confidence_level)
    new_pp_df = pp_df.copy()
    # calculations needed for uplift vs wind speed plot
    new_pp_df["uplift_kw"] = new_pp_df["pw_at_mid_post"] - new_pp_df["pw_at_mid_expected"]
    new_pp_df["uplift_kw_se"] = np.sqrt(new_pp_df["pw_sem_at_mid_post"] ** 2 + new_pp_df["pw_sem_at_mid_expected"] ** 2)
    new_pp_df[f"uplift_p{low_label}_kw"] = new_pp_df["uplift_kw"] + new_pp_df["uplift_kw_se"] * t_values
    new_pp_df[f"uplift_p{high_label}_kw"] = new_pp_df["uplift_kw"] - new_pp_df["uplift_kw_se"] * t_values

    # calculations needed for relative Cp plots
    new_pp_df["relative_cp_baseline"] = new_pp_df["pw_at_mid_expected"] / new_pp_df["bin_mid"] ** 3
    max_baseline_cp = new_pp_df["relative_cp_baseline"].max()
    new_pp_df["relative_cp_baseline"] = new_pp_df["relative_cp_baseline"] / max_baseline_cp
    new_pp_df["relative_cp_post"] = new_pp_df["pw_at_mid_post"] / new_pp_df["bin_mid"] ** 3 / max_baseline_cp
    new_pp_df["relative_cp_sem_at_mid_expected"] = (
        new_pp_df["pw_sem_at_mid_expected"] / new_pp_df["bin_mid"] ** 3 / max_baseline_cp
    )
    new_pp_df["relative_cp_sem_at_mid_post"] = (
        new_pp_df["pw_sem_at_mid_post"] / new_pp_df["bin_mid"] ** 3 / max_baseline_cp
    )

    return new_pp_df


def _select_site_mean_pc(
    *,
    wtg: Turbine,
    site_mean_pc_df: pd.DataFrame | None,
    site_mean_pc_per_ttype: dict[str, pd.DataFrame] | None,
) -> pd.DataFrame | None:
    """Return the site mean power curve to gap-fill with for the turbine type of `wtg`."""
    if site_mean_pc_per_ttype is None:
        return site_mean_pc_df
    if site_mean_pc_df is not None:
        msg = "pass only one of site_mean_pc_df and site_mean_pc_per_ttype"
        raise ValueError(msg)
    ttype = wtg.turbine_type.turbine_type
    if ttype not in site_mean_pc_per_ttype:
        msg = (
            f"site_mean_pc_per_ttype has no power curve for turbine type {ttype!r} "
            f"(needed for {wtg.name}); available types: {sorted(site_mean_pc_per_ttype)}"
        )
        raise ValueError(msg)
    return site_mean_pc_per_ttype[ttype]


def _bin_t_values(pp_df: pd.DataFrame, *, p_high: float, timebase_s: int) -> np.ndarray:
    return t.ppf(
        p_high,
        np.minimum(pp_df["hours_pre"].clip(lower=2), pp_df["hours_post"].clip(lower=2)) * 3600 / timebase_s - 1,
    )


def _check_plot_cfg_needs_uplift_cols(*, plot_cfg: PlotConfig | None, add_uplift_cols: bool) -> None:
    if not add_uplift_cols and plot_cfg is not None:
        msg = "plot_cfg must be None when add_uplift_cols is False"
        raise ValueError(msg)


def _weigh_pp(
    pp_df: pd.DataFrame,
    *,
    lt_df: pd.DataFrame | None,
    cfg: WindUpConfig,
    ws_col: str,
    rated_power: float,
    confidence_level: float,
    add_uplift_cols: bool,
) -> tuple[dict, pd.DataFrame]:
    """Weight the binned pre and post power curves into an uplift.

    The bins are weighted by the long term hours of `lt_df`, or by the post period's own hours when it is None.
    """
    if lt_df is not None:
        pp_df = pp_df.merge(lt_df[["hours_per_year", "bin_mid"]], on="bin_mid", how="left")
        pp_df = pp_df.set_index("bin_mid", drop=False)
        pp_df.index.name = f"{ws_col}_bin_mid"
        pp_df["hours_for_mwh_calc"] = pp_df["hours_per_year"].fillna(0)
    else:
        pp_df["hours_for_mwh_calc"] = pp_df["hours_post_raw"].fillna(0)
    pp_df["f"] = pp_df["hours_for_mwh_calc"] / pp_df["hours_for_mwh_calc"].sum()

    if lt_df is not None:
        pp_df_invalid = pp_df[pp_df["is_invalid_bin"]]
        mwh_invalid_bins = (
            pp_df_invalid["hours_for_mwh_calc"].sum()
            * (pp_df_invalid["f"] * pp_df_invalid["pw_at_mid_pre"]).sum()
            / 1000
        )
        pre_mwh = pp_df["hours_for_mwh_calc"].sum() * (pp_df["f"] * pp_df["pw_at_mid_pre"]).sum() / 1000
        missing_bins_unc_scale_factor = 1 / (1 - mwh_invalid_bins / pre_mwh)
    else:
        missing_bins_unc_scale_factor = 1

    pp_daterange = (
        cfg.analysis_last_dt_utc_start + pd.Timedelta(seconds=cfg.timebase_s)
    ) - cfg.analysis_first_dt_utc_start
    pp_possible_hours = pp_daterange.total_seconds() / 3600

    pp_df["pw_at_mid_expected"] = pp_df["pw_at_mid_post"]
    pp_df["pw_sem_at_mid_expected"] = pp_df["pw_sem_at_mid_post"]
    use_pre_for_expected = ~pp_df["is_invalid_bin"]
    if cfg.use_rated_invalid_bins:
        rated_ws = _calc_rated_ws(pp_df=pp_df, pw_col="pw_at_mid_pre", rated_power=rated_power)
        use_pre_for_expected = use_pre_for_expected | (pp_df["bin_mid"] >= rated_ws)
    pp_df.loc[use_pre_for_expected, "pw_at_mid_expected"] = pp_df.loc[use_pre_for_expected, "pw_at_mid_pre"]
    pp_df.loc[use_pre_for_expected, "pw_sem_at_mid_expected"] = pp_df.loc[
        use_pre_for_expected,
        "pw_sem_at_mid_pre",
    ]

    expected_post_mwh = (pp_df["pw_at_mid_expected"] * pp_df["hours_for_mwh_calc"]).sum() / 1000
    expected_post_se_mwh = (
        pp_df["hours_for_mwh_calc"].sum() * np.sqrt(((pp_df["f"] * pp_df["pw_sem_at_mid_expected"]) ** 2).sum()) / 1000
    )

    post_mwh = (pp_df["pw_at_mid_post"] * pp_df["hours_for_mwh_calc"]).sum() / 1000
    post_se_mwh = (
        pp_df["hours_for_mwh_calc"].sum() * np.sqrt(((pp_df["f"] * pp_df["pw_sem_at_mid_post"]) ** 2).sum()) / 1000
    )

    uplift_mwh = post_mwh - expected_post_mwh

    uplift_se_mwh = np.sqrt(expected_post_se_mwh**2 + post_se_mwh**2)

    valid_count = round(
        np.minimum(pp_df["hours_pre"].sum(), pp_df["hours_post"].sum()) * 3600 / cfg.timebase_s,
    )
    p_low = (1 - confidence_level) / 2
    p_high = 1 - p_low
    t_value_one_sigma = t.ppf(
        norm.cdf(1),
        valid_count - 1,
    )
    unc_one_sigma_mwh = uplift_se_mwh * t_value_one_sigma

    if add_uplift_cols:
        t_values = _bin_t_values(pp_df, p_high=p_high, timebase_s=cfg.timebase_s)
        pp_df = _add_uplift_cols_to_pp_df(pp_df, confidence_level=confidence_level, t_values=t_values)

    pp_valid_hours_pre = pp_df["hours_pre"].sum()
    pp_valid_hours_post = pp_df["hours_post"].sum()
    pp_valid_hours = pp_valid_hours_pre + pp_valid_hours_post

    pp_results = {
        "time_calculated": pd.Timestamp.now("UTC"),
        "uplift_frc": uplift_mwh / expected_post_mwh,
        "unc_one_sigma_frc": unc_one_sigma_mwh / expected_post_mwh * missing_bins_unc_scale_factor,
        "t_value_one_sigma": t_value_one_sigma,
        "missing_bins_unc_scale_factor": missing_bins_unc_scale_factor,
        "pp_valid_hours_pre": pp_valid_hours_pre,
        "pp_valid_hours_post": pp_valid_hours_post,
        "pp_valid_hours": pp_valid_hours,
        "pp_data_coverage": pp_valid_hours / pp_possible_hours,
        "pp_invalid_bin_count": pp_df["is_invalid_bin"].sum(),
    }

    return pp_results, pp_df


def _pre_post_pp_analysis(
    *,
    cfg: WindUpConfig,
    test_wtg: Turbine,
    ref_name: str,
    lt_df: pd.DataFrame | None,
    pre_df: pd.DataFrame,
    post_df: pd.DataFrame,
    ws_col: str,
    pw_col: str,
    wd_col: str,
    plot_cfg: PlotConfig | None,
    confidence_level: float = 0.9,
    test_df: pd.DataFrame | None = None,
    reverse: bool = False,
    site_mean_pc_df: pd.DataFrame | None = None,
    site_mean_pc_per_ttype: dict[str, pd.DataFrame] | None = None,
    add_uplift_cols: bool = True,
    with_campaign: bool = False,
) -> tuple[dict, pd.DataFrame]:
    """Calculate the pre-post power curve uplift of the test turbine.

    Set `add_uplift_cols` False to leave the uplift and relative Cp columns out of the returned frame, e.g. when only
    the results dictionary is used; `plot_cfg` must then be None.

    With `with_campaign` and a long term distribution, the results also hold, under `CAMPAIGN_RESULTS`, the results
    of the same binned power curves weighted by the post period's hours.
    """
    _check_plot_cfg_needs_uplift_cols(plot_cfg=plot_cfg, add_uplift_cols=add_uplift_cols)
    wtg_for_turbine_type = test_wtg
    test_name = test_wtg.name
    if reverse:
        with contextlib.suppress(StopIteration):
            wtg_for_turbine_type = next(x for x in cfg.asset.wtgs if x.name == ref_name)
        test_name, ref_name = ref_name, test_name
        pre_df, post_df = post_df, pre_df
        ws_col = ws_col.replace("ref", "test")
        pw_col = pw_col.replace("test", "ref")
    cutout_ws = wtg_for_turbine_type.turbine_type.cutout_ws_mps
    rated_power = wtg_for_turbine_type.turbine_type.rated_power_kw
    site_mean_pc_df = _select_site_mean_pc(
        wtg=wtg_for_turbine_type, site_mean_pc_df=site_mean_pc_df, site_mean_pc_per_ttype=site_mean_pc_per_ttype
    )

    ws_bin_edges = np.arange(0, cutout_ws + cfg.ws_bin_width, cfg.ws_bin_width)

    pre_pp_df = _pp_raw_df(
        pre_df, "pre", ws_col=ws_col, ws_bin_edges=ws_bin_edges, pw_col=pw_col, timebase_s=cfg.timebase_s
    )
    post_pp_df = _pp_raw_df(
        post_df, "post", ws_col=ws_col, ws_bin_edges=ws_bin_edges, pw_col=pw_col, timebase_s=cfg.timebase_s
    )

    pre_pp_df = _cook_pp(
        pp_df=pre_pp_df,
        pre_or_post="pre",
        ws_bin_width=cfg.ws_bin_width,
        rated_power=rated_power,
        clip_to_rated=cfg.clip_rated_power_pp,
        site_mean_pc_df=site_mean_pc_df,
    )
    post_pp_df = _cook_pp(
        pp_df=post_pp_df,
        pre_or_post="post",
        ws_bin_width=cfg.ws_bin_width,
        rated_power=rated_power,
        clip_to_rated=cfg.clip_rated_power_pp,
        site_mean_pc_df=site_mean_pc_df,
    )
    pp_df = pre_pp_df.merge(
        post_pp_df[[x for x in post_pp_df.columns if x not in pre_pp_df.columns]],
        on=pre_pp_df.index.name,
        how="inner",
    )
    pp_df["is_invalid_bin"] = (~pp_df["pre_valid"]) | (~pp_df["post_valid"])
    unweighted_pp_df = pp_df.copy() if with_campaign and lt_df is not None else None
    pp_results, pp_df = _weigh_pp(
        pp_df,
        lt_df=lt_df,
        cfg=cfg,
        ws_col=ws_col,
        rated_power=rated_power,
        confidence_level=confidence_level,
        add_uplift_cols=add_uplift_cols,
    )
    if unweighted_pp_df is not None:
        pp_results[CAMPAIGN_RESULTS], _ = _weigh_pp(
            unweighted_pp_df,
            lt_df=None,
            cfg=cfg,
            ws_col=ws_col,
            rated_power=rated_power,
            confidence_level=confidence_level,
            add_uplift_cols=False,
        )

    if plot_cfg is not None:
        plot_pre_post_pp_analysis(
            test_name=test_name,
            ref_name=ref_name,
            pp_df=pp_df,
            pre_df=pre_df,
            post_df=post_df,
            ws_col=ws_col,
            pw_col=pw_col,
            wd_col=wd_col,
            timebase_s=cfg.timebase_s,
            plot_cfg=plot_cfg,
            confidence_level=confidence_level,
        )

        if test_df is not None:
            test_df_pp_period = test_df[
                cfg.analysis_first_dt_utc_start : cfg.analysis_last_dt_utc_start  # type: ignore[misc]
            ]
            plot_pp_data_coverage(
                test_name=test_name,
                ref_name=ref_name,
                pp_df=pp_df,
                test_df_pp_period=test_df_pp_period,
                ws_bin_width=cfg.ws_bin_width,
                timebase_s=cfg.timebase_s,
                plot_cfg=plot_cfg,
            )

    return pp_results, pp_df


def _calc_power_only_and_reversed_uplifts(
    *,
    cfg: WindUpConfig,
    test_wtg: Turbine,
    ref_name: str,
    lt_df: pd.DataFrame,
    pre_df: pd.DataFrame,
    post_df: pd.DataFrame,
    pw_col: str,
    wd_col: str,
    confidence_level: float = 0.9,
    site_mean_pc_df: pd.DataFrame | None = None,
    site_mean_pc_per_ttype: dict[str, pd.DataFrame] | None = None,
    with_campaign: bool = False,
) -> tuple[dict, dict]:
    """Return the results of the power only analysis and of its reversal."""
    # calculate power only forward result
    pre_power_only = pre_df.copy()
    pre_power_only["ref_ws_power_only_detrended"] = (
        pre_power_only["ref_ws_est_from_power_only"] * pre_power_only["ws_rom"]
    )
    post_power_only = post_df.copy()
    post_power_only["ref_ws_power_only_detrended"] = (
        post_power_only["ref_ws_est_from_power_only"] * post_power_only["ws_rom"]
    )
    power_only_results, _ = _pre_post_pp_analysis(
        cfg=cfg,
        test_wtg=test_wtg,
        ref_name=ref_name,
        lt_df=lt_df,
        pre_df=pre_power_only,
        post_df=post_power_only,
        ws_col="ref_ws_power_only_detrended",
        pw_col=pw_col,
        wd_col=wd_col,
        plot_cfg=None,
        confidence_level=confidence_level,
        site_mean_pc_df=site_mean_pc_df,
        site_mean_pc_per_ttype=site_mean_pc_per_ttype,
        add_uplift_cols=False,
        with_campaign=with_campaign,
    )

    # need to predict the reference wind speed using the test wind speed for reverse analysis
    pre_power_only["test_ws_power_only_detrended"] = (
        pre_power_only["test_ws_est_from_power_only"] / pre_power_only["ws_rom"]
    )
    post_power_only["test_ws_power_only_detrended"] = (
        post_power_only["test_ws_est_from_power_only"] / post_power_only["ws_rom"]
    )
    reversed_results, _ = _pre_post_pp_analysis(
        cfg=cfg,
        test_wtg=test_wtg,
        ref_name=ref_name,
        lt_df=lt_df,
        pre_df=pre_power_only,
        post_df=post_power_only,
        ws_col="ref_ws_power_only_detrended",
        pw_col=pw_col,
        wd_col=wd_col,
        plot_cfg=None,
        confidence_level=confidence_level,
        reverse=True,
        site_mean_pc_df=site_mean_pc_df,
        site_mean_pc_per_ttype=site_mean_pc_per_ttype,
        add_uplift_cols=False,
        with_campaign=with_campaign,
    )
    return power_only_results, reversed_results


def _add_reversal(pp_results: dict, *, power_only_results: dict | None, reversed_results: dict | None) -> None:
    """Adjust the uplift of `pp_results` by half the reversal error, which also bounds its uncertainty from below.

    Without power only and reversed results, as for a turbine compared with itself, the reversal error is zero.
    """
    if power_only_results is None or reversed_results is None:
        poweronly_uplift_frc = np.nan
        reversed_uplift_frc = np.nan
        reversal_error = 0.0
    else:
        poweronly_uplift_frc = power_only_results["uplift_frc"]
        reversed_uplift_frc = reversed_results["uplift_frc"]
        reversal_error = reversed_uplift_frc - poweronly_uplift_frc
    pp_results["uplift_noadj_frc"] = pp_results["uplift_frc"]
    pp_results["unc_one_sigma_noadj_frc"] = pp_results["unc_one_sigma_frc"]

    pp_results["poweronly_uplift_frc"] = poweronly_uplift_frc
    pp_results["reversed_uplift_frc"] = reversed_uplift_frc
    pp_results["reversal_error"] = reversal_error
    pp_results["uplift_frc"] = pp_results["uplift_noadj_frc"] + reversal_error / 2
    pp_results["unc_one_sigma_lowerbound_frc"] = abs(reversal_error) / 2
    pp_results["unc_one_sigma_frc"] = max(
        pp_results["unc_one_sigma_noadj_frc"],
        pp_results["unc_one_sigma_lowerbound_frc"],
    )


def _pre_post_pp_analysis_with_reversal(
    *,
    cfg: WindUpConfig,
    test_wtg: Turbine,
    ref_name: str,
    lt_df: pd.DataFrame | None,
    pre_df: pd.DataFrame,
    post_df: pd.DataFrame,
    ws_col: str,
    pw_col: str,
    wd_col: str,
    plot_cfg: PlotConfig | None,
    confidence_level: float = 0.9,
    test_df: pd.DataFrame | None = None,
    site_mean_pc_df: pd.DataFrame | None = None,
    site_mean_pc_per_ttype: dict[str, pd.DataFrame] | None = None,
    add_uplift_cols: bool = True,
    with_campaign: bool = False,
) -> tuple[dict, pd.DataFrame]:
    pp_results, pp_df = _pre_post_pp_analysis(
        cfg=cfg,
        test_wtg=test_wtg,
        ref_name=ref_name,
        lt_df=lt_df,
        pre_df=pre_df,
        post_df=post_df,
        ws_col=ws_col,
        pw_col=pw_col,
        wd_col=wd_col,
        plot_cfg=plot_cfg,
        confidence_level=confidence_level,
        test_df=test_df,
        site_mean_pc_df=site_mean_pc_df,
        site_mean_pc_per_ttype=site_mean_pc_per_ttype,
        add_uplift_cols=add_uplift_cols,
        with_campaign=with_campaign,
    )

    if test_wtg.name == ref_name:
        power_only_results = None
        reversed_results = None
    else:
        power_only_results, reversed_results = _calc_power_only_and_reversed_uplifts(
            cfg=cfg,
            test_wtg=test_wtg,
            ref_name=ref_name,
            lt_df=lt_df,
            pre_df=pre_df,
            post_df=post_df,
            pw_col=pw_col,
            wd_col=wd_col,
            confidence_level=confidence_level,
            site_mean_pc_df=site_mean_pc_df,
            site_mean_pc_per_ttype=site_mean_pc_per_ttype,
            with_campaign=with_campaign,
        )
    uplift_before_adjustments = pp_results["uplift_frc"]
    _add_reversal(pp_results, power_only_results=power_only_results, reversed_results=reversed_results)
    if CAMPAIGN_RESULTS in pp_results:
        _add_reversal(
            pp_results[CAMPAIGN_RESULTS],
            power_only_results=None if power_only_results is None else power_only_results[CAMPAIGN_RESULTS],
            reversed_results=None if reversed_results is None else reversed_results[CAMPAIGN_RESULTS],
        )
    if plot_cfg is not None:
        logger.info(f"\nresults for test={test_wtg.name} ref={ref_name}:\n")
        logger.info(f"hours pre = {pp_results['pp_valid_hours_pre']:.1f}")
        logger.info(f"hours post = {pp_results['pp_valid_hours_post']:.1f}")
        logger.info(f"\nuplift estimate before adjustments = {100 * uplift_before_adjustments:.1f} %")

        logger.info(f"\npower only uplift estimate = {100 * pp_results['poweronly_uplift_frc']:.1f} %")
        logger.info(f"reversed (power only) uplift estimate = {100 * pp_results['reversed_uplift_frc']:.1f} %\n")

    return pp_results, pp_df


def _bootstrap_columns(*, test_name: str, ref_name: str, ws_col: str, pw_col: str) -> list[str]:
    """List the columns of the pre and post data which the analysis of a bootstrap sample reads."""
    cols = [ws_col, pw_col]
    if test_name != ref_name:
        cols += ["ref_ws_est_from_power_only", "test_ws_est_from_power_only", "ws_rom", pw_col.replace("test", "ref")]
    return list(dict.fromkeys(cols))


def _random_rows_in_index_order(df: pd.DataFrame, *, size: int | np.integer, rng: np.random.Generator) -> pd.DataFrame:
    """Draw `size` rows of `df` without replacement and order them by index."""
    if not df.index.is_unique:
        return df.loc[rng.choice(df.index, size=size, replace=False)].sort_index()
    ilocs = rng.choice(len(df), size=size, replace=False)
    if df.index.is_monotonic_increasing:
        is_drawn = np.zeros(len(df), dtype=bool)
        is_drawn[ilocs] = True
        return df.iloc[np.flatnonzero(is_drawn)]
    return df.iloc[ilocs[df.index.take(ilocs).argsort()]]


def _blocks_in_index_order(
    df: pd.DataFrame, blocks: np.ndarray, *, block_size: int, index_is_unique: bool
) -> pd.DataFrame:
    """Take `blocks` of `block_size` consecutive rows of `df`, which is ordered by index, and order them by index."""
    if index_is_unique:
        unique_blocks, repeats = np.unique(blocks, return_counts=True)
        ilocs = (block_size * unique_blocks[:, None] + np.arange(block_size)[None, :]).flatten()
        # a row of a block drawn more than once is repeated in place, as sorting the positions would do
        return df.iloc[np.repeat(ilocs, np.repeat(repeats, block_size))]
    ilocs = (block_size * blocks[:, None] + np.arange(block_size)[None, :]).flatten()
    return df.iloc[ilocs].sort_index()


def _block_bootstrap_sample(
    pre_df: pd.DataFrame, post_df: pd.DataFrame, *, rng: np.random.Generator
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Draw one block bootstrap sample of the pre and post data.

    Each frame is randomly trimmed to a whole number of equal blocks, then the same blocks are drawn with replacement
    from both. The samples are ordered by the original index and returned with a new index.
    """
    num_blocks = rng.choice([9, 10, 11])
    block_size_pre = math.floor(len(pre_df) / num_blocks)
    block_size_post = math.floor(len(post_df) / num_blocks)
    # randomly remove rows to make the dataframes the perfect length
    pre_df_trim = _random_rows_in_index_order(pre_df, size=num_blocks * block_size_pre, rng=rng)
    post_df_trim = _random_rows_in_index_order(post_df, size=num_blocks * block_size_post, rng=rng)

    blocks = rng.choice(num_blocks, size=num_blocks, replace=True)

    pre_sample = _blocks_in_index_order(
        pre_df_trim, blocks, block_size=block_size_pre, index_is_unique=pre_df.index.is_unique
    )
    post_sample = _blocks_in_index_order(
        post_df_trim, blocks, block_size=block_size_post, index_is_unique=post_df.index.is_unique
    )
    return pre_sample.reset_index(drop=True), post_sample.reset_index(drop=True)


def _bootstrap_summary(
    bootstrapped_uplifts: np.ndarray, *, confidence_level: float
) -> tuple[float, float, float, float]:
    """Return the median, the lower and upper percentiles and the one sigma uncertainty of the bootstrapped uplifts.

    All are NaN when half or more of the samples have no uplift.
    """
    if np.isnan(bootstrapped_uplifts).sum() < 0.5 * len(bootstrapped_uplifts):
        median = float(np.nanmedian(bootstrapped_uplifts))
        lower = float(np.nanpercentile(bootstrapped_uplifts, 100 * (1 - confidence_level) / 2))
        upper = float(np.nanpercentile(bootstrapped_uplifts, 100 * (1 - (1 - confidence_level) / 2)))
        unc_one_sigma = (upper - lower) / 2 / norm.ppf((1 + confidence_level) / 2)
        return median, lower, upper, unc_one_sigma
    return np.nan, np.nan, np.nan, np.nan


def _add_bootstrap(pp_results: dict, *, unc_one_sigma: float, confidence_level: float) -> None:
    """Add the bootstrap uncertainty to `pp_results`, and the confidence interval of the uplift it gives."""
    pp_results["unc_one_sigma_bootstrap_frc"] = unc_one_sigma
    pp_results["unc_one_sigma_frc"] = max(
        pp_results["unc_one_sigma_frc"],
        pp_results["unc_one_sigma_bootstrap_frc"],
    )
    p_low_pct, p_high_pct = percentile_labels(confidence_level)
    half_width = pp_results["unc_one_sigma_frc"] * norm.ppf((1 + confidence_level) / 2)
    pp_results[f"uplift_p{p_low_pct}_frc"] = pp_results["uplift_frc"] + half_width
    pp_results[f"uplift_p{p_high_pct}_frc"] = pp_results["uplift_frc"] - half_width


def pre_post_pp_analysis_with_reversal_and_bootstrapping(
    *,
    cfg: WindUpConfig,
    test_wtg: Turbine,
    ref_name: str,
    lt_df: pd.DataFrame | None,
    pre_df: pd.DataFrame,
    post_df: pd.DataFrame,
    ws_col: str,
    pw_col: str,
    wd_col: str,
    plot_cfg: PlotConfig | None,
    random_seed: int,
    confidence_level: float = 0.9,
    test_df: pd.DataFrame | None = None,
    site_mean_pc_df: pd.DataFrame | None = None,
    site_mean_pc_per_ttype: dict[str, pd.DataFrame] | None = None,
) -> tuple[dict, pd.DataFrame]:
    """Perform pre-post analysis with reversal and block bootstrapping uncertainty analysis.

    :param cfg: WindUpConfig object
    :param test_wtg: Turbine object for the test turbine
    :param ref_name: name of the reference turbine
    :param lt_df: long term data DataFrame
    :param pre_df: pre period DataFrame
    :param post_df: post period DataFrame
    :param ws_col: wind speed column name
    :param pw_col: power column name
    :param wd_col: wind direction column name
    :param plot_cfg: PlotConfig object
    :param random_seed: random seed for reproducibility
    :param confidence_level: confidence level
    :param test_df: test data DataFrame
    :param site_mean_pc_df: single site mean power curve for filling invalid bins if per-type curves are not supplied
    :param site_mean_pc_per_ttype: curves for filling invalid bins by turbine type. Reversal uses the reference
        turbine type when available and the test turbine type for non-turbine references.
    :return: tuple of results dictionary and DataFrame
    """
    validate_confidence_level(confidence_level)
    with_campaign = cfg.report_campaign_uplift and lt_df is not None
    pp_results, pp_df = _pre_post_pp_analysis_with_reversal(
        cfg=cfg,
        test_wtg=test_wtg,
        ref_name=ref_name,
        lt_df=lt_df,
        pre_df=pre_df,
        post_df=post_df,
        ws_col=ws_col,
        pw_col=pw_col,
        wd_col=wd_col,
        plot_cfg=plot_cfg,
        confidence_level=confidence_level,
        test_df=test_df,
        site_mean_pc_df=site_mean_pc_df,
        site_mean_pc_per_ttype=site_mean_pc_per_ttype,
        with_campaign=with_campaign,
    )

    bootstrap_cols = _bootstrap_columns(test_name=test_wtg.name, ref_name=ref_name, ws_col=ws_col, pw_col=pw_col)
    pre_df_dropna = pre_df.dropna(subset=[ws_col, pw_col, wd_col])[bootstrap_cols]
    post_df_dropna = post_df.dropna(subset=[ws_col, pw_col, wd_col])[bootstrap_cols]

    n_samples = (
        cfg.bootstrap_runs_override
        if cfg.bootstrap_runs_override is not None
        else round(40 * (1 / (1 - confidence_level)))
    )
    if plot_cfg is not None:
        logger.info(f"Running block bootstrapping uncertainty analysis n_samples = {n_samples}")
    bootstrapped_uplifts = np.empty(n_samples)
    bootstrapped_uplifts[:] = np.nan
    bootstrapped_campaign_uplifts = bootstrapped_uplifts.copy()
    rng = np.random.default_rng(seed=random_seed)
    for n in tqdm(range(n_samples)):
        pre_df_, post_df_ = _block_bootstrap_sample(pre_df_dropna, post_df_dropna, rng=rng)

        try:
            sample_results, _ = _pre_post_pp_analysis_with_reversal(
                cfg=cfg,
                test_wtg=test_wtg,
                ref_name=ref_name,
                lt_df=lt_df,
                pre_df=pre_df_,
                post_df=post_df_,
                ws_col=ws_col,
                pw_col=pw_col,
                wd_col=wd_col,
                plot_cfg=None,
                confidence_level=confidence_level,
                site_mean_pc_df=site_mean_pc_df,
                site_mean_pc_per_ttype=site_mean_pc_per_ttype,
                add_uplift_cols=False,
                with_campaign=with_campaign,
            )
            bootstrapped_uplifts[n] = sample_results["uplift_frc"]
            if with_campaign:
                bootstrapped_campaign_uplifts[n] = sample_results[CAMPAIGN_RESULTS]["uplift_frc"]
        except RuntimeError:
            result_manager.warning(f"RuntimeError on sample {n}")
            bootstrapped_uplifts[n] = np.nan
            bootstrapped_campaign_uplifts[n] = np.nan

    median, lower, upper, unc_one_sigma = _bootstrap_summary(bootstrapped_uplifts, confidence_level=confidence_level)

    if plot_cfg is not None:
        msg = (
            f"block bootstrapping uncertainty analysis results (conf={percent_label(confidence_level)}%):"
            f"\n  median = {100 * median:.1f} %"
            f"\n  lower = {100 * lower:.1f} %"
            f"\n  upper = {100 * upper:.1f} %"
            f"\n  unc_one_sigma = {100 * unc_one_sigma:.1f} %"
        )
        logger.info(msg)

    p_low_pct, p_high_pct = percentile_labels(confidence_level)
    upper_key = f"uplift_p{p_low_pct}_frc"
    lower_key = f"uplift_p{p_high_pct}_frc"
    _add_bootstrap(pp_results, unc_one_sigma=unc_one_sigma, confidence_level=confidence_level)
    if with_campaign:
        campaign_results = pp_results.pop(CAMPAIGN_RESULTS)
        _add_bootstrap(
            campaign_results,
            unc_one_sigma=_bootstrap_summary(bootstrapped_campaign_uplifts, confidence_level=confidence_level)[3],
            confidence_level=confidence_level,
        )
        pp_results |= {
            f"{key}{CAMPAIGN_SUFFIX}": value for key, value in campaign_results.items() if key != "time_calculated"
        }
    if plot_cfg is not None:
        logger.info(f"\ncat A 1 sigma unc = {100 * pp_results['unc_one_sigma_noadj_frc']:.1f} %")
        if pp_results["unc_one_sigma_lowerbound_frc"] > 0.05 / 100:
            logger.info(f"abs reversal error / 2 = {100 * pp_results['unc_one_sigma_lowerbound_frc']:.1f} %")
        else:
            logger.info(f"abs reversal error / 2 = {100 * pp_results['unc_one_sigma_lowerbound_frc']:.3f} %")
        logger.info(f"bootstrap 1 sigma unc = {100 * pp_results['unc_one_sigma_bootstrap_frc']:.1f} %")
        logger.info(f"missing bins scale factor = {pp_results['missing_bins_unc_scale_factor']:.3f}")
        logger.info(f"final 1 sigma unc = {100 * pp_results['unc_one_sigma_frc']:.1f} %\n")

        logger.info(f"final uplift estimate = {100 * pp_results['uplift_frc']:.1f} %")
        logger.info(f"final P{p_high_pct} uplift estimate = {100 * pp_results[lower_key]:.1f} %")
        logger.info(f"final P{p_low_pct} uplift estimate = {100 * pp_results[upper_key]:.1f} %")

    return pp_results, pp_df
