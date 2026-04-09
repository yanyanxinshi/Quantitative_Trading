"""Style and industry soft-constraint utilities for DQVR 3.5."""

from __future__ import annotations

from typing import Sequence

import pandas as pd

from config.settings import IND_WEIGHT_BASE, IND_WEIGHT_RELAX, PE_BOTTOM_PCT, STYLE_EXPOSURE_LIMIT


def compute_industry_cap(
    pe_history_df: pd.DataFrame,
    *,
    industry_col: str = "industry",
    date_col: str = "date",
    pe_col: str = "pe",
) -> pd.DataFrame:
    """
    Compute per-industry dynamic cap on each date.

    Rule:
    - default cap = IND_WEIGHT_BASE
    - if current PE <= 5-year rolling PE_BOTTOM_PCT quantile, cap = IND_WEIGHT_RELAX
    """
    _validate_columns(pe_history_df, [industry_col, date_col, pe_col])

    working = pe_history_df.copy()
    working[date_col] = pd.to_datetime(working[date_col])
    working = working.sort_values([industry_col, date_col]).copy()

    q_bottom = working.groupby(industry_col, observed=False)[pe_col].transform(
        lambda s: s.rolling(window=252 * 5, min_periods=252 * 5).quantile(PE_BOTTOM_PCT)
    )

    is_bottom_zone = working[pe_col] <= q_bottom
    working["industry_weight_cap"] = IND_WEIGHT_BASE
    working.loc[is_bottom_zone, "industry_weight_cap"] = IND_WEIGHT_RELAX

    return working[[industry_col, date_col, pe_col, "industry_weight_cap"]]


def check_industry_weights(
    portfolio_df: pd.DataFrame,
    industry_cap_df: pd.DataFrame,
    *,
    industry_col: str = "industry",
    weight_col: str = "weight",
    date_col: str = "date",
    cap_col: str = "industry_weight_cap",
) -> pd.DataFrame:
    """Check current portfolio industry weights against dynamic soft caps."""
    _validate_columns(portfolio_df, [industry_col, weight_col, date_col])
    _validate_columns(industry_cap_df, [industry_col, date_col, cap_col])

    p = portfolio_df.copy()
    p[date_col] = pd.to_datetime(p[date_col])

    caps = industry_cap_df.copy()
    caps[date_col] = pd.to_datetime(caps[date_col])

    ind_weight = p.groupby([date_col, industry_col], observed=False)[weight_col].sum().rename("industry_weight")
    ind_weight = ind_weight.reset_index()

    merged = ind_weight.merge(caps[[date_col, industry_col, cap_col]], on=[date_col, industry_col], how="left")
    merged[cap_col] = merged[cap_col].fillna(IND_WEIGHT_BASE)
    merged["within_cap"] = merged["industry_weight"] <= merged[cap_col]
    return merged


def check_style_exposure(
    exposure_df: pd.DataFrame,
    *,
    date_col: str = "date",
    portfolio_size_col: str = "portfolio_size_exposure",
    portfolio_vol_col: str = "portfolio_vol_exposure",
    benchmark_size_mean_col: str = "benchmark_size_mean",
    benchmark_size_std_col: str = "benchmark_size_std",
    benchmark_vol_mean_col: str = "benchmark_vol_mean",
    benchmark_vol_std_col: str = "benchmark_vol_std",
) -> pd.DataFrame:
    """
    Check style exposure bounds:
    portfolio exposure must lie within benchmark mean ± STYLE_EXPOSURE_LIMIT * std.
    """
    _validate_columns(
        exposure_df,
        [
            date_col,
            portfolio_size_col,
            portfolio_vol_col,
            benchmark_size_mean_col,
            benchmark_size_std_col,
            benchmark_vol_mean_col,
            benchmark_vol_std_col,
        ],
    )

    working = exposure_df.copy()
    working[date_col] = pd.to_datetime(working[date_col])

    size_low = working[benchmark_size_mean_col] - STYLE_EXPOSURE_LIMIT * working[benchmark_size_std_col]
    size_high = working[benchmark_size_mean_col] + STYLE_EXPOSURE_LIMIT * working[benchmark_size_std_col]
    vol_low = working[benchmark_vol_mean_col] - STYLE_EXPOSURE_LIMIT * working[benchmark_vol_std_col]
    vol_high = working[benchmark_vol_mean_col] + STYLE_EXPOSURE_LIMIT * working[benchmark_vol_std_col]

    working["size_within_limit"] = working[portfolio_size_col].between(size_low, size_high, inclusive="both")
    working["vol_within_limit"] = working[portfolio_vol_col].between(vol_low, vol_high, inclusive="both")
    working["style_within_limit"] = working["size_within_limit"] & working["vol_within_limit"]

    return working


def _validate_columns(df: pd.DataFrame, required_cols: Sequence[str]) -> None:
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns: {missing}")
