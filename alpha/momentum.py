"""DQVR 3.5 月末动量与拥挤度过滤。"""

from __future__ import annotations

import pandas as pd


def add_ma20_signal(
    df: pd.DataFrame,
    *,
    symbol_col: str = "symbol",
    date_col: str = "date",
    close_col: str = "close",
) -> pd.DataFrame:
    """计算 20 日均线及是否站上均线。"""
    out = df.copy()
    out[date_col] = pd.to_datetime(out[date_col])
    out = out.sort_values([symbol_col, date_col]).copy()

    out["ma20"] = out.groupby(symbol_col, observed=False)[close_col].transform(
        lambda s: s.rolling(window=20, min_periods=20).mean()
    )
    out["above_ma20"] = out[close_col] > out["ma20"]
    return out


def add_relative_excess_filter(
    stock_df: pd.DataFrame,
    industry_idx_df: pd.DataFrame,
    *,
    symbol_col: str = "symbol",
    industry_col: str = "industry",
    date_col: str = "date",
    close_col: str = "close",
    industry_close_col: str = "industry_close",
) -> pd.DataFrame:
    """计算 60 日相对行业超额收益及其历史 85% 分位过滤。"""
    s = stock_df.copy()
    s[date_col] = pd.to_datetime(s[date_col])
    s = s.sort_values([symbol_col, date_col]).copy()

    i = industry_idx_df.copy()
    i[date_col] = pd.to_datetime(i[date_col])

    merged = s.merge(i[[industry_col, date_col, industry_close_col]], on=[industry_col, date_col], how="left")

    merged["stock_ret_60d"] = merged.groupby(symbol_col, observed=False)[close_col].transform(
        lambda x: x / x.shift(60) - 1.0
    )
    merged["ind_ret_60d"] = merged.groupby(industry_col, observed=False)[industry_close_col].transform(
        lambda x: x / x.shift(60) - 1.0
    )
    merged["rel_excess_60d"] = merged["stock_ret_60d"] - merged["ind_ret_60d"]

    merged["rel_excess_60d_hist_85pct"] = merged.groupby(symbol_col, observed=False)["rel_excess_60d"].transform(
        lambda x: x.rolling(window=252, min_periods=60).quantile(0.85)
    )
    merged["below_85pct"] = merged["rel_excess_60d"] < merged["rel_excess_60d_hist_85pct"]
    return merged
