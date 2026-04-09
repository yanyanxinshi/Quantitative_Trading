"""DQVR 3.5 的 PIT 数据加载辅助函数。"""

from __future__ import annotations

from typing import Sequence

import pandas as pd

from config.settings import MISSING_TOLERANCE


def apply_pit_lag(
    df: pd.DataFrame,
    *,
    symbol_col: str = "symbol",
    date_col: str = "date",
    lag_days: int = 2,
    value_cols: Sequence[str],
) -> pd.DataFrame:
    """按标的和时间排序后，对指定字段施加 PIT 滞后。"""
    working = df.copy()
    working[date_col] = pd.to_datetime(working[date_col])
    working = working.sort_values([symbol_col, date_col]).copy()

    for c in value_cols:
        working[c] = working.groupby(symbol_col, observed=False)[c].shift(lag_days)
    return working


def drop_by_missing_tolerance(
    df: pd.DataFrame,
    *,
    required_cols: Sequence[str],
    tolerance: float = MISSING_TOLERANCE,
) -> pd.DataFrame:
    """按字段缺失率阈值进行剔除。"""
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise KeyError(f"缺少必要列: {missing}")

    miss_ratio = df.loc[:, list(required_cols)].isna().mean(axis=1)
    return df.loc[miss_ratio <= tolerance].copy()
