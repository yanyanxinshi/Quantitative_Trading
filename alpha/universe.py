"""DQVR 3.5 的股票池过滤模块（仅使用当日收盘可见信息）。"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from config.settings import MARKET_CAP_MIN, MISSING_TOLERANCE, VOL_MIN


def build_universe_mask(
    df: pd.DataFrame,
    *,
    symbol_col: str = "symbol",
    date_col: str = "date",
    market_cap_col: str = "market_cap",
    amount_col: str = "amount",
    normal_trade_col: str = "is_normal_trade",
    st_flag_col: str = "is_st",
    name_col: str = "name",
    financial_cols: Sequence[str] | None = None,
) -> pd.Series:
    """
    根据 DQVR 3.5 规则生成股票池掩码。

    规则：
    1) 非 ST / *ST
    2) 市值 > MARKET_CAP_MIN
    3) 近 20 日平均成交额 > VOL_MIN
    4) 近 12 个月单次连续停牌 <= 20 天
    5) 近 60 日正常交易占比 > 90%
    6) 财务字段缺失率 <= MISSING_TOLERANCE
    """
    _validate_columns(
        df,
        required_cols=[symbol_col, date_col, market_cap_col, amount_col],
    )

    working = df.copy()
    working[date_col] = pd.to_datetime(working[date_col])
    working = working.sort_values([symbol_col, date_col]).copy()

    non_st_mask = _build_non_st_mask(working, st_flag_col=st_flag_col, name_col=name_col)
    market_cap_mask = working[market_cap_col] > MARKET_CAP_MIN

    avg_amount_20 = (
        working.groupby(symbol_col, observed=False)[amount_col]
        .transform(lambda s: s.rolling(window=20, min_periods=20).mean())
    )
    liquidity_mask = avg_amount_20 > VOL_MIN

    normal_trade = _build_normal_trade_flag(working, normal_trade_col=normal_trade_col)

    normal_ratio_60 = (
        normal_trade.groupby(working[symbol_col], observed=False)
        .transform(lambda s: s.astype(float).rolling(window=60, min_periods=60).mean())
    )
    normal_ratio_mask = normal_ratio_60 > 0.90

    suspended_flag = (~normal_trade).astype(int)
    max_consecutive_suspend_252 = (
        suspended_flag.groupby(working[symbol_col], observed=False)
        .transform(lambda s: s.rolling(window=252, min_periods=252).apply(_max_consecutive_ones, raw=True))
    )
    suspension_mask = max_consecutive_suspend_252 <= 20

    financial_mask = _build_financial_missing_mask(working, financial_cols=financial_cols)

    final_mask = (
        non_st_mask
        & market_cap_mask
        & liquidity_mask
        & normal_ratio_mask
        & suspension_mask
        & financial_mask
    )

    return final_mask.reindex(df.index)


def filter_universe(df: pd.DataFrame, **kwargs: object) -> pd.DataFrame:
    """返回通过股票池规则的样本。"""
    mask = build_universe_mask(df, **kwargs)
    return df.loc[mask.fillna(False)].copy()


def _build_non_st_mask(df: pd.DataFrame, *, st_flag_col: str, name_col: str) -> pd.Series:
    if st_flag_col in df.columns:
        return ~df[st_flag_col].fillna(False).astype(bool)

    if name_col in df.columns:
        names = df[name_col].fillna("").astype(str).str.upper().str.strip()
        return ~(names.str.startswith("ST") | names.str.startswith("*ST"))

    raise KeyError(f"需要 '{st_flag_col}' 或 '{name_col}' 来识别 ST 股票。")


def _build_normal_trade_flag(df: pd.DataFrame, *, normal_trade_col: str) -> pd.Series:
    if normal_trade_col not in df.columns:
        raise KeyError(f"缺少必要正常交易列: '{normal_trade_col}'")
    return df[normal_trade_col].fillna(False).astype(bool)


def _build_financial_missing_mask(
    df: pd.DataFrame,
    *,
    financial_cols: Sequence[str] | None,
) -> pd.Series:
    if not financial_cols:
        return pd.Series(True, index=df.index)

    missing_cols = [col for col in financial_cols if col not in df.columns]
    if missing_cols:
        raise KeyError(f"缺少财务字段: {missing_cols}")

    missing_ratio = df.loc[:, list(financial_cols)].isna().mean(axis=1)
    return missing_ratio <= MISSING_TOLERANCE


def _max_consecutive_ones(values: np.ndarray) -> float:
    max_run = 0
    current = 0
    for v in values:
        if v == 1:
            current += 1
            if current > max_run:
                max_run = current
        else:
            current = 0
    return float(max_run)


def _validate_columns(df: pd.DataFrame, required_cols: Sequence[str]) -> None:
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise KeyError(f"缺少必要列: {missing}")
