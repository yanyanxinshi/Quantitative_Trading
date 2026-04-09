"""Stop-loss utilities for DQVR 3.5 using True Range based ATR."""

from __future__ import annotations

from typing import Sequence

import pandas as pd

from config.settings import ATR_MULT, ATR_PERIOD, LOSS_MAX


def compute_true_range(
    price_df: pd.DataFrame,
    *,
    symbol_col: str = "symbol",
    date_col: str = "date",
    high_col: str = "high",
    low_col: str = "low",
    close_col: str = "close",
) -> pd.DataFrame:
    _validate_columns(price_df, [date_col, high_col, low_col, close_col])

    df = price_df.copy()
    if symbol_col not in df.columns:
        df[symbol_col] = "__SINGLE__"

    df[date_col] = pd.to_datetime(df[date_col])
    df = df.sort_values([symbol_col, date_col]).copy()

    # True Range components.
    prev_close = df.groupby(symbol_col, observed=False)[close_col].shift(1)
    hl = df[high_col] - df[low_col]
    hc = (df[high_col] - prev_close).abs()
    lc = (df[low_col] - prev_close).abs()

    tr_df = pd.concat([hl.rename("hl"), hc.rename("hc"), lc.rename("lc")], axis=1)
    df["tr"] = tr_df.max(axis=1)
    return df


def compute_atr(
    price_df: pd.DataFrame,
    *,
    symbol_col: str = "symbol",
    date_col: str = "date",
    atr_period: int = ATR_PERIOD,
) -> pd.DataFrame:
    df = compute_true_range(price_df, symbol_col=symbol_col, date_col=date_col)
    # ATR is rolling mean of TR with fixed ATR_PERIOD from config.
    df["atr"] = df.groupby(symbol_col, observed=False)["tr"].transform(
        lambda s: s.rolling(window=atr_period, min_periods=atr_period).mean()
    )
    return df


def evaluate_stop_loss_signal(
    price_df: pd.DataFrame,
    *,
    entry_price: float,
    entry_date: pd.Timestamp,
    symbol: str | None = None,
    symbol_col: str = "symbol",
    date_col: str = "date",
    high_col: str = "high",
    close_col: str = "close",
    atr_period: int = ATR_PERIOD,
    atr_mult: float = ATR_MULT,
    loss_max: float = LOSS_MAX,
    as_of_date: pd.Timestamp | None = None,
) -> dict:
    _validate_columns(price_df, [date_col, high_col, close_col])
    df = price_df.copy()

    if symbol is not None:
        _validate_columns(df, [symbol_col])
        df = df.loc[df[symbol_col] == symbol].copy()

    df[date_col] = pd.to_datetime(df[date_col])
    df = df.sort_values(date_col).copy()
    entry_date = pd.to_datetime(entry_date)

    # Defensive anti-lookahead gate.
    if as_of_date is not None:
        as_of = pd.to_datetime(as_of_date)
        df = df.loc[df[date_col] <= as_of].copy()

    df = df.loc[df[date_col] >= entry_date].copy()
    if df.empty:
        return {
            "triggered": False,
            "trigger_type": "NONE",
            "dynamic_triggered": False,
            "absolute_triggered": False,
        }

    atr_df = compute_atr(df, symbol_col=symbol_col, date_col=date_col, atr_period=atr_period)
    atr_df["highest_high_since_entry"] = atr_df[high_col].cummax()

    # Dynamic stop: highest-high trail minus ATR band.
    atr_df["dynamic_stop_level"] = atr_df["highest_high_since_entry"] - atr_mult * atr_df["atr"]
    atr_df["dynamic_triggered"] = atr_df[close_col] < atr_df["dynamic_stop_level"]

    # Absolute stop: loss from entry reaches fixed cap.
    atr_df["loss_pct"] = (entry_price - atr_df[close_col]) / entry_price
    atr_df["absolute_triggered"] = atr_df["loss_pct"] >= loss_max

    latest = atr_df.iloc[-1]
    dynamic_triggered = bool(latest["dynamic_triggered"]) if pd.notna(latest["dynamic_triggered"]) else False
    absolute_triggered = bool(latest["absolute_triggered"])

    if dynamic_triggered:
        trigger_type = "DYNAMIC_ATR"
    elif absolute_triggered:
        trigger_type = "ABSOLUTE_LOSS"
    else:
        trigger_type = "NONE"

    return {
        "triggered": dynamic_triggered or absolute_triggered,
        "trigger_type": trigger_type,
        "dynamic_triggered": dynamic_triggered,
        "absolute_triggered": absolute_triggered,
        "close": float(latest[close_col]),
        "atr": float(latest["atr"]) if pd.notna(latest["atr"]) else None,
        "dynamic_stop_level": float(latest["dynamic_stop_level"]) if pd.notna(latest["dynamic_stop_level"]) else None,
        "loss_pct": float(latest["loss_pct"]),
        "date": latest[date_col],
    }


def _validate_columns(df: pd.DataFrame, required_cols: Sequence[str]) -> None:
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns: {missing}")
