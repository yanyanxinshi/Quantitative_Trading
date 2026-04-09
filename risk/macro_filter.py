"""Macro breadth filter with Schmitt-trigger style state confirmation."""

from __future__ import annotations

from typing import Sequence

import pandas as pd

from config.settings import (
    BREADTH_CONFIRM_DAYS,
    BREADTH_STRONG,
    BREADTH_WEAK,
    SINGLE_CAP_NEUTRAL,
    SINGLE_CAP_STRONG,
    SINGLE_CAP_WEAK,
    TOTAL_CAP_NEUTRAL,
    TOTAL_CAP_STRONG,
    TOTAL_CAP_WEAK,
)


def compute_breadth(
    market_df: pd.DataFrame,
    *,
    date_col: str = "date",
    symbol_col: str = "symbol",
    close_col: str = "close",
    ma_window: int = 60,
) -> pd.DataFrame:
    """Compute daily market breadth ratio: close > MA60 proportion."""
    _validate_columns(market_df, [date_col, symbol_col, close_col])

    working = market_df.copy()
    working[date_col] = pd.to_datetime(working[date_col])
    working = working.sort_values([symbol_col, date_col]).copy()

    ma = working.groupby(symbol_col, observed=False)[close_col].transform(
        lambda s: s.rolling(window=ma_window, min_periods=ma_window).mean()
    )
    above_ma = working[close_col] > ma

    breadth = (
        pd.DataFrame({date_col: working[date_col], "above_ma": above_ma.astype(float)})
        .groupby(date_col, observed=False)["above_ma"]
        .mean()
        .rename("breadth")
        .reset_index()
        .sort_values(date_col)
    )
    return breadth


def run_schmitt_state_machine(
    breadth_df: pd.DataFrame,
    *,
    date_col: str = "date",
    breadth_col: str = "breadth",
) -> pd.DataFrame:
    """
    Apply Schmitt-trigger hysteresis state machine with confirmation-day counters.

    Hysteresis (迟滞) core principle
    --------------------------------
    Once a state is confirmed, it PERSISTS until a DIFFERENT state's
    entry condition is met for BREADTH_CONFIRM_DAYS consecutive days.
    This prevents rapid oscillation near threshold boundaries.

    Entry conditions per state:
    - STRONG:  breadth > BREADTH_STRONG for >= BREADTH_CONFIRM_DAYS
    - WEAK:    breadth < BREADTH_WEAK   for >= BREADTH_CONFIRM_DAYS
    - NEUTRAL: BREADTH_WEAK <= breadth <= BREADTH_STRONG for >= BREADTH_CONFIRM_DAYS

    Transition rules:
    - From STRONG:  stays until NEUTRAL or WEAK entry condition confirmed
    - From WEAK:    stays until NEUTRAL or STRONG entry condition confirmed
    - From NEUTRAL: stays until STRONG or WEAK entry condition confirmed
    """
    _validate_columns(breadth_df, [date_col, breadth_col])

    working = breadth_df.copy()
    working[date_col] = pd.to_datetime(working[date_col])
    working = working.sort_values(date_col).copy()

    states: list[str] = []
    strong_trace: list[int] = []
    weak_trace: list[int] = []
    neutral_trace: list[int] = []

    current_state = "NEUTRAL"
    strong_counter = 0
    weak_counter = 0
    neutral_counter = 0

    for b in working[breadth_col]:
        if pd.isna(b):
            # NaN: reset all counters, keep current state (no transition)
            strong_counter = 0
            weak_counter = 0
            neutral_counter = 0
        else:
            # Consecutive-day counters for each state's entry condition
            strong_counter = strong_counter + 1 if b > BREADTH_STRONG else 0
            weak_counter = weak_counter + 1 if b < BREADTH_WEAK else 0
            neutral_counter = neutral_counter + 1 if BREADTH_WEAK <= b <= BREADTH_STRONG else 0

            # Hysteresis: only transition when a DIFFERENT state's entry
            # condition is confirmed for BREADTH_CONFIRM_DAYS consecutive days
            if current_state != "STRONG" and strong_counter >= BREADTH_CONFIRM_DAYS:
                current_state = "STRONG"
            elif current_state != "WEAK" and weak_counter >= BREADTH_CONFIRM_DAYS:
                current_state = "WEAK"
            elif current_state != "NEUTRAL" and neutral_counter >= BREADTH_CONFIRM_DAYS:
                current_state = "NEUTRAL"
            # else: stay in current_state (hysteresis hold)

        states.append(current_state)
        strong_trace.append(strong_counter)
        weak_trace.append(weak_counter)
        neutral_trace.append(neutral_counter)

    working["strong_counter"] = strong_trace
    working["weak_counter"] = weak_trace
    working["neutral_counter"] = neutral_trace
    working["macro_state"] = states

    cap_lookup = {
        "STRONG": (TOTAL_CAP_STRONG, SINGLE_CAP_STRONG),
        "NEUTRAL": (TOTAL_CAP_NEUTRAL, SINGLE_CAP_NEUTRAL),
        "WEAK": (TOTAL_CAP_WEAK, SINGLE_CAP_WEAK),
    }
    working["total_cap"] = working["macro_state"].map(
        {k: v[0] for k, v in cap_lookup.items()}
    )
    working["single_name_cap"] = working["macro_state"].map(
        {k: v[1] for k, v in cap_lookup.items()}
    )

    return working


def build_macro_regime(
    market_df: pd.DataFrame,
    *,
    date_col: str = "date",
    symbol_col: str = "symbol",
    close_col: str = "close",
) -> pd.DataFrame:
    """End-to-end helper: compute breadth then Schmitt states and caps."""
    breadth = compute_breadth(
        market_df,
        date_col=date_col,
        symbol_col=symbol_col,
        close_col=close_col,
    )
    return run_schmitt_state_machine(breadth, date_col=date_col, breadth_col="breadth")


def _validate_columns(df: pd.DataFrame, required_cols: Sequence[str]) -> None:
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns: {missing}")
