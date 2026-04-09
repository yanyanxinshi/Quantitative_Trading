"""Position state machine utilities for DQVR 3.5."""

from __future__ import annotations

from typing import Sequence

import pandas as pd

from config.settings import BUFFER_PCT, DECAY_LIMIT, HOLD_PCT, LOCK_DAYS

# Fixed sell-decision precedence for downstream engine integration.
SELL_DECISION_PRIORITY = [
    "STOP_LOSS",
    "CIRCUIT_BREAKER",
    "MONTHLY_STRUCTURAL_SELL",
    "BUFFER",
]


def init_entry_book(columns: Sequence[str] = ("symbol", "entry_date", "entry_price")) -> pd.DataFrame:
    """Create an empty entry record table."""
    return pd.DataFrame(columns=list(columns))


def record_entries(
    entry_book: pd.DataFrame,
    new_entries: pd.DataFrame,
    *,
    symbol_col: str = "symbol",
    entry_date_col: str = "entry_date",
    entry_price_col: str = "entry_price",
) -> pd.DataFrame:
    """Append/update entry records for newly opened positions."""
    _validate_columns(new_entries, [symbol_col, entry_date_col, entry_price_col])

    book = entry_book.copy()
    additions = new_entries[[symbol_col, entry_date_col, entry_price_col]].copy()
    additions[entry_date_col] = pd.to_datetime(additions[entry_date_col])

    if book.empty:
        return additions.drop_duplicates(subset=[symbol_col], keep="last").reset_index(drop=True)

    _validate_columns(book, [symbol_col, entry_date_col, entry_price_col])
    book[entry_date_col] = pd.to_datetime(book[entry_date_col])

    merged = pd.concat([book, additions], axis=0, ignore_index=True)
    merged = merged.sort_values([symbol_col, entry_date_col]).drop_duplicates(subset=[symbol_col], keep="last")
    return merged.reset_index(drop=True)


def is_locked_position(
    entry_date: pd.Timestamp,
    current_date: pd.Timestamp,
    *,
    lock_days: int = LOCK_DAYS,
) -> bool:
    """Check if a position is still inside mandatory holding window."""
    e = pd.to_datetime(entry_date)
    c = pd.to_datetime(current_date)
    held_days = (c - e).days
    return held_days < int(lock_days)


def add_lock_flag(
    positions_df: pd.DataFrame,
    *,
    entry_date_col: str = "entry_date",
    date_col: str = "date",
    lock_days: int = LOCK_DAYS,
) -> pd.DataFrame:
    """Vectorized lock flag computation for current positions."""
    _validate_columns(positions_df, [entry_date_col, date_col])

    df = positions_df.copy()
    df[entry_date_col] = pd.to_datetime(df[entry_date_col])
    df[date_col] = pd.to_datetime(df[date_col])
    held_days = (df[date_col] - df[entry_date_col]).dt.days
    df["is_locked"] = held_days < int(lock_days)
    return df


def check_sell_signal(
    *,
    rank_pct: float,
    score_t: float,
    score_t_minus_1: float,
    hold_pct: float = HOLD_PCT,
    buffer_pct: float = BUFFER_PCT,
    decay_limit: float = DECAY_LIMIT,
) -> str:
    """
    Structural sell with buffer rescue.

    Trigger condition:
    - falls out of hold zone (rank_pct > hold_pct)

    Rescue condition (must both hold):
    - still in buffer zone (rank_pct <= buffer_pct)
    - score decay from last month < decay_limit

    Returns:
    - "HOLD" when rescued by buffer
    - "SELL" when trigger and rescue fails
    - "HOLD" when not triggered
    """
    if pd.isna(rank_pct):
        return "HOLD"

    out_of_hold_zone = rank_pct > hold_pct
    if not out_of_hold_zone:
        return "HOLD"

    if pd.isna(score_t) or pd.isna(score_t_minus_1) or score_t_minus_1 == 0:
        return "SELL"

    decay = (score_t_minus_1 - score_t) / abs(score_t_minus_1)
    in_buffer_zone = rank_pct <= buffer_pct
    rescue = in_buffer_zone and (decay < decay_limit)

    return "HOLD" if rescue else "SELL"


def _validate_columns(df: pd.DataFrame, required_cols: Sequence[str]) -> None:
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns: {missing}")
