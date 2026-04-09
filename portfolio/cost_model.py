"""Transaction-cost model for DQVR 3.5."""

from __future__ import annotations

import numpy as np
import pandas as pd


COMMISSION_RATE = 0.0003
STAMP_TAX_RATE = 0.001


def estimate_trade_cost(
    trades_df: pd.DataFrame,
    *,
    side_col: str = "side",
    notional_col: str = "notional",
    slippage_col: str = "slippage_rate",
    adv_col: str = "adv",
) -> pd.DataFrame:
    df = trades_df.copy()

    df["commission"] = df[notional_col].abs() * COMMISSION_RATE
    df["stamp_tax"] = np.where(df[side_col].str.upper() == "SELL", df[notional_col].abs() * STAMP_TAX_RATE, 0.0)
    df["slippage"] = df[notional_col].abs() * df[slippage_col].fillna(0.001)

    ratio = (df[notional_col].abs() / df[adv_col].replace(0.0, np.nan)).fillna(0.0)
    df["impact"] = df[notional_col].abs() * (0.001 * np.power(ratio, 1.5))

    df["total_cost"] = df["commission"] + df["stamp_tax"] + df["slippage"] + df["impact"]
    return df
