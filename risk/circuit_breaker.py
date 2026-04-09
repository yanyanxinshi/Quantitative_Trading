"""Portfolio drawdown circuit breaker for DQVR 3.5.

Bug修复记录 (v1.1)
------------------
原版 LVL1 与 LVL2 互斥，不符合策略规约。
策略要求叠加式熔断：
    - 回撤 >= 12% (DD_LVL1)：削减 30% 仓位（触发 LVL1）
    - 回撤进一步 >= 15% (DD_LVL2)：在已削减基础上再削减 20%（触发 LVL2）
修复方案：引入 triggered_levels 外部状态集合追踪已触发层级，
    由调用方 (DQVR35Engine) 维护，防止同一回撤周期内重复触发。
    当净值回创新高（回撤 < 0.1%）时，调用方应清空 triggered_levels。
"""

from __future__ import annotations

from typing import Sequence

import pandas as pd

from config.settings import DD_LVL1, DD_LVL1_CUT, DD_LVL2, DD_LVL2_CUT


def compute_drawdown_series(
    equity_df: pd.DataFrame,
    *,
    date_col: str = "date",
    nav_col: str = "nav",
) -> pd.DataFrame:
    """计算从历史高点起算的动态回撤序列。

    参数
    ----
    equity_df : pd.DataFrame
        含 date 与 nav（净值）列的历史序列。

    返回
    ----
    pd.DataFrame
        新增 rolling_peak（滚动历史最高净值）与 drawdown（回撤率）列。
    """
    _validate_columns(equity_df, [date_col, nav_col])

    working = equity_df.copy()
    working[date_col] = pd.to_datetime(working[date_col])
    working = working.sort_values(date_col).copy()

    rolling_peak = working[nav_col].cummax()
    working["rolling_peak"] = rolling_peak
    # 回撤 = 1 - (当前净值 / 历史高点)，始终为非负数
    working["drawdown"] = 1.0 - (working[nav_col] / rolling_peak)
    return working


def evaluate_circuit_breaker(
    equity_df: pd.DataFrame,
    *,
    date_col: str = "date",
    nav_col: str = "nav",
    triggered_levels: set[str] | None = None,
) -> dict:
    """计算当前净值序列的最新回撤，返回本次需增量执行的切仓指令。

    叠加式双层熔断逻辑
    ------------------
    - LVL1 (12%)：尚未触发 → 本次削减 DD_LVL1_CUT (30%)。
    - LVL2 (15%)：LVL1 已触发 + LVL2 尚未触发 → 本次再削减 DD_LVL2_CUT (20%)。
    两层可在同一天同时触发（如直接跌破 15%），此时 total_cut = 30% + 20% = 50%。

    参数
    ----
    equity_df : pd.DataFrame
        含 date 与 nav 列的净值历史。
    triggered_levels : set[str] | None
        调用方维护的已触发层级集合（如 {"LVL1"}）；None 视为空集合。

    返回
    ----
    dict
        date                  当前日期
        drawdown              最新动态回撤率
        new_tier              本次新触发的层级描述（如 "LVL1", "LVL1+LVL2", "NONE"）
        target_position_cut   本次增量削减比例（0~1）
        updated_levels        调用方应回写的最新已触发层级集合
        should_reset          净值创新高时为 True，调用方应清空 triggered_levels
    """
    dd_df = compute_drawdown_series(equity_df, date_col=date_col, nav_col=nav_col)
    latest = dd_df.iloc[-1]
    latest_dd = float(latest["drawdown"])

    # 净值已回到历史高点（新高），通知调用方重置状态
    at_new_high = latest_dd < 1e-4
    if at_new_high:
        return {
            "date": latest[date_col],
            "drawdown": latest_dd,
            "new_tier": "NONE",
            "target_position_cut": 0.0,
            "updated_levels": set(),
            "should_reset": True,
        }

    fired = set(triggered_levels or set())
    new_fired: set[str] = set()
    incremental_cut = 0.0

    # LVL1 判断：回撤达到 DD_LVL1 且尚未触发过 LVL1
    if latest_dd >= DD_LVL1 and "LVL1" not in fired:
        new_fired.add("LVL1")
        incremental_cut += float(DD_LVL1_CUT)

    # LVL2 判断：回撤达到 DD_LVL2，且 LVL1 已触发（本次或之前），且 LVL2 未触发
    lv1_available = "LVL1" in fired or "LVL1" in new_fired
    if latest_dd >= DD_LVL2 and lv1_available and "LVL2" not in fired:
        new_fired.add("LVL2")
        incremental_cut += float(DD_LVL2_CUT)

    new_tier = "+".join(sorted(new_fired)) if new_fired else "NONE"

    return {
        "date": latest[date_col],
        "drawdown": latest_dd,
        "new_tier": new_tier,
        "target_position_cut": incremental_cut,
        "updated_levels": fired | new_fired,
        "should_reset": False,
    }


def _validate_columns(df: pd.DataFrame, required_cols: Sequence[str]) -> None:
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns: {missing}")
