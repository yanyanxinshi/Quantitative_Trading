"""DQVR 3.5 回测绩效指标计算模块（模块六支撑）。

指标列表
--------
- 年化收益率 (Annualized Return)
- 年化波动率 (Annualized Volatility)
- Sharpe Ratio（基于无风险利率 2.5%）
- Calmar Ratio（年化收益 / 最大回撤）
- 最大回撤 (Max Drawdown)
- 最大回撤开始/结束日期
- 胜率 (Win Rate)：月度收益为正的比例
- 月均换手率 (Monthly Turnover)
- 信息比率 (IR)（相对沪深 300 基准）
"""

from __future__ import annotations

import numpy as np
import pandas as pd


RISK_FREE_RATE = 0.025   # 年化无风险利率（国债）
ANNUAL_FACTOR = 252      # 交易日年化系数


def compute_performance_metrics(
    nav_df: pd.DataFrame,
    trade_df: pd.DataFrame | None = None,
    *,
    date_col: str = "date",
    nav_col: str = "nav",
) -> dict[str, float | str]:
    """计算完整的策略绩效指标。

    参数
    ----
    nav_df    : 每日净值序列，含 date 与 nav 两列。
    trade_df  : 交易记录（含 notional 列），用于计算换手率；不传则跳过。

    返回
    ----
    dict  含所有指标的字典，可直接转为 DataFrame 展示。
    """
    if nav_df.empty:
        return {}

    df = nav_df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.sort_values(date_col).copy()
    navs = df[nav_col].astype(float).values
    dates = df[date_col].values

    # 日收益率
    daily_ret = np.diff(navs) / navs[:-1]
    n_days = len(daily_ret)

    # 年化收益率
    total_ret = navs[-1] / navs[0] - 1.0
    n_years = n_days / ANNUAL_FACTOR
    ann_return = (1.0 + total_ret) ** (1.0 / max(n_years, 1e-6)) - 1.0

    # 年化波动率
    ann_vol = float(np.std(daily_ret, ddof=1)) * np.sqrt(ANNUAL_FACTOR) if n_days > 1 else 0.0

    # Sharpe Ratio
    excess_daily = daily_ret - RISK_FREE_RATE / ANNUAL_FACTOR
    sharpe = (
        float(np.mean(excess_daily)) / float(np.std(excess_daily, ddof=1)) * np.sqrt(ANNUAL_FACTOR)
        if n_days > 1 and np.std(excess_daily, ddof=1) > 0
        else 0.0
    )

    # 最大回撤
    peak = np.maximum.accumulate(navs)
    drawdown = 1.0 - navs / peak
    max_dd = float(np.max(drawdown))
    dd_end_idx = int(np.argmax(drawdown))
    dd_start_idx = int(np.argmax(navs[: dd_end_idx + 1])) if dd_end_idx > 0 else 0
    dd_start = str(pd.Timestamp(dates[dd_start_idx]).date())
    dd_end   = str(pd.Timestamp(dates[dd_end_idx]).date())

    # Calmar Ratio
    calmar = ann_return / max_dd if max_dd > 0 else float("inf")

    # 月度胜率
    df["month"] = pd.to_datetime(df[date_col]).dt.to_period("M")
    monthly_nav = df.groupby("month")[nav_col].last()
    monthly_ret = monthly_nav.pct_change().dropna()
    win_rate = float((monthly_ret > 0).mean()) if len(monthly_ret) > 0 else 0.0

    # 月均换手率
    monthly_turnover = _compute_monthly_turnover(trade_df, nav_df, date_col=date_col)

    return {
        "ann_return":       round(ann_return, 4),
        "ann_volatility":   round(ann_vol, 4),
        "sharpe_ratio":     round(sharpe, 4),
        "calmar_ratio":     round(calmar, 4),
        "max_drawdown":     round(max_dd, 4),
        "dd_start":         dd_start,
        "dd_end":           dd_end,
        "win_rate_monthly": round(win_rate, 4),
        "monthly_turnover": round(monthly_turnover, 4),
        "total_return":     round(total_ret, 4),
        "n_trading_days":   n_days,
    }


def print_metrics(metrics: dict) -> None:
    """将绩效指标格式化打印到控制台。"""
    label_map = {
        "ann_return":       "年化收益率",
        "ann_volatility":   "年化波动率",
        "sharpe_ratio":     "Sharpe Ratio",
        "calmar_ratio":     "Calmar Ratio",
        "max_drawdown":     "最大回撤",
        "dd_start":         "最大回撤开始",
        "dd_end":           "最大回撤结束",
        "win_rate_monthly": "月胜率",
        "monthly_turnover": "月均换手率",
        "total_return":     "区间总收益",
        "n_trading_days":   "交易天数",
    }
    print("\n" + "=" * 50)
    print("  DQVR 3.5  策略绩效摘要")
    print("=" * 50)
    for key, label in label_map.items():
        val = metrics.get(key, "N/A")
        if isinstance(val, float):
            val_str = f"{val * 100:.2f}%" if key not in ("sharpe_ratio", "calmar_ratio", "n_trading_days") else f"{val:.4f}"
        else:
            val_str = str(val)
        print(f"  {label:<16} {val_str}")
    print("=" * 50 + "\n")


def _compute_monthly_turnover(
    trade_df: pd.DataFrame | None,
    nav_df: pd.DataFrame,
    *,
    date_col: str,
) -> float:
    """计算月均双边换手率（单边成交额 / 平均净值）。"""
    if trade_df is None or trade_df.empty:
        return 0.0

    t = trade_df.copy()
    t[date_col] = pd.to_datetime(t[date_col])
    t["month"] = t[date_col].dt.to_period("M")
    monthly_vol = t.groupby("month")["notional"].sum().abs()

    n = nav_df.copy()
    n[date_col] = pd.to_datetime(n[date_col])
    n["month"] = n[date_col].dt.to_period("M")
    monthly_nav = n.groupby("month")["nav"].mean()

    merged = pd.concat([monthly_vol.rename("vol"), monthly_nav.rename("nav")], axis=1).dropna()
    if merged.empty or merged["nav"].sum() == 0:
        return 0.0

    return float((merged["vol"] / merged["nav"]).mean())
