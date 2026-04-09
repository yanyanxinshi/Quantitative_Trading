"""Weight allocation with volatility-parity soft constraints for DQVR 3.5."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from config.settings import (
    IND_COUNT_MAX_PCT,
    TARGET_HOLDINGS_MAX,
    TARGET_HOLDINGS_MIN,
    VOL_POWER,
    VOL_WINDOW,
)


def compute_annualized_volatility(
    returns_df: pd.DataFrame,
    *,
    symbol_col: str = "symbol",
    date_col: str = "date",
    ret_col: str = "ret",
    vol_window: int = VOL_WINDOW,
    annual_factor: int = 252,
) -> pd.DataFrame:
    _validate_columns(returns_df, [symbol_col, date_col, ret_col])

    df = returns_df.copy()
    df[date_col] = pd.to_datetime(df[date_col])
    df = df.sort_values([symbol_col, date_col]).copy()

    # Volatility source is explicit: trailing daily return std, annualized.
    rolling_std = df.groupby(symbol_col, observed=False)[ret_col].transform(
        lambda s: s.rolling(window=vol_window, min_periods=vol_window).std(ddof=1)
    )
    df["vol"] = rolling_std * np.sqrt(float(annual_factor))
    return df


def select_target_holdings(
    candidates_df: pd.DataFrame,
    *,
    score_col: str = "score_final",
    min_holdings: int = TARGET_HOLDINGS_MIN,
    max_holdings: int = TARGET_HOLDINGS_MAX,
) -> pd.DataFrame:
    _validate_columns(candidates_df, [score_col])
    if min_holdings > max_holdings:
        raise ValueError("TARGET_HOLDINGS_MIN cannot exceed TARGET_HOLDINGS_MAX")

    ranked = candidates_df.sort_values(score_col, ascending=False).copy()
    n = len(ranked)
    if n == 0:
        return ranked

    target_n = min(max_holdings, n)
    if n >= min_holdings:
        target_n = max(min_holdings, target_n)

    return ranked.head(target_n).copy()


def allocate_vol_parity_weights(
    candidates_df: pd.DataFrame,
    *,
    symbol_col: str = "symbol",
    industry_col: str = "industry",
    score_col: str = "score_final",
    vol_col: str = "vol",
    single_cap: float,
    industry_cap_map: dict[str, float] | None = None,
    min_holdings: int = TARGET_HOLDINGS_MIN,
    max_holdings: int = TARGET_HOLDINGS_MAX,
    vol_power: float = VOL_POWER,
    ind_count_max_pct: float = IND_COUNT_MAX_PCT,
) -> pd.DataFrame:
    """波动率平价权重分配，含双重行业软约束（资金权重 + 持仓数量）。

    模块三 3.2 柔性行业与风格约束
    -----------------------------
    策略规约要求双重约束：
    1. 单一行业资金权重上限：默认 25%（低估值放宽 35%）
       - 实现：通过 industry_cap_map 动态传入，在注水填充循环中检查 ind_room
    2. 单一行业持仓数量上限：≤ 总数量的 25%
       - 实现：新增 ind_count_max_pct 参数，计算 max_count = len(selected) × 0.25
       - 在注水填充循环中，对每只股票检查行业已分配数量

    受限注水填充（Constrained Water-Filling）
    -------------------------------------
    核心思想：按偏好顺序逐步分配权重，每只股票的分配额度受限于：
    1. 单票权重上限（name_room）：current_weight < single_cap
    2. 行业权重上限（ind_room）：industry_weight < industry_cap
    3. 行业数量上限（ind_count_room）：industry_count < max_count  ← 新增

    三种约束同时满足才可分配，确保最终组合同时满足：
    - 分散化（避免单一行业权重过高）
    - 非集中化（避免单一行业持仓过密）
    """
    _validate_columns(candidates_df, [symbol_col, industry_col, score_col, vol_col])

    selected = select_target_holdings(
        candidates_df,
        score_col=score_col,
        min_holdings=min_holdings,
        max_holdings=max_holdings,
    )
    if selected.empty:
        return selected.assign(weight=pd.Series(dtype=float))

    out = selected.copy()
    vol_safe = out[vol_col].astype(float).replace(0.0, np.nan)
    # 核心公式：权重偏好 ∝ 1 / (vol^VOL_POWER)
    preference = 1.0 / np.power(vol_safe, float(vol_power))
    preference = preference.replace([np.inf, -np.inf], np.nan).fillna(0.0)

    if preference.sum() <= 0:
        preference = pd.Series(1.0, index=out.index)

    out["_pref"] = preference
    out["weight"] = 0.0

    cap_map = industry_cap_map or {}
    out["_industry_cap"] = out[industry_col].map(
        lambda x: float(cap_map.get(x, 1.0) if isinstance(cap_map.get(x), (int, float)) else 1.0)
    )

    # ── 行业数量约束上限 ──
    # 单一行业持仓数量不得超过总数的 ind_count_max_pct（默认 25%）
    total_n = len(out)
    max_ind_count = int(np.ceil(total_n * ind_count_max_pct)) if total_n > 0 else 0

    # ── 受限注水填充循环 ──
    # 迭代分配权重，每轮检查三种约束的空间
    remaining = 1.0
    for _ in range(200):
        if remaining <= 1e-12:
            break

        # 约束 1：行业权重上限
        industry_weight_used = out.groupby(industry_col, observed=False)["weight"].transform("sum")
        ind_weight_room = (out["_industry_cap"] - industry_weight_used).clip(lower=0.0)

        # 约束 2：行业数量上限（新增）
        # 当前已分配权重的股票（weight > 0）的数量
        has_weight_mask = out["weight"] > 1e-12
        # 每只股票所属行业的当前已分配数量
        ind_count_used = out[has_weight_mask].groupby(industry_col, observed=False).size()
        # 将行业已分配数量映射到每只股票
        out["_ind_count_used"] = out[industry_col].map(lambda x: float(ind_count_used.get(x, 0.0)))
        # 数量空间：是否 < max_ind_count（注意：无权重股票也算可分配，需检查分配后是否会超限）
        ind_count_room = (max_ind_count - out["_ind_count_used"]).clip(lower=0.0)

        # 约束 3：单票权重上限
        name_room = (single_cap - out["weight"]).clip(lower=0.0)

        # 综合空间：三种约束的最小值
        # 注意：数量约束是离散的，当 ind_count_used >= max_ind_count 时，该行业已满
        room = pd.concat([
            name_room.rename("name"),
            ind_weight_room.rename("ind_weight"),
            ind_count_room.rename("ind_count"),
        ], axis=1).min(axis=1)

        # 找出还有空间的股票
        alloc_mask = room > 1e-12
        if not alloc_mask.any():
            break

        alloc_pref = out.loc[alloc_mask, "_pref"]
        if alloc_pref.sum() <= 0:
            alloc_pref = pd.Series(1.0, index=alloc_pref.index)

        # 按偏好比例分配剩余权重
        proposal = remaining * (alloc_pref / alloc_pref.sum())
        step = pd.concat([proposal.rename("prop"), room.loc[alloc_mask].rename("room")], axis=1).min(axis=1)

        # 更新权重
        out.loc[step.index, "weight"] += step
        used = float(step.sum())
        if used <= 1e-12:
            break
        remaining -= used

    out = out.drop(columns=["_pref", "_industry_cap", "_ind_count_used"])
    return out


def _validate_columns(df: pd.DataFrame, required_cols: Sequence[str]) -> None:
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise KeyError(f"Missing required columns: {missing}")
