"""DQVR 3.5 因子与评分引擎（严格 PIT）。"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from config.settings import SMOOTH_ALPHA
from data.robust_math import robust_zscore_by_group, winsorize_by_group


def compute_pit_factors(
    df: pd.DataFrame,
    *,
    symbol_col: str = "symbol",
    date_col: str = "date",
    industry_col: str = "industry",
    shareholder_yield_col: str = "shareholder_yield",
    fcf_yield_col: str = "fcf_yield",
    eps_col: str = "eps",
    bvps_col: str = "bvps",
    eps_lag_days: int = 30,
) -> pd.DataFrame:
    """计算三大 PIT 因子，包括 EPS 修正率。"""
    _validate_columns(
        df,
        required_cols=[
            symbol_col,
            date_col,
            industry_col,
            shareholder_yield_col,
            fcf_yield_col,
            eps_col,
            bvps_col,
        ],
    )

    working = df.copy()
    working[date_col] = pd.to_datetime(working[date_col])
    working = working.sort_values([symbol_col, date_col]).copy()

    eps_lag = working.groupby(symbol_col, observed=False)[eps_col].shift(eps_lag_days)
    bvps_lag = working.groupby(symbol_col, observed=False)[bvps_col].shift(eps_lag_days)

    # EPS_Revision = (EPS_t - EPS_{t-30}) / BVPS_{t-30}
    eps_revision = pd.Series(np.nan, index=working.index, dtype=float)
    valid = bvps_lag.notna() & (bvps_lag != 0)
    eps_revision.loc[valid] = (working.loc[valid, eps_col] - eps_lag.loc[valid]) / bvps_lag.loc[valid]

    factors = pd.DataFrame(index=working.index)
    factors["f_shareholder_yield"] = working[shareholder_yield_col].astype(float)
    factors["f_fcf_yield"] = working[fcf_yield_col].astype(float)
    factors["f_eps_revision"] = eps_revision
    factors[industry_col] = working[industry_col]

    return factors.reindex(df.index)


def build_factor_scores(
    df: pd.DataFrame,
    *,
    symbol_col: str = "symbol",
    date_col: str = "date",
    industry_col: str = "industry",
    factor_cols: Sequence[str] = ("f_shareholder_yield", "f_fcf_yield", "f_eps_revision"),
) -> pd.DataFrame:
    """完成因子缩尾、鲁棒标准化、行业分位与等权合成。"""
    _validate_columns(df, required_cols=[symbol_col, date_col, industry_col, *factor_cols])

    working = df.copy()
    working[date_col] = pd.to_datetime(working[date_col])

    result = pd.DataFrame(index=working.index)

    percentile_cols: list[str] = []
    for factor_col in factor_cols:
        tmp = working[[industry_col, factor_col]].copy()
        winsor_col = winsorize_by_group(tmp, group_col=industry_col, value_col=factor_col)

        z_input = pd.DataFrame({industry_col: tmp[industry_col], factor_col: winsor_col}, index=tmp.index)
        z_col = robust_zscore_by_group(z_input, group_col=industry_col, value_col=factor_col)

        pct_col_name = f"pct_{factor_col}"
        pct_col = z_col.groupby(working[industry_col], observed=False).transform(
            lambda s: s.rank(pct=True, method="average")
        )

        result[f"winsor_{factor_col}"] = winsor_col
        result[f"z_{factor_col}"] = z_col
        result[pct_col_name] = pct_col
        percentile_cols.append(pct_col_name)

    result["score_t"] = result[percentile_cols].mean(axis=1)
    return result


def apply_score_smoothing(
    score_df: pd.DataFrame,
    *,
    symbol_col: str = "symbol",
    date_col: str = "date",
    score_t_col: str = "score_t",
    history_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """按 Score_t 与 Score_{t-1} 做指数平滑。"""
    _validate_columns(score_df, required_cols=[symbol_col, date_col, score_t_col])

    working = score_df.copy()
    working[date_col] = pd.to_datetime(working[date_col])

    if history_df is not None:
        _validate_columns(history_df, required_cols=[symbol_col, date_col, score_t_col])
        score_prev = _read_previous_score_from_history(
            current_df=working,
            history_df=history_df,
            symbol_col=symbol_col,
            date_col=date_col,
            score_t_col=score_t_col,
        )
    else:
        working = working.sort_values([symbol_col, date_col]).copy()
        score_prev = working.groupby(symbol_col, observed=False)[score_t_col].shift(1)

    alpha = float(SMOOTH_ALPHA)
    final = working.copy()
    # 防御性强制转 float，防止 history_df 意外混入 object 类型
    score_prev_numeric = pd.to_numeric(score_prev, errors="coerce")
    final["score_t_minus_1"] = score_prev_numeric
    final["score_t_minus_1"] = final["score_t_minus_1"].fillna(pd.to_numeric(final[score_t_col], errors="coerce"))
    final["score_final"] = alpha * pd.to_numeric(final[score_t_col], errors="coerce") + (1.0 - alpha) * final["score_t_minus_1"]

    return final.reindex(score_df.index)


def run_factor_pipeline(
    df: pd.DataFrame,
    *,
    symbol_col: str = "symbol",
    date_col: str = "date",
    industry_col: str = "industry",
    shareholder_yield_col: str = "shareholder_yield",
    fcf_yield_col: str = "fcf_yield",
    eps_col: str = "eps",
    bvps_col: str = "bvps",
    history_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """执行因子到最终得分的全流程。"""
    base = df[[symbol_col, date_col, industry_col]].copy()

    factors = compute_pit_factors(
        df,
        symbol_col=symbol_col,
        date_col=date_col,
        industry_col=industry_col,
        shareholder_yield_col=shareholder_yield_col,
        fcf_yield_col=fcf_yield_col,
        eps_col=eps_col,
        bvps_col=bvps_col,
    )

    score_input = pd.concat([base, factors[["f_shareholder_yield", "f_fcf_yield", "f_eps_revision"]]], axis=1)
    scored = build_factor_scores(
        score_input,
        symbol_col=symbol_col,
        date_col=date_col,
        industry_col=industry_col,
        factor_cols=("f_shareholder_yield", "f_fcf_yield", "f_eps_revision"),
    )

    merged = pd.concat([score_input, scored], axis=1)
    smoothed = apply_score_smoothing(
        merged,
        symbol_col=symbol_col,
        date_col=date_col,
        score_t_col="score_t",
        history_df=history_df,
    )

    return smoothed


def _read_previous_score_from_history(
    *,
    current_df: pd.DataFrame,
    history_df: pd.DataFrame,
    symbol_col: str,
    date_col: str,
    score_t_col: str,
) -> pd.Series:
    """从历史评分中读取上期得分用于平滑。
    
    注意：current_df 是完整时序（同一 symbol 可能出现多行），
    需先取 current_df 中的唯一 symbol 做 lookup，再按索引广播回完整时序。
    """
    history = history_df.copy()
    history[date_col] = pd.to_datetime(history[date_col])
    history = history.sort_values([symbol_col, date_col]).copy()

    # 每个 symbol 取历史最新得分
    latest = history.groupby(symbol_col, observed=False).tail(1)
    latest = latest.rename(columns={score_t_col: "score_t_minus_1"})[[symbol_col, "score_t_minus_1"]]

    # 当前 df 中的 symbol → 上期得分映射（用 dict 确保唯一性）
    latest_dedup = latest.drop_duplicates(subset=[symbol_col])
    score_map: dict = dict(zip(latest_dedup[symbol_col], latest_dedup["score_t_minus_1"]))

    # 按 current_df 的 symbol 列广播（保持与 current_df 对齐的完整 Series）
    return current_df[symbol_col].map(score_map)


def _validate_columns(df: pd.DataFrame, required_cols: Sequence[str]) -> None:
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise KeyError(f"缺少必要列: {missing}")
