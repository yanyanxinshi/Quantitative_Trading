"""DQVR 3.5 核心决策引擎 —— 严格分离日内风控与月末 Alpha 选股。

职责边界（模块五 5.2 资金闭环核心红线）
----------------------------------------
- 本引擎 **仅产生决策指令**，绝不自行追踪资金。
- 所有资金变动（止损清仓、熔断减仓、月末释放防御现金）均由
  BacktestPortfolio 作为 **唯一真相源**（Single Source of Truth）执行与记录。
- 月中止损/熔断的卖回资金，由 BacktestEngine 执行后锁入
  BacktestPortfolio.locked_cash；月末由 BacktestPortfolio.release_locked_cash() 释放。
- 本引擎不再维护 locked_defensive_cash / available_cash，
  彻底消除双系统资金不一致的风险。

v1.2 更新（资金闭环修复）：
    - 移除 self.locked_defensive_cash 与 self.available_cash，
      由 BacktestPortfolio 单一管理资金。
    - run_daily_loop 不再累加止损预估金额，仅返回卖出指令。
    - run_month_end_loop 不再执行防御现金释放，由 BacktestEngine 调用
      portfolio.release_locked_cash() 完成。
    - 保留 self._cb_triggered_levels 追踪熔断已触发层级（叠加式双层熔断）。
    - 净值回创新高时自动重置触发状态。
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from config.settings import BUY_PCT, LOCK_DAYS, STYLE_EXPOSURE_LIMIT
from portfolio.state_machine import SELL_DECISION_PRIORITY, check_sell_signal
from portfolio.weight_allocator import allocate_vol_parity_weights
from risk.circuit_breaker import evaluate_circuit_breaker
from risk.macro_filter import build_macro_regime
from risk.stop_loss import evaluate_stop_loss_signal
from risk.style_neutral import check_style_exposure


class DQVR35Engine:
    """DQVR 3.5 核心决策引擎。

    职责边界
    --------
    - run_daily_loop  : 仅执行风控止损 + 熔断，严禁在日内触发选股或买入。
    - run_month_end_loop : 月末唯一允许运行 Alpha 选股、调仓的入口。
    """

    def __init__(self) -> None:
        # ── 宏观状态缓存 ──
        # 由 run_daily_loop 中宏观状态机更新，供月末调仓读取
        self.current_macro_caps: dict[str, float] = {
            "total_cap": 0.85,
            "single_name_cap": 0.08,
        }
        # ── 熔断层级已触发状态 ──
        # 叠加式双层熔断：LVL1 和 LVL2 可在同一天同时触发
        # 净值回创新高时自动清空（由 run_daily_loop 检测）
        self._cb_triggered_levels: set[str] = set()

        # ── 资金追踪已移除（v1.2 修复） ──
        # 旧版在本引擎维护 locked_defensive_cash / available_cash，
        # 与 BacktestPortfolio 形成双系统不一致。
        # 现由 BacktestPortfolio 作为唯一资金真相源（Single Source of Truth），
        # 本引擎仅产生决策指令，不追踪资金。

    def run_daily_loop(
        self,
        *,
        date: pd.Timestamp,
        market_prices_df: pd.DataFrame,
        positions_df: pd.DataFrame,
        nav_history_df: pd.DataFrame,
        breadth_input_df: pd.DataFrame,
    ) -> dict[str, Any]:
        """每日风控循环：止损 + 宏观状态更新 + 熔断检查。

        严格禁止在此函数内产生任何买入指令（代码层 guardrail）。
        """
        current_date = pd.to_datetime(date)
        daily_actions: dict[str, Any] = {
            "date": current_date,
            "sell_orders": [],
            "buy_orders": [],
        }

        # --- 宏观状态机：仅使用 <= today 的数据，防止前瞻 ---
        breadth_cut = breadth_input_df.copy()
        breadth_cut["date"] = pd.to_datetime(breadth_cut["date"])
        breadth_cut = breadth_cut.loc[breadth_cut["date"] <= current_date].copy()
        if breadth_cut.empty:
            raise ValueError("No breadth data available up to current date.")

        macro_regime = build_macro_regime(breadth_cut)
        latest_macro = macro_regime.iloc[-1]
        self.current_macro_caps = {
            "total_cap": float(latest_macro["total_cap"]),
            "single_name_cap": float(latest_macro["single_name_cap"]),
        }

        # --- 价格数据切片：防止前瞻 ---
        prices_cut = market_prices_df.copy()
        prices_cut["date"] = pd.to_datetime(prices_cut["date"])
        prices_cut = prices_cut.loc[prices_cut["date"] <= current_date].copy()

        sold_symbols: set[str] = set()

        # 优先级 1：逐仓止损（ATR 动态止损 + 8% 绝对止损）
        for _, pos in positions_df.iterrows():
            px = prices_cut.loc[prices_cut["symbol"] == pos["symbol"]].copy()
            signal = evaluate_stop_loss_signal(
                px,
                symbol=pos["symbol"],
                entry_price=float(pos["entry_price"]),
                entry_date=pd.to_datetime(pos["entry_date"]),
                as_of_date=current_date,
            )
            if signal["triggered"]:
                sold_symbols.add(str(pos["symbol"]))
                daily_actions["sell_orders"].append(
                    {
                        "symbol": pos["symbol"],
                        "reason": "STOP_LOSS",
                    }
                )
                # 止损资金由 BacktestEngine 执行卖出后锁入
                # BacktestPortfolio.locked_cash（唯一资金源），本引擎不追踪

        # 优先级 2：组合级熔断（叠加式双层）
        nav_cut = nav_history_df.copy()
        nav_cut["date"] = pd.to_datetime(nav_cut["date"])
        nav_cut = nav_cut.loc[nav_cut["date"] <= current_date].copy()
        if nav_cut.empty:
            raise ValueError("No NAV history available up to current date.")

        cb = evaluate_circuit_breaker(
            nav_cut,
            triggered_levels=self._cb_triggered_levels,
        )

        # 净值创新高时重置熔断状态
        if cb["should_reset"]:
            self._cb_triggered_levels = set()
        else:
            self._cb_triggered_levels = cb["updated_levels"]

        if cb["target_position_cut"] > 0:
            # 熔断减仓指令：由 BacktestEngine 执行等比例削减，
            # 卖回资金锁入 BacktestPortfolio.locked_cash（唯一资金源）
            daily_actions["sell_orders"].append(
                {
                    "symbol": "__PORTFOLIO__",
                    "reason": "CIRCUIT_BREAKER",
                    "new_tier": cb["new_tier"],
                    "target_position_cut": cb["target_position_cut"],
                }
            )

        # 安全 guardrail：日内循环绝对不允许产生买入指令
        if daily_actions["buy_orders"]:
            raise RuntimeError("Daily loop cannot run stock selection or buy orders.")

        return daily_actions

    def run_month_end_loop(
        self,
        *,
        date: pd.Timestamp,
        candidates_df: pd.DataFrame,
        existing_positions_df: pd.DataFrame,
        industry_caps_df: pd.DataFrame,
        style_factor_df: pd.DataFrame,
        benchmark_style_stats_df: pd.DataFrame,
    ) -> dict[str, Any]:
        """月末选股与调仓循环（唯一允许买入的时间窗口）。

        执行流程
        --------
        1. 防御现金释放已由 BacktestEngine 调用 portfolio.release_locked_cash() 完成。
        2. 对持仓执行结构性卖出判断（含缓冲区延缓逻辑）。
        3. 对候选池执行三重月末过滤（分位 + MA20 + 非过热）。
        4. 波动率平价分配目标权重。
        5. 风格中性化校验。
        """
        current_date = pd.to_datetime(date)

        # ── 防御现金释放已由 BacktestEngine 在调用本函数之前完成 ──
        # BacktestEngine 调用 portfolio.release_locked_cash()，
        # 释放的金额自动归入 portfolio.available_cash（唯一资金源）。
        # 本引擎不再自行追踪资金，彻底消除双系统不一致风险。

        # 月末候选池三重过滤
        filtered = self._filter_month_end_candidates(candidates_df)

        decisions = existing_positions_df.copy()
        structural_sell_list: list[str] = []
        buffer_hold_list: list[str] = []

        if not decisions.empty:
            decisions["entry_date"] = pd.to_datetime(decisions["entry_date"])
            held_days = (current_date - decisions["entry_date"]).dt.days
            decisions["is_locked"] = held_days < int(LOCK_DAYS)
            decisions["sell_signal"] = decisions.apply(
                lambda r: check_sell_signal(
                    rank_pct=float(r["rank_pct"]),
                    score_t=float(r["score_t"]),
                    score_t_minus_1=float(r["score_t_minus_1"]),
                ),
                axis=1,
            )

            for _, row in decisions.iterrows():
                if row["sell_signal"] == "SELL" and (not bool(row["is_locked"])):
                    structural_sell_list.append(str(row["symbol"]))
                else:
                    buffer_hold_list.append(str(row["symbol"]))

        investable = filtered.loc[
            ~filtered["symbol"].astype(str).isin(structural_sell_list)
        ].copy()

        today_caps = industry_caps_df.copy()
        today_caps["date"] = pd.to_datetime(today_caps["date"])
        today_caps = today_caps.loc[today_caps["date"] == current_date].copy()
        cap_map = dict(zip(today_caps["industry"], today_caps["industry_weight_cap"]))

        target_weights = allocate_vol_parity_weights(
            investable,
            single_cap=self.current_macro_caps.get("single_name_cap", 0.08),
            industry_cap_map=cap_map,
        )

        # 风格中性化校验（市值因子 + 波动率因子 ±0.7σ）
        exposure_input = self._build_style_exposure_input(
            date=current_date,
            target_weights_df=target_weights,
            style_factor_df=style_factor_df,
            benchmark_style_stats_df=benchmark_style_stats_df,
        )
        style_check = check_style_exposure(exposure_input)
        latest_style_ok = (
            bool(style_check.iloc[-1]["style_within_limit"])
            if not style_check.empty
            else True
        )
        if not latest_style_ok:
            # 软约束：记录警告但不中断调仓（策略规约明确为 soft constraint）
            import logging as _logging
            _logging.getLogger(__name__).warning(
                "Style exposure violates ±%s sigma limit (soft) - proceeding with rebalance.",
                STYLE_EXPOSURE_LIMIT,
            )

        return {
            "date": current_date,
            "priority_order": SELL_DECISION_PRIORITY,
            "structural_sell_symbols": structural_sell_list,
            "buffer_hold_symbols": buffer_hold_list,
            "target_weights": target_weights,
            "style_ok": latest_style_ok,
        }

    @staticmethod
    def _filter_month_end_candidates(candidates_df: pd.DataFrame) -> pd.DataFrame:
        """月末三重买入过滤：分位区间 + MA20 突破 + 超额收益非过热。"""
        required = [
            "rank_pct",
            "close",
            "ma20",
            "rel_excess_60d",
            "rel_excess_60d_hist_85pct",
        ]
        missing = [c for c in required if c not in candidates_df.columns]
        if missing:
            raise KeyError(f"Missing month-end candidate columns: {missing}")

        cond_buy_zone = candidates_df["rank_pct"] <= BUY_PCT
        cond_ma20 = candidates_df["close"] > candidates_df["ma20"]
        cond_overheat = (
            candidates_df["rel_excess_60d"]
            < candidates_df["rel_excess_60d_hist_85pct"]
        )
        return candidates_df.loc[cond_buy_zone & cond_ma20 & cond_overheat].copy()

    @staticmethod
    def _build_style_exposure_input(
        *,
        date: pd.Timestamp,
        target_weights_df: pd.DataFrame,
        style_factor_df: pd.DataFrame,
        benchmark_style_stats_df: pd.DataFrame,
    ) -> pd.DataFrame:
        """计算组合加权风格暴露度，与基准对比后输入 check_style_exposure。"""
        if target_weights_df.empty:
            return pd.DataFrame(
                [
                    {
                        "date": date,
                        "portfolio_size_exposure": 0.0,
                        "portfolio_vol_exposure": 0.0,
                        "benchmark_size_mean": 0.0,
                        "benchmark_size_std": 1.0,
                        "benchmark_vol_mean": 0.0,
                        "benchmark_vol_std": 1.0,
                    }
                ]
            )

        merged = target_weights_df.merge(style_factor_df, on="symbol", how="left")
        p_size = float((merged["weight"] * merged["size_exposure"]).sum())
        p_vol = float((merged["weight"] * merged["vol_exposure"]).sum())

        b = benchmark_style_stats_df.copy()
        b["date"] = pd.to_datetime(b["date"])
        b = b.loc[b["date"] == date].copy()
        if b.empty:
            raise ValueError("Missing benchmark style stats for month-end date.")

        row = b.iloc[-1]
        return pd.DataFrame(
            [
                {
                    "date": date,
                    "portfolio_size_exposure": p_size,
                    "portfolio_vol_exposure": p_vol,
                    "benchmark_size_mean": float(row["benchmark_size_mean"]),
                    "benchmark_size_std": float(row["benchmark_size_std"]),
                    "benchmark_vol_mean": float(row["benchmark_vol_mean"]),
                    "benchmark_vol_std": float(row["benchmark_vol_std"]),
                }
            ]
        )
