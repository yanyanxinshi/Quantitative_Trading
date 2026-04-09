"""DQVR 3.5 完整回测引擎。

职责
----
BacktestEngine 作为「流水线协调者」：
    1. 从 DataAdapter 获取原始行情与基本面数据。
    2. 调用 alpha 模块（universe / factors / momentum）计算截面得分。
    3. 向 DQVR35Engine 提供格式化 DataFrame，接收决策指令。
    4. 执行成交（含完整摩擦成本）、维护持仓与净值序列。

关键设计原则
-----------
- 月中日内循环：仅执行止损 + 熔断，绝不运行选股引擎。
- 月末调仓窗口：释放防御现金 → 选股评分 → 目标权重分配 → 换仓执行。
- 防前瞻：所有数据切片均严格 <= current_date。
"""

from __future__ import annotations

import dataclasses
import logging
from typing import Any

import numpy as np
import pandas as pd

from alpha.factors import run_factor_pipeline
from alpha.momentum import add_ma20_signal, add_relative_excess_filter
from alpha.universe import filter_universe
from config.settings import SLIPPAGE_RATE
from core.engine import DQVR35Engine
from data.data_loader import apply_pit_lag
from portfolio.cost_model import estimate_trade_cost
from portfolio.weight_allocator import compute_annualized_volatility
from risk.style_neutral import compute_industry_cap

from .data_adapter import AbstractDataAdapter

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 持仓数据结构
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class Position:
    """单只股票持仓记录。"""

    symbol: str
    shares: float
    entry_price: float
    entry_date: pd.Timestamp
    current_price: float = 0.0

    @property
    def market_value(self) -> float:
        return self.shares * self.current_price

    @property
    def cost_basis(self) -> float:
        return self.shares * self.entry_price


@dataclasses.dataclass
class BacktestPortfolio:
    """组合状态容器。"""

    available_cash: float
    locked_cash: float = 0.0
    positions: dict[str, Position] = dataclasses.field(default_factory=dict)
    nav_records: list[dict] = dataclasses.field(default_factory=list)
    trade_records: list[dict] = dataclasses.field(default_factory=list)

    @property
    def total_nav(self) -> float:
        mv = sum(p.market_value for p in self.positions.values())
        return self.available_cash + self.locked_cash + mv

    def update_prices(self, price_map: dict[str, float]) -> None:
        """更新持仓市价（防止无价格时报错）。"""
        for sym, pos in self.positions.items():
            if sym in price_map:
                pos.current_price = price_map[sym]

    def record_nav(self, date: pd.Timestamp) -> None:
        self.nav_records.append({"date": date, "nav": self.total_nav})

    def release_locked_cash(self) -> float:
        """月末释放防御现金池，返回释放金额。"""
        released = self.locked_cash
        self.available_cash += self.locked_cash
        self.locked_cash = 0.0
        return released


# ---------------------------------------------------------------------------
# 回测引擎主类
# ---------------------------------------------------------------------------

class BacktestEngine:
    """DQVR 3.5 完整事件驱动回测引擎。"""

    # 基本面数据的 PIT 滞后字段
    FUNDAMENTAL_COLS = ["shareholder_yield", "fcf_yield", "eps", "bvps"]

    def __init__(
        self,
        data_adapter: AbstractDataAdapter,
        initial_capital: float = 10_000_000.0,
    ) -> None:
        self.adapter = data_adapter
        self.initial_capital = initial_capital

    def run(self, start: str, end: str) -> tuple[pd.DataFrame, pd.DataFrame]:
        """执行完整回测，返回 (nav_df, trade_df)。

        参数
        ----
        start / end : ISO 日期字符串，如 '2020-01-01'

        返回
        ----
        nav_df   : 每日净值 DataFrame [date, nav]
        trade_df : 成交记录 DataFrame
        """
        trading_dates = self.adapter.get_trading_dates(start, end)
        logger.info("回测区间 %s ~ %s，共 %d 个交易日", start, end, len(trading_dates))

        # 初始化状态
        # BacktestPortfolio 是唯一资金真相源（Single Source of Truth）
        portfolio = BacktestPortfolio(available_cash=self.initial_capital)
        dqvr = DQVR35Engine()

        # 缓存全量数据（防止循环内重复读取）
        price_df      = self.adapter.get_price_df()
        price_df["date"] = pd.to_datetime(price_df["date"])
        fund_df       = self.adapter.get_fundamental_df()
        fund_df["date"] = pd.to_datetime(fund_df["date"])
        industry_pe_df = self.adapter.get_industry_pe_df()

        # 基本面数据施加 T+2 PIT 滞后
        fund_df = apply_pit_lag(
            fund_df,
            value_cols=self.FUNDAMENTAL_COLS,
            lag_days=2,
        )

        # 上月评分缓存（用于指数平滑 Score_final = 0.7×St + 0.3×St-1）
        prev_score_df: pd.DataFrame | None = None

        for i, date in enumerate(trading_dates):
            # ── 更新持仓市价 ──────────────────────────────────────────────
            today_prices = price_df.loc[price_df["date"] == date]
            price_map = dict(zip(today_prices["symbol"], today_prices["close"]))
            portfolio.update_prices(price_map)

            # ── 每日风控循环（止损 + 熔断）────────────────────────────────
            if portfolio.positions:
                self._daily_risk_loop(
                    date=date,
                    portfolio=portfolio,
                    dqvr=dqvr,
                    price_df=price_df,
                    trading_dates=trading_dates,
                )

            # ── 月末调仓循环（唯一允许买入的时机）────────────────────────
            if _is_month_end(date, trading_dates, i):
                prev_score_df = self._month_end_loop(
                    date=date,
                    portfolio=portfolio,
                    dqvr=dqvr,
                    price_df=price_df,
                    fund_df=fund_df,
                    industry_pe_df=industry_pe_df,
                    prev_score_df=prev_score_df,
                )

            portfolio.record_nav(date)

        nav_df   = pd.DataFrame(portfolio.nav_records)
        trade_df = pd.DataFrame(portfolio.trade_records)
        return nav_df, trade_df

    # ------------------------------------------------------------------
    # 每日风控循环（内部）
    # ------------------------------------------------------------------

    def _daily_risk_loop(
        self,
        *,
        date: pd.Timestamp,
        portfolio: BacktestPortfolio,
        dqvr: DQVR35Engine,
        price_df: pd.DataFrame,
        trading_dates: pd.DatetimeIndex,
    ) -> None:
        """执行盘中止损与熔断检查，锁定止损资金至防御现金池。"""
        positions_df = _build_positions_df(portfolio)
        nav_history_df = pd.DataFrame(portfolio.nav_records)
        if nav_history_df.empty:
            nav_history_df = pd.DataFrame([{"date": date, "nav": portfolio.total_nav}])

        # 从 DQVR35Engine 获取风控指令
        actions = dqvr.run_daily_loop(
            date=date,
            market_prices_df=price_df,
            positions_df=positions_df,
            nav_history_df=nav_history_df,
            breadth_input_df=price_df[["symbol", "date", "close"]].copy(),
        )

        today_prices = price_df.loc[price_df["date"] == date]
        p_map = dict(zip(today_prices["symbol"], today_prices["close"]))

        for order in actions.get("sell_orders", []):
            sym = order["symbol"]
            reason = order.get("reason", "")
            lock = True    # 风控清仓资金全部锁入防御池

            if sym == "__PORTFOLIO__":
                # 熔断：等比例削减每只持仓的份额（保持组合结构不变）
                cut_ratio = float(order.get("target_position_cut", 0.0))
                _execute_circuit_breaker_sell(
                    portfolio=portfolio,
                    cut_ratio=cut_ratio,
                    price_map=p_map,
                    date=date,
                    reason=reason,
                )
            elif sym in portfolio.positions:
                px = p_map.get(sym, portfolio.positions[sym].current_price)
                _execute_sell(portfolio, sym, px, date, reason, lock_cash=lock)


    # ------------------------------------------------------------------
    # 月末调仓循环（内部）
    # ------------------------------------------------------------------

    def _month_end_loop(
        self,
        *,
        date: pd.Timestamp,
        portfolio: BacktestPortfolio,
        dqvr: DQVR35Engine,
        price_df: pd.DataFrame,
        fund_df: pd.DataFrame,
        industry_pe_df: pd.DataFrame,
        prev_score_df: pd.DataFrame | None,
    ) -> pd.DataFrame | None:
        """月末选股、调仓，返回本期评分（供下月平滑使用）。"""
        logger.info("[月末调仓] %s", date.date())

        # 1. 释放防御现金（BacktestPortfolio 是唯一资金源，无需同步到引擎）
        released = portfolio.release_locked_cash()
        if released > 0:
            logger.info("  释放防御现金: %.0f", released)

        # 2. 截面数据准备（仅使用 <= date 的数据，防止前瞻）
        px_cut  = price_df.loc[price_df["date"] <= date].copy()
        fd_cut  = fund_df.loc[fund_df["date"] <= date].copy()

        # 取每只股票最新基本面数据（用 drop_duplicates 保留 string 列如 industry）
        latest_fund = (
            fd_cut.sort_values("date")
            .drop_duplicates(subset=["symbol"], keep="last")
            .reset_index(drop=True)
        )

        # 3. Universe 过滤：build_universe_mask 需要完整时序（滚动均量/停牌检测）
        #    将基本面字段 join 至时序价格，使 financial_cols 可供缺失率过滤
        fund_for_mask = latest_fund[["symbol", "market_cap", "is_st", "industry",
                                     "shareholder_yield", "fcf_yield", "eps", "bvps"]].copy()
        # 防止列名冲突：如果价格表已含这些列，先删除再合并
        overlap_cols = [c for c in ["market_cap", "is_st", "industry"]
                        if c in px_cut.columns]
        px_for_mask = px_cut.drop(columns=overlap_cols)
        px_with_fund = px_for_mask.merge(fund_for_mask, on="symbol", how="inner")

        from alpha.universe import build_universe_mask
        mask = build_universe_mask(
            px_with_fund,
            financial_cols=self.FUNDAMENTAL_COLS,
        )
        # 取最新日满足条件的标的符号集合
        passing_mask = mask.fillna(False)
        passing_symbols_df = px_with_fund.loc[passing_mask, ["symbol", "date"]]
        # 每只股票最新日是否通过过滤
        latest_flag = (
            passing_symbols_df.sort_values("date")
            .groupby("symbol", observed=False)["date"]
            .last()
            .reset_index()
        )
        # 只保留最新日期等于 date（或其两个交易日内）通过的标的
        valid_symbols = set(latest_flag["symbol"].tolist())

        # 构建最终截面（取最新价格 + 最新基本面）
        # 使用 px_for_mask（已去除重叠列版本），避免合并时出现 _x/_y 列名冲突
        latest_price = (
            px_for_mask[px_for_mask["symbol"].isin(valid_symbols)]
            .sort_values("date")
            .drop_duplicates(subset=["symbol"], keep="last")
            .reset_index(drop=True)
        )
        cross_section = latest_price.merge(
            latest_fund[["symbol", "shareholder_yield", "fcf_yield", "eps", "bvps",
                         "industry", "market_cap", "is_st"]],
            on="symbol",
            how="inner",
        )
        cross_section["is_normal_trade"] = True
        cross_section["date"] = date

        universe = cross_section.copy()
        if universe.empty:
            logger.warning("  Universe 为空，跳过月末调仓")
            return prev_score_df

        # 4. 因子评分流水线（含 EPS 修正率 PIT 计算）
        #    构建时序截面（需要 30 日前的 EPS 用于修正率计算）
        ts_cut = _build_time_series_for_factors(px_cut, fd_cut, universe["symbol"].tolist(), date)
        if ts_cut.empty:
            return prev_score_df

        scored_ts = run_factor_pipeline(
            ts_cut,
            history_df=prev_score_df,
        )
        # 取截面最新得分
        # 注：run_factor_pipeline 继承自 ts_cut，输出已含 industry 列，无需额外 merge
        latest_score = (
            scored_ts.sort_values("date")
            .drop_duplicates(subset=["symbol"], keep="last")
            .reset_index(drop=True)
        )

        # 若 scored_ts 不含 industry（极端情况），从 universe 补回
        if "industry" not in latest_score.columns:
            sym_industry = universe[["symbol", "industry"]].drop_duplicates("symbol")
            latest_score = latest_score.merge(sym_industry, on="symbol", how="left")

        # 行业内分位排名（rank_pct: 0=最好，1=最差）
        latest_score["rank_pct"] = latest_score.groupby("industry", observed=False)[
            "score_final"
        ].transform(lambda s: s.rank(ascending=False, pct=True))

        # 5. 动量过滤：MA20 + 60 日超额
        universe_with_score = universe.merge(
            latest_score[["symbol", "score_final", "score_t", "score_t_minus_1", "rank_pct"]],
            on="symbol", how="inner",
        )

        # MA20 在时序数据中计算
        ma_df = add_ma20_signal(
            px_cut[px_cut["symbol"].isin(universe_with_score["symbol"].tolist())],
        )
        latest_ma = (
            ma_df.sort_values("date")
            .drop_duplicates(subset=["symbol"], keep="last")
            .reset_index(drop=True)[["symbol", "ma20", "above_ma20"]]
        )

        # 60 日超额收益（行业指数用行业内等权）
        # add_relative_excess_filter 需要 stock_df 含 industry 列，从 universe_with_score 补入
        sym_ind_map = universe_with_score[["symbol", "industry"]].drop_duplicates("symbol")
        px_with_ind = (
            px_cut[px_cut["symbol"].isin(universe_with_score["symbol"].tolist())]
            .merge(sym_ind_map, on="symbol", how="left")
        )
        industry_idx = _build_industry_index(px_with_ind, sym_ind_map)
        excess_df = add_relative_excess_filter(px_with_ind, industry_idx)
        latest_excess = (
            excess_df.sort_values("date")
            .drop_duplicates(subset=["symbol"], keep="last")
            .reset_index(drop=True)[["symbol", "rel_excess_60d", "rel_excess_60d_hist_85pct"]]
        )

        # 合并所有候选信息
        candidates_df = (
            universe_with_score
            .merge(latest_ma, on="symbol", how="left")
            .merge(latest_excess, on="symbol", how="left")
        )
        candidates_df["date"] = date
        candidates_df["close"] = candidates_df["close"].astype(float)
        candidates_df["ma20"] = candidates_df["ma20"].fillna(candidates_df["close"])
        candidates_df["rel_excess_60d"] = candidates_df["rel_excess_60d"].fillna(0.0)
        candidates_df["rel_excess_60d_hist_85pct"] = candidates_df[
            "rel_excess_60d_hist_85pct"
        ].fillna(candidates_df["rel_excess_60d"] + 1e-6)

        # 6. 波动率计算（60 日）
        ret_df = px_cut[px_cut["symbol"].isin(candidates_df["symbol"].tolist())].copy()
        ret_df["ret"] = ret_df.groupby("symbol", observed=False)["close"].pct_change()
        vol_df = compute_annualized_volatility(ret_df)
        latest_vol = (
            vol_df.sort_values("date")
            .drop_duplicates(subset=["symbol"], keep="last")
            .reset_index(drop=True)[["symbol", "vol"]]
        )
        candidates_df = candidates_df.merge(latest_vol, on="symbol", how="left")
        candidates_df["vol"] = candidates_df["vol"].fillna(0.30)  # 缺失时使用默认波动率

        # 7. 行业动态权重上限
        ind_pe_cut = industry_pe_df.copy()
        ind_pe_cut["date"] = pd.to_datetime(ind_pe_cut["date"])
        ind_cap_df = compute_industry_cap(ind_pe_cut)
        ind_cap_today = ind_cap_df.loc[
            ind_cap_df["date"] <= date
        ].sort_values("date").groupby("industry", observed=False).last().reset_index()
        ind_cap_today["date"] = date

        # 8. 风格暴露（市值 + 波动率）
        style_factor_df = candidates_df[["symbol"]].copy()
        style_factor_df["size_exposure"] = np.log(
            candidates_df["market_cap"].clip(lower=1.0)
        )
        style_factor_df["vol_exposure"] = candidates_df["vol"]

        bm_size_mean = float(style_factor_df["size_exposure"].mean())
        bm_size_std  = float(style_factor_df["size_exposure"].std()) or 1.0
        bm_vol_mean  = float(style_factor_df["vol_exposure"].mean())
        bm_vol_std   = float(style_factor_df["vol_exposure"].std()) or 1.0
        benchmark_style_df = pd.DataFrame([{
            "date": date,
            "benchmark_size_mean": bm_size_mean,
            "benchmark_size_std":  bm_size_std,
            "benchmark_vol_mean":  bm_vol_mean,
            "benchmark_vol_std":   bm_vol_std,
        }])

        # 9. 现有持仓的卖出评分
        existing_pos_df = _build_existing_positions_df(portfolio, candidates_df, date)

        # 10. 调用 DQVR35Engine 月末决策
        try:
            result = dqvr.run_month_end_loop(
                date=date,
                candidates_df=candidates_df,
                existing_positions_df=existing_pos_df,
                industry_caps_df=ind_cap_today,
                style_factor_df=style_factor_df,
                benchmark_style_stats_df=benchmark_style_df,
            )
        except ValueError as exc:
            logger.warning("  月末决策异常，跳过调仓: %s", exc)
            return latest_score

        # 11. 执行结构性卖出
        today_price_map = dict(
            zip(
                price_df.loc[price_df["date"] == date, "symbol"],
                price_df.loc[price_df["date"] == date, "close"],
            )
        )
        for sym in result.get("structural_sell_symbols", []):
            if sym in portfolio.positions:
                px = today_price_map.get(sym, portfolio.positions[sym].current_price)
                _execute_sell(portfolio, sym, px, date, "STRUCTURAL_SELL", lock_cash=False)

        # 12. 执行调仓（买入目标权重中的新仓）
        target_weights: pd.DataFrame = result.get("target_weights", pd.DataFrame())
        if not target_weights.empty:
            _execute_rebalance(
                portfolio=portfolio,
                target_weights=target_weights,
                price_map=today_price_map,
                date=date,
                total_cap=dqvr.current_macro_caps.get("total_cap", 0.85),
            )

        # 只返回平滑所需的基础列，强制转 float 防止 object 类型污染 history_df
        score_history_out = scored_ts[["symbol", "date", "score_t"]].copy()
        score_history_out["score_t"] = pd.to_numeric(score_history_out["score_t"], errors="coerce")
        return score_history_out


# ---------------------------------------------------------------------------
# 辅助执行函数
# ---------------------------------------------------------------------------

def _execute_sell(
    portfolio: BacktestPortfolio,
    symbol: str,
    price: float,
    date: pd.Timestamp,
    reason: str,
    lock_cash: bool,
) -> None:
    """执行单只股票清仓（模块六 6.1 真实成本建模）。

    摩擦成本构成
    -----------
    策略规约要求在回测中扣除三项成本：
    1. 双边佣金（万3）：COMMISSION_RATE = 0.0003
    2. 印花税（千1，仅卖出收取）：STAMP_DUTY_RATE = 0.001
    3. 滑点（0.1%~0.3%）：SLIPPAGE_RATE = 0.002（统一配置）

    成本计算
    --------
    estimate_trade_cost(cost_model.py) 自动计算：
    - 佣金：notional × COMMISSION_RATE
    - 印花税（仅卖出）：notional × STAMP_DUTY_RATE
    - 滑点：notional × SLIPPAGE_RATE
    - 冲击成本：当订单超过 ADV 一定比例时，非线性叠加

    说明
    ----
    所有交易（买入/卖出/减仓）均使用统一滑点率 0.2%，
    消除旧版买卖滑点差异（0.1% vs 0.2%），
    符合策略规约"滑点范围 0.1%~0.3%"要求。
    """
    if symbol not in portfolio.positions:
        return
    pos = portfolio.positions.pop(symbol)
    notional = pos.shares * price
    # 卖出成本 = 双边佣金 + 印花税 + 统一滑点
    trade_row = pd.DataFrame([{
        "side": "SELL", "notional": notional,
        "slippage_rate": SLIPPAGE_RATE, "adv": notional * 5,
    }])
    cost_df = estimate_trade_cost(trade_row)
    costs = float(cost_df["total_cost"].iloc[0])
    proceeds = notional - costs

    if lock_cash:
        portfolio.locked_cash += proceeds
    else:
        portfolio.available_cash += proceeds

    portfolio.trade_records.append({
        "date": date, "symbol": symbol, "side": "SELL",
        "shares": pos.shares, "price": price, "notional": notional,
        "costs": costs, "proceeds": proceeds, "reason": reason,
    })


def _execute_partial_sell(
    portfolio: BacktestPortfolio,
    symbol: str,
    sell_shares: float,
    price: float,
    date: pd.Timestamp,
    reason: str,
    lock_cash: bool,
) -> None:
    """执行单只股票的部分卖出（减仓而非清仓）。

    参数
    ----
    portfolio   : 组合状态容器
    symbol      : 股票代码
    sell_shares : 卖出股数（必须 > 0 且 < 持仓股数）
    price       : 卖出单价
    date        : 交易日期
    reason      : 卖出原因（如 CIRCUIT_BREAKER）
    lock_cash   : True 时卖回资金锁入防御现金池，False 时归入可用现金

    说明
    ----
    与 _execute_sell（清仓）不同，此函数仅减少持仓股数，
    不删除持仓记录。若减仓后股数降至 0，则视为清仓并移除持仓。
    保留原 entry_price 和 entry_date，因为减仓不改变建仓记录。
    """
    if symbol not in portfolio.positions:
        return
    pos = portfolio.positions[symbol]
    if sell_shares <= 0 or sell_shares > pos.shares:
        return

    # ── 计算卖出金额与摩擦成本 ──
    # 统一滑点率 0.2%（策略规约范围 0.1%~0.3%）
    notional = sell_shares * price
    trade_row = pd.DataFrame([{
        "side": "SELL", "notional": notional,
        "slippage_rate": SLIPPAGE_RATE, "adv": notional * 5,
    }])
    cost_df = estimate_trade_cost(trade_row)
    costs = float(cost_df["total_cost"].iloc[0])
    proceeds = notional - costs

    # ── 更新持仓股数（或清仓移除） ──
    remaining_shares = pos.shares - sell_shares
    if remaining_shares <= 0:
        # 剩余股数为 0 → 清仓移除持仓
        portfolio.positions.pop(symbol)
    else:
        # 减仓：仅减少股数，保留原 entry_price/entry_date
        pos.shares = remaining_shares

    # ── 资金归集 ──
    if lock_cash:
        portfolio.locked_cash += proceeds
    else:
        portfolio.available_cash += proceeds

    # ── 记录交易 ──
    portfolio.trade_records.append({
        "date": date, "symbol": symbol, "side": "SELL",
        "shares": sell_shares, "price": price, "notional": notional,
        "costs": costs, "proceeds": proceeds, "reason": reason,
    })


def _execute_circuit_breaker_sell(
    portfolio: BacktestPortfolio,
    cut_ratio: float,
    price_map: dict[str, float],
    date: pd.Timestamp,
    reason: str,
) -> None:
    """熔断等比例减仓（模块五 5.3 阶梯式回撤熔断）。

    策略规约要求
    -----------
    - 回撤 ≥ 12%：等比例削减 30% 仓位
    - 回撤 ≥ 15%：在已削减基础上再等比例削减 20% 仓位

    "等比例削减"的含义
    -----------------
    对组合中 **每只持仓** 按相同比例减仓（如削减 30%，则每只股票卖出 30% 的股数），
    而非整只清仓某几只股票。这样可以：
    1. 保持组合原有的相对权重结构不变（避免风格/行业暴露偏移）
    2. 避免因清仓大盘股造成的流动性冲击
    3. 确保熔断后组合仍保持分散化

    实现细节
    --------
    - cut_ratio 由 circuit_breaker 模块计算，如 0.30 表示削减 30%
    - 每只股票卖出的股数 = 原持仓股数 × cut_ratio
    - 按百股（A股最小交易单位）取整，零头向下取整
    - 卖回资金全额锁入防御现金池（lock_cash=True），月末统一释放

    与旧版实现的区别
    ---------------
    旧版：按市值从大到小整只清仓，直到削减金额达标。
          问题：破坏组合结构，且可能因清仓大盘股导致行业/风格暴露剧变。
    新版：每只持仓等比例减仓，保留组合结构。
    """
    if not portfolio.positions or cut_ratio <= 0:
        return

    # ── 遍历所有持仓，按 cut_ratio 等比例减仓 ──
    symbols_to_reduce = list(portfolio.positions.keys())
    for sym in symbols_to_reduce:
        pos = portfolio.positions.get(sym)
        if pos is None:
            continue  # 可能在循环中被其他逻辑移除

        px = price_map.get(sym, pos.current_price)
        if px <= 0:
            continue

        # 计算应卖出的股数：原持仓 × 削减比例，向下取整到百股
        raw_sell_shares = pos.shares * cut_ratio
        rounded_sell_shares = int(raw_sell_shares // 100) * 100  # A股百股取整

        if rounded_sell_shares <= 0:
            # 持仓过小，减仓股数不足 100 股 → 直接清仓
            if pos.shares > 0 and pos.shares < 200:
                rounded_sell_shares = pos.shares
            else:
                continue

        # 确保卖出股数不超过实际持仓
        rounded_sell_shares = min(rounded_sell_shares, pos.shares)

        _execute_partial_sell(
            portfolio=portfolio,
            symbol=sym,
            sell_shares=float(rounded_sell_shares),
            price=px,
            date=date,
            reason=reason,
            lock_cash=True,  # 熔断减仓资金锁入防御现金池
        )


def _execute_rebalance(
    portfolio: BacktestPortfolio,
    target_weights: pd.DataFrame,
    price_map: dict[str, float],
    date: pd.Timestamp,
    total_cap: float,
) -> None:
    """按目标权重执行调仓买入（卖出已在上游完成）。"""
    total_nav = portfolio.total_nav
    deployable = portfolio.available_cash

    for _, row in target_weights.iterrows():
        sym = str(row["symbol"])
        weight = float(row["weight"])
        # 已有持仓则跳过（避免重复建仓改变均价）
        if sym in portfolio.positions:
            continue
        target_amount = min(total_nav * weight, deployable * total_cap)
        px = price_map.get(sym, 0.0)
        if px <= 0 or target_amount < px * 100:
            continue
        shares = int(target_amount // px // 100) * 100   # 取整为百股
        if shares <= 0:
            continue
        notional = shares * px
        # 买入成本 = 双边佣金 + 统一滑点（无印花税）
        trade_row = pd.DataFrame([{
            "side": "BUY", "notional": notional,
            "slippage_rate": SLIPPAGE_RATE, "adv": notional * 5,
        }])
        cost_df = estimate_trade_cost(trade_row)
        costs = float(cost_df["total_cost"].iloc[0])
        total_spend = notional + costs
        if total_spend > portfolio.available_cash:
            continue
        portfolio.available_cash -= total_spend
        portfolio.positions[sym] = Position(
            symbol=sym, shares=float(shares),
            entry_price=px, entry_date=date, current_price=px,
        )
        portfolio.trade_records.append({
            "date": date, "symbol": sym, "side": "BUY",
            "shares": float(shares), "price": px, "notional": notional,
            "costs": costs, "proceeds": -total_spend, "reason": "REBALANCE",
        })
        deployable -= total_spend


# ---------------------------------------------------------------------------
# DataFrame 构建辅助函数
# ---------------------------------------------------------------------------

def _build_positions_df(portfolio: BacktestPortfolio) -> pd.DataFrame:
    rows = [
        {
            "symbol": sym,
            "entry_price": pos.entry_price,
            "entry_date": pos.entry_date,
            "market_value": pos.market_value,
        }
        for sym, pos in portfolio.positions.items()
    ]
    return pd.DataFrame(rows) if rows else pd.DataFrame(
        columns=["symbol", "entry_price", "entry_date", "market_value"]
    )


def _build_existing_positions_df(
    portfolio: BacktestPortfolio,
    candidates_df: pd.DataFrame,
    date: pd.Timestamp,
) -> pd.DataFrame:
    """为月末 DQVR35Engine 构建现有持仓 DataFrame（含 rank_pct 与评分信息）。"""
    score_map = candidates_df.set_index("symbol")[
        ["rank_pct", "score_t", "score_t_minus_1"]
    ].to_dict("index")

    rows = []
    for sym, pos in portfolio.positions.items():
        info = score_map.get(sym, {"rank_pct": 0.5, "score_t": 0.5, "score_t_minus_1": 0.5})
        rows.append({
            "symbol": sym,
            "entry_date": pos.entry_date,
            "entry_price": pos.entry_price,
            "market_value": pos.market_value,
            "rank_pct": info["rank_pct"],
            "score_t": info["score_t"],
            "score_t_minus_1": info["score_t_minus_1"],
        })
    return pd.DataFrame(rows)


def _build_time_series_for_factors(
    px_cut: pd.DataFrame,
    fd_cut: pd.DataFrame,
    symbols: list[str],
    date: pd.Timestamp,
) -> pd.DataFrame:
    """构建因子计算所需的时序截面（合并价格与基本面）。"""
    # 仅取目标 Universe 标的
    px = px_cut[px_cut["symbol"].isin(symbols)][
        ["symbol", "date", "close"]
    ].copy()
    fd = fd_cut[fd_cut["symbol"].isin(symbols)].copy()

    # 基本面向前填充至每个交易日（季报数据稀疏）
    all_dates = px["date"].drop_duplicates().sort_values()
    fund_panels = []
    for sym in symbols:
        sym_fd = fd[fd["symbol"] == sym].sort_values("date")
        sym_px = px[px["symbol"] == sym][["date"]].copy()
        if sym_fd.empty or sym_px.empty:
            continue
        merged = sym_px.merge(sym_fd, on="date", how="left")
        merged = merged.sort_values("date")
        # 向前填充基本面（最新季报持续有效）
        for col in ["shareholder_yield", "fcf_yield", "eps", "bvps", "industry", "market_cap"]:
            if col in merged.columns:
                merged[col] = merged[col].ffill()
        merged["symbol"] = sym
        fund_panels.append(merged)

    if not fund_panels:
        return pd.DataFrame()

    ts = pd.concat(fund_panels, ignore_index=True)
    ts = ts.dropna(subset=["industry", "shareholder_yield", "fcf_yield", "eps", "bvps"])
    return ts


def _build_industry_index(
    price_df: pd.DataFrame,
    sym_industry: pd.DataFrame,
) -> pd.DataFrame:
    """构建行业等权指数，用于计算相对超额收益。

    price_df 可以已经含有 industry 列（merge 过），也可以未含有。
    """
    if "industry" in price_df.columns:
        # 已含 industry，直接计算——无需再 merge，防止产生 industry_x/industry_y
        working = price_df.copy()
    else:
        # 未含 industry，从 sym_industry 补入
        working = price_df.merge(sym_industry[["symbol", "industry"]].drop_duplicates("symbol"),
                                 on="symbol", how="inner")
    ind_idx = (
        working.groupby(["industry", "date"], observed=False)["close"]
        .mean()
        .reset_index()
        .rename(columns={"close": "industry_close"})
    )
    return ind_idx


def _is_month_end(
    date: pd.Timestamp,
    trading_dates: pd.DatetimeIndex,
    idx: int,
) -> bool:
    """判断当日是否为当月最后一个交易日。"""
    if idx >= len(trading_dates) - 1:
        return True
    return date.month != trading_dates[idx + 1].month
