"""DQVR 3.5 回测数据适配层。

包含：
    AbstractDataAdapter   数据接口抽象基类（可接入 Tushare / JoinQuant / 本地 CSV）
    SyntheticDataAdapter  合成仿真数据生成器（用于离线验证与参数测试）

合成数据规格
-----------
- 80 只股票，3 个申万二级行业（每行业约 27 只）
- 日线数据：OHLCV + is_normal_trade + is_st
- 基本面数据（季度频率）：shareholder_yield / fcf_yield / eps / bvps / market_cap
- 行业 PE 序列：用于动态行业权重上限判断
"""

from __future__ import annotations

import abc
from typing import Sequence

import numpy as np
import pandas as pd


class AbstractDataAdapter(abc.ABC):
    """数据适配层抽象基类，所有数据源（Tushare / JoinQuant / CSV）必须实现此接口。"""

    @abc.abstractmethod
    def get_trading_dates(self, start: str, end: str) -> pd.DatetimeIndex:
        """返回区间内的工作日序列（交易日历近似）。"""

    @abc.abstractmethod
    def get_price_df(self) -> pd.DataFrame:
        """全量日线价格数据：[symbol, date, open, high, low, close, volume, amount, is_normal_trade, is_st]。"""

    @abc.abstractmethod
    def get_fundamental_df(self) -> pd.DataFrame:
        """全量季报基本面数据（PIT 标注）：
        [symbol, date, industry, market_cap, shareholder_yield, fcf_yield, eps, bvps]。"""

    @abc.abstractmethod
    def get_industry_pe_df(self) -> pd.DataFrame:
        """行业 PE 序列：[industry, date, pe]，用于计算行业动态权重上限。"""


# ---------------------------------------------------------------------------
# 合成数据生成器
# ---------------------------------------------------------------------------

class SyntheticDataAdapter(AbstractDataAdapter):
    """基于随机过程的合成仿真数据生成器。

    使用多元正态分布模拟相关收益率，部分股票具有系统性 Alpha（质量溢价）。
    所有生成数据均在构造时完成，后续查询均为内存读取。

    参数
    ----
    n_stocks    股票数量（默认 80）
    start_date  历史起始日（默认 2018-01-01，供 walk-forward 含足够热身数据）
    end_date    历史截止日（默认 2025-01-01）
    seed        随机种子，保证可复现
    """

    N_INDUSTRIES = 3
    INDUSTRY_NAMES = ["电子元件", "医疗器械", "消费电子"]

    def __init__(
        self,
        n_stocks: int = 80,
        start_date: str = "2018-01-01",
        end_date: str = "2025-01-01",
        seed: int = 42,
    ) -> None:
        self.n_stocks = n_stocks
        self.start_date = pd.Timestamp(start_date)
        self.end_date = pd.Timestamp(end_date)
        self.seed = seed

        self._rng = np.random.default_rng(seed)
        self._generate_all()

    # ------------------------------------------------------------------
    # AbstractDataAdapter 接口实现
    # ------------------------------------------------------------------

    def get_trading_dates(self, start: str, end: str) -> pd.DatetimeIndex:
        s, e = pd.Timestamp(start), pd.Timestamp(end)
        return pd.bdate_range(
            max(s, self.start_date), min(e, self.end_date)
        )

    def get_price_df(self) -> pd.DataFrame:
        return self._price_df.copy()

    def get_fundamental_df(self) -> pd.DataFrame:
        return self._fundamental_df.copy()

    def get_industry_pe_df(self) -> pd.DataFrame:
        return self._industry_pe_df.copy()

    # ------------------------------------------------------------------
    # 数据生成
    # ------------------------------------------------------------------

    def _generate_all(self) -> None:
        rng = self._rng

        # 交易日历
        trading_dates = pd.bdate_range(self.start_date, self.end_date)
        T = len(trading_dates)

        # 股票元数据
        symbols = [f"SZ{60000 + i:04d}" for i in range(self.n_stocks)]
        n_ind = self.N_INDUSTRIES
        industries = [
            self.INDUSTRY_NAMES[i % n_ind] for i in range(self.n_stocks)
        ]
        # 质量得分：决定 Alpha 大小（一半为高质量）
        quality = rng.choice([1, 0], size=self.n_stocks, p=[0.45, 0.55]).astype(float)

        # 年化参数 → 日参数
        annual_drift_base = 0.05
        annual_drift_alpha = 0.06    # 高质量额外 Alpha
        annual_vol = 0.30
        dt = 1.0 / 252

        mu_annual = annual_drift_base + quality * annual_drift_alpha
        mu_daily = mu_annual * dt
        sigma_daily = annual_vol * np.sqrt(dt)

        # 相关矩阵：行业内 0.45，跨行业 0.15
        corr = np.full((self.n_stocks, self.n_stocks), 0.15)
        for i in range(self.n_stocks):
            for j in range(self.n_stocks):
                if industries[i] == industries[j]:
                    corr[i, j] = 0.45
        np.fill_diagonal(corr, 1.0)
        # Cholesky 分解生成相关收益率
        L = np.linalg.cholesky(corr)
        z = rng.standard_normal((T, self.n_stocks))
        corr_z = z @ L.T                                          # (T, N)
        daily_ret = mu_daily + sigma_daily * corr_z               # (T, N)

        # 起始价格：10~80 元对数均匀
        start_prices = np.exp(rng.uniform(np.log(10), np.log(80), self.n_stocks))
        prices = np.ones((T, self.n_stocks)) * start_prices
        for t in range(1, T):
            prices[t] = prices[t - 1] * (1.0 + daily_ret[t])
        prices = np.maximum(prices, 0.5)    # 防止价格为负

        # OHLCV 构造
        intraday_std = 0.008
        high_factor = np.abs(rng.normal(0, intraday_std, (T, self.n_stocks)))
        low_factor  = np.abs(rng.normal(0, intraday_std, (T, self.n_stocks)))
        highs  = prices * (1.0 + high_factor)
        lows   = prices * (1.0 - low_factor)
        opens  = np.concatenate([
            start_prices[np.newaxis, :],
            prices[:-1] * (1 + rng.normal(0, 0.003, (T - 1, self.n_stocks)))
        ], axis=0)
        volumes = rng.lognormal(14, 1.0, (T, self.n_stocks))

        # 成交额（元）：确保超过 1 亿（过滤条件）
        market_cap_factor = np.exp(rng.uniform(np.log(1.0e10), np.log(5.0e11), self.n_stocks))
        base_amount = rng.lognormal(np.log(2e8), 0.8, (T, self.n_stocks))

        # 少量股票设置流动性不足（成交额 < 1 亿，用于测试过滤逻辑）
        illiquid_idx = rng.choice(self.n_stocks, size=5, replace=False)
        base_amount[:, illiquid_idx] *= 0.3

        # is_normal_trade：约 2% 的随机停牌
        normal_trade = rng.random((T, self.n_stocks)) > 0.02

        # is_st：随机 3 只 ST
        st_flags = np.zeros(self.n_stocks, dtype=bool)
        st_flags[rng.choice(self.n_stocks, 3, replace=False)] = True

        # ---------- 构建价格 DataFrame ----------
        # 注意：industry 和 market_cap 属于基本面域，不放入价格表（防止 merge 列名冲突）
        records = []
        for j, sym in enumerate(symbols):
            df_sym = pd.DataFrame({
                "symbol": sym,
                "date":   trading_dates,
                "open":   opens[:, j].round(2),
                "high":   highs[:, j].round(2),
                "low":    lows[:, j].round(2),
                "close":  prices[:, j].round(2),
                "volume": volumes[:, j].astype(int),
                "amount": base_amount[:, j].round(0),
                "is_normal_trade": normal_trade[:, j],
                # is_st 属于基本面字段，从 fund_df 获取，不放入价格表
            })
            records.append(df_sym)
        self._price_df = pd.concat(records, ignore_index=True)

        # ---------- 基本面数据（季度频率） ----------
        quarter_ends = pd.date_range(self.start_date, self.end_date, freq="QE")
        fund_records = []
        for j, sym in enumerate(symbols):
            q = quality[j]
            for qd in quarter_ends:
                noise = rng.normal(0, 0.005)
                fund_records.append({
                    "symbol": sym,
                    "date":   qd,
                    "industry": industries[j],
                    "market_cap": market_cap_factor[j] * (1 + rng.normal(0, 0.05)),
                    "shareholder_yield": max(0.01, 0.03 + q * 0.04 + noise),
                    "fcf_yield":  max(0.005, 0.02 + q * 0.04 + rng.normal(0, 0.005)),
                    "eps":  max(0.1, 0.5 + q * 1.0 + rng.normal(0, 0.1)),
                    "bvps": max(1.0, 5.0 + q * 5.0 + rng.normal(0, 0.5)),
                    "is_st": st_flags[j],
                })
        self._fundamental_df = pd.DataFrame(fund_records)

        # ---------- 行业 PE 序列（月度） ----------
        month_ends = pd.date_range(self.start_date, self.end_date, freq="ME")
        pe_records = []
        for ind in self.INDUSTRY_NAMES:
            base_pe = rng.uniform(15, 35)
            for md in month_ends:
                pe_records.append({
                    "industry": ind,
                    "date": md,
                    "pe": max(5.0, base_pe + rng.normal(0, 3.0)),
                })
        self._industry_pe_df = pd.DataFrame(pe_records)
