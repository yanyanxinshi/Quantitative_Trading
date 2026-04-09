"""DQVR 3.5 鲁棒性三维验证协议（模块六）。

三维验证
--------
1. SensitivityAnalyzer  参数扰动分析（6.2.1）
   - 将买入阈值 BUY_PCT 从 20% 上下浮动至 15% / 25%
   - 将绝对止损 LOSS_MAX 从 8% 浮动至 6% / 10%
   - 判定：净值曲线是否发生非线性崩塌（Sharpe 降幅 > 50%）

2. WalkForwardAnalyzer  滚动窗口寻优（6.2.2）
   - 3 年训练 + 1 年样本外盲测，每次向前滚动 1 年
   - 输出每个样本外期的绩效汇总

3. RegimeAnalyzer  极端周期切割（6.2.3）
   - 2018（单边熊市）
   - 2019-2021（结构性牛市）
   - 2024-2025（高波震荡）
"""

from __future__ import annotations

import logging
from copy import deepcopy
from typing import Any

import pandas as pd

import config.settings as _settings
from backtest.data_adapter import AbstractDataAdapter
from backtest.engine import BacktestEngine
from backtest.metrics import compute_performance_metrics, print_metrics

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 1. 参数扰动分析
# ---------------------------------------------------------------------------

class SensitivityAnalyzer:
    """参数扰动分析：验证策略对关键参数的稳健性。

    判定标准（遵循策略规约 6.2.1）
    --------------------------------
    - 若任意参数扰动后 Sharpe Ratio 相比基准降幅 > 50%，判定模型失效。
    - 若年化收益变为负，判定不可接受。
    """

    # 测试参数网格
    PARAM_GRID = {
        "BUY_PCT":  [0.15, 0.20, 0.25],
        "LOSS_MAX": [0.06, 0.08, 0.10],
    }

    def __init__(
        self,
        data_adapter: AbstractDataAdapter,
        backtest_start: str,
        backtest_end: str,
        initial_capital: float = 10_000_000.0,
    ) -> None:
        self.adapter = data_adapter
        self.bt_start = backtest_start
        self.bt_end   = backtest_end
        self.initial_capital = initial_capital

    def run(self) -> pd.DataFrame:
        """遍历参数网格运行回测，返回对比表。"""
        results = []
        base_sharpe: float | None = None

        for param_name, values in self.PARAM_GRID.items():
            for val in values:
                # 修改全局配置（注：生产环境应使用依赖注入，此处临时 patch）
                original = getattr(_settings, param_name)
                setattr(_settings, param_name, val)
                is_base = (val == original)

                logger.info("[敏感性] %s=%.2f 回测中...", param_name, val)
                try:
                    engine = BacktestEngine(self.adapter, self.initial_capital)
                    nav_df, trade_df = engine.run(self.bt_start, self.bt_end)
                    metrics = compute_performance_metrics(nav_df, trade_df)
                except Exception as exc:
                    logger.warning("  回测异常: %s", exc)
                    metrics = {"ann_return": None, "sharpe_ratio": None}
                finally:
                    setattr(_settings, param_name, original)    # 恢复原值

                sharpe = metrics.get("sharpe_ratio")
                if is_base and base_sharpe is None:
                    base_sharpe = sharpe

                row = {
                    "param": param_name,
                    "value": val,
                    "is_base": is_base,
                    **{k: metrics.get(k) for k in (
                        "ann_return", "sharpe_ratio", "calmar_ratio",
                        "max_drawdown", "win_rate_monthly",
                    )},
                }
                results.append(row)

        df = pd.DataFrame(results)
        # 计算相对基准的 Sharpe 降幅
        if base_sharpe and base_sharpe != 0:
            df["sharpe_drop_pct"] = (base_sharpe - df["sharpe_ratio"]) / abs(base_sharpe)
            df["stability_pass"] = df["sharpe_drop_pct"] < 0.50
        return df


# ---------------------------------------------------------------------------
# 2. 滚动窗口 Walk-Forward 分析
# ---------------------------------------------------------------------------

class WalkForwardAnalyzer:
    """滚动窗口寻优：3 年训练 + 1 年样本外盲测，验证参数平稳变迁能力。

    注意：当前实现将训练期用于热身（无参数优化逻辑），
    样本外期用于独立绩效评估，形成多折交叉验证报告。
    """

    TRAIN_YEARS = 3
    TEST_YEARS  = 1

    def __init__(
        self,
        data_adapter: AbstractDataAdapter,
        universe_start: str,
        universe_end: str,
        initial_capital: float = 10_000_000.0,
    ) -> None:
        self.adapter = data_adapter
        self.u_start = pd.Timestamp(universe_start)
        self.u_end   = pd.Timestamp(universe_end)
        self.initial_capital = initial_capital

    def run(self) -> pd.DataFrame:
        """执行滚动窗口测试，返回每折样本外绩效汇总。"""
        folds: list[dict[str, Any]] = []
        fold_id = 0
        train_start = self.u_start

        while True:
            train_end = train_start + pd.DateOffset(years=self.TRAIN_YEARS)
            test_end  = train_end   + pd.DateOffset(years=self.TEST_YEARS)

            if test_end > self.u_end:
                break

            logger.info(
                "[WalkForward] 折 %d：训练 %s~%s，样本外 %s~%s",
                fold_id,
                train_start.date(), train_end.date(),
                train_end.date(), test_end.date(),
            )

            # 样本外回测（训练期数据用作热身 / 状态初始化）
            engine = BacktestEngine(self.adapter, self.initial_capital)
            try:
                nav_df, trade_df = engine.run(
                    str(train_start.date()), str(test_end.date())
                )
                # 只评估样本外段绩效
                oos_nav = nav_df[nav_df["date"] >= train_end].copy()
                oos_nav["nav"] = oos_nav["nav"] / float(oos_nav["nav"].iloc[0])
                oos_trade = trade_df[trade_df["date"] >= train_end].copy() if not trade_df.empty else pd.DataFrame()
                metrics = compute_performance_metrics(oos_nav, oos_trade if not oos_trade.empty else None)
            except Exception as exc:
                logger.warning("  折 %d 回测异常: %s", fold_id, exc)
                metrics = {}

            folds.append({
                "fold": fold_id,
                "train_start": str(train_start.date()),
                "train_end":   str(train_end.date()),
                "test_start":  str(train_end.date()),
                "test_end":    str(test_end.date()),
                **{k: metrics.get(k) for k in (
                    "ann_return", "sharpe_ratio", "calmar_ratio",
                    "max_drawdown", "win_rate_monthly",
                )},
            })

            # 向前滚动 1 年
            train_start = train_start + pd.DateOffset(years=self.TEST_YEARS)
            fold_id += 1

        return pd.DataFrame(folds)


# ---------------------------------------------------------------------------
# 3. 极端周期切割分析
# ---------------------------------------------------------------------------

class RegimeAnalyzer:
    """极端周期切割测试：分别验证策略在不同市场环境下的表现。

    覆盖周期（遵循策略规约 6.2.3）
    --------------------------------
    - 2018         单边熊市
    - 2019-2021    结构性牛市
    - 2024-2025    微盘股踩踏 + 高波震荡
    """

    REGIMES = {
        "2018_bear":        ("2018-01-01", "2018-12-31"),
        "2019_2021_bull":   ("2019-01-01", "2021-12-31"),
        "2024_2025_volatile": ("2024-01-01", "2025-01-01"),
    }

    def __init__(
        self,
        data_adapter: AbstractDataAdapter,
        initial_capital: float = 10_000_000.0,
    ) -> None:
        self.adapter = data_adapter
        self.initial_capital = initial_capital

    def run(self) -> pd.DataFrame:
        """对每个极端周期独立运行回测，返回绩效对比表。"""
        rows = []
        for regime_name, (start, end) in self.REGIMES.items():
            # 确认数据适配器覆盖该区间
            avail = self.adapter.get_trading_dates(start, end)
            if len(avail) < 20:
                logger.warning("  周期 %s 数据不足，跳过", regime_name)
                rows.append({"regime": regime_name, "available_days": len(avail)})
                continue

            logger.info("[周期测试] %s (%s ~ %s)...", regime_name, start, end)
            engine = BacktestEngine(self.adapter, self.initial_capital)
            try:
                nav_df, trade_df = engine.run(start, end)
                metrics = compute_performance_metrics(nav_df, trade_df if not trade_df.empty else None)
            except Exception as exc:
                logger.warning("  周期 %s 回测异常: %s", regime_name, exc)
                metrics = {}

            rows.append({
                "regime": regime_name,
                "start": start,
                "end":   end,
                "available_days": len(avail),
                **{k: metrics.get(k) for k in (
                    "ann_return", "sharpe_ratio", "calmar_ratio",
                    "max_drawdown", "win_rate_monthly",
                )},
            })

        return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 便捷入口函数
# ---------------------------------------------------------------------------

def run_full_validation(
    data_adapter: AbstractDataAdapter,
    full_start: str,
    full_end: str,
    initial_capital: float = 10_000_000.0,
) -> dict[str, pd.DataFrame]:
    """一键运行全部三维验证，返回各模块结果 DataFrame。

    返回字典键名
    ----------
    sensitivity   参数扰动分析结果
    walk_forward  滚动窗口盲测结果
    regime        极端周期切割结果
    """
    print("\n" + "=" * 60)
    print("  DQVR 3.5  模块六：鲁棒性三维验证协议")
    print("=" * 60)

    print("\n[1/3] 参数扰动分析...")
    sens = SensitivityAnalyzer(data_adapter, full_start, full_end, initial_capital).run()
    print(sens.to_string(index=False))

    print("\n[2/3] 滚动窗口 Walk-Forward 测试...")
    wf = WalkForwardAnalyzer(data_adapter, full_start, full_end, initial_capital).run()
    print(wf.to_string(index=False))

    print("\n[3/3] 极端周期切割测试...")
    regime = RegimeAnalyzer(data_adapter, initial_capital).run()
    print(regime.to_string(index=False))

    return {
        "sensitivity":  sens,
        "walk_forward": wf,
        "regime":       regime,
    }
