"""DQVR 3.5 策略系统主入口。

用法
----
  python main.py                     # 全量回测 + 绩效摘要
  python main.py --mode validate     # 额外运行模块六三维验证
  python main.py --start 2020-01-01 --end 2024-01-01   # 自定义回测区间

依赖
----
  pip install -r requirements.txt
"""

from __future__ import annotations

import argparse
import logging
import sys
import os

# 确保项目根目录在模块搜索路径中（直接运行时使用）
sys.path.insert(0, os.path.dirname(__file__))

import pandas as pd

from backtest import (
    BacktestEngine,
    SyntheticDataAdapter,
    compute_performance_metrics,
    print_metrics,
    run_full_validation,
)

# 设置日志级别（INFO 显示调仓进度，WARNING 只显示警告）
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="DQVR 3.5 策略回测系统")
    parser.add_argument(
        "--mode",
        choices=["backtest", "validate"],
        default="backtest",
        help="运行模式：backtest（仅回测）/ validate（回测 + 模块六验证）",
    )
    parser.add_argument("--start", default="2020-01-01", help="回测起始日（YYYY-MM-DD）")
    parser.add_argument("--end",   default="2024-12-31", help="回测截止日（YYYY-MM-DD）")
    parser.add_argument(
        "--capital", type=float, default=10_000_000.0,
        help="初始资金（元，默认 1000 万）",
    )
    parser.add_argument(
        "--n-stocks", type=int, default=80,
        help="合成数据股票数量（默认 80）",
    )
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # ── 1. 初始化合成数据适配器 ──────────────────────────────────────────
    logger.info("初始化合成数据适配器 (n_stocks=%d, seed=%d)...", args.n_stocks, args.seed)
    adapter = SyntheticDataAdapter(
        n_stocks=args.n_stocks,
        start_date="2018-01-01",    # 数据从 2018 起，供热身使用
        end_date="2025-01-01",
        seed=args.seed,
    )

    # ── 2. 主回测 ─────────────────────────────────────────────────────────
    logger.info("开始回测：%s ~ %s，初始资金 %.0f 元...", args.start, args.end, args.capital)
    engine = BacktestEngine(adapter, initial_capital=args.capital)
    nav_df, trade_df = engine.run(args.start, args.end)

    # ── 3. 绩效指标 ────────────────────────────────────────────────────────
    metrics = compute_performance_metrics(nav_df, trade_df if not trade_df.empty else None)
    print_metrics(metrics)

    # 保存净值曲线
    nav_out = os.path.join(os.path.dirname(__file__), "backtest_nav.csv")
    nav_df.to_csv(nav_out, index=False, encoding="utf-8-sig")
    logger.info("净值曲线已保存至 %s", nav_out)

    # 保存交易记录
    if not trade_df.empty:
        trade_out = os.path.join(os.path.dirname(__file__), "backtest_trades.csv")
        trade_df.to_csv(trade_out, index=False, encoding="utf-8-sig")
        logger.info("交易记录已保存至 %s", trade_out)

    # ── 4. 模块六验证（可选）─────────────────────────────────────────────
    if args.mode == "validate":
        logger.info("启动模块六鲁棒性验证协议...")
        # 参数扰动与 Walk-forward 使用 2020-2024 区间
        validation_results = run_full_validation(
            data_adapter=adapter,
            full_start=args.start,
            full_end=args.end,
            initial_capital=args.capital,
        )
        # 保存验证结果
        for name, df in validation_results.items():
            out_path = os.path.join(os.path.dirname(__file__), f"validation_{name}.csv")
            df.to_csv(out_path, index=False, encoding="utf-8-sig")
            logger.info("验证结果 [%s] 已保存至 %s", name, out_path)

    logger.info("DQVR 3.5 运行完毕。")


if __name__ == "__main__":
    main()
