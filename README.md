# DQVR 3.5 稳健自适应量化交易系统

## 项目简介

DQVR 3.5（稳健自适应实盘版）是一个完整的量化交易策略回测系统，实现了基于多因子评分、宏观状态机、自适应风控的机构级股票投资策略。系统严格分离日内风控与月末调仓，采用鲁棒的数据处理方法和全面的风险管理机制。

### 核心特性

- **多因子 Alpha 模型**：净股东回报收益率 + 自由现金流收益率 + EPS 预期修正率（BVPS 分母）
- **宏观状态机**：基于市场广度的三态施密特触发器（STRONG/NEUTRAL/WEAK），动态调整仓位上限
- **自适应风控**：ATR 动态止损 + 阶梯式回撤熔断 + 风格中性化
- **稳健数据处理**：PIT T+2 滞后 + 30% 缺失率剔除 + 中位数/MAD Robust Z-score
- **真实成本建模**：双边佣金（万3）+ 印花税（千1）+ 滑点（0.2%）+ 冲击成本
- **双重行业约束**：资金权重上限（25%/35%）+ 持仓数量上限（25%）

---

## 快速开始

### 环境要求

- Python >= 3.10
- pip >= 21.0

### 安装依赖

```bash
cd DQVR_3.5_System
pip install -r requirements.txt
```

### 数据准备

系统需要以下历史数据（通过 `AbstractDataAdapter` 接口提供）：

| 数据类型 | 必需列 | 说明 |
|----------|---------|------|
| **价格数据** | symbol, date, close, amount | 日行情数据（收盘价、成交额）|
| **基本面数据** | symbol, date, shareholder_yield, fcf_yield, eps, bvps, market_cap, is_st, industry | 季报财务数据 + 行业分类 |
| **行业 PE 数据** | industry, date, pe | 申万二级行业 PE-TTM 时序 |

### 运行回测

```bash
python main.py --start 2020-01-01 --end 2025-12-31
```

**输出：**
- `backtest_nav.csv`：每日净值序列
- 交易日志（控制台/日志文件）：每日成交记录

---

## 项目结构

```
DQVR_3.5_System/
├── config/
│   └── settings.py           # 策略参数配置（六大模块规约）
├── data/
│   ├── data_loader.py        # PIT 数据加载 + 缺失率过滤
│   └── robust_math.py       # 鲁棒统计（Winsorize + MAD Z-score）
├── alpha/
│   ├── universe.py          # 宇宙池过滤（市值/流动性/停牌/ST）
│   ├── factors.py           # 多因子评分流水线
│   └── momentum.py         # 动量过滤（MA20 + 60日超额）
├── portfolio/
│   ├── state_machine.py     # 买入/卖出状态机（缓冲区延缓/锁仓）
│   ├── weight_allocator.py  # 波动率平价权重分配（双重行业约束）
│   └── cost_model.py      # 交易成本模型（佣金/印花税/滑点/冲击）
├── risk/
│   ├── macro_filter.py      # 宏观状态机（施密特触发器）
│   ├── stop_loss.py        # 逐仓止损（ATR + 8% 绝对止损）
│   ├── circuit_breaker.py   # 组合熔断（12%/15% 回撤双层熔断）
│   └── style_neutral.py    # 风格中性化 + 行业软约束
├── core/
│   └── engine.py          # 核心决策引擎（DQVR35Engine）
├── backtest/
│   ├── engine.py           # 回测引擎（BacktestEngine）
│   ├── data_adapter.py     # 抽象数据适配器接口
│   ├── metrics.py          # 绩效指标计算
│   └── validation.py      # 三维鲁棒性测试
├── main.py               # 主入口（命令行参数解析）
├── requirements.txt       # Python 依赖
└── README.md            # 本文件
```

---

## 策略规约六大模块

### 模块一：宇宙池与稳健数据系统

| 规约 | 实现 |
|------|------|
| 总市值 > 100 亿元 | `MARKET_CAP_MIN = 100e8` |
| 剔除 ST 及 *ST | `_build_non_st_mask()` |
| 20 日均额 > 1 亿元 | `VOL_MIN = 1e8` |
| 12 月连续停牌 ≤ 20 日 | `_max_consecutive_ones()` |
| 60 日正常交易 > 90% | `normal_ratio_mask` |
| PIT T+2 滞后 | `apply_pit_lag(lag_days=2)` |
| 缺失率 > 30% 剔除 | `MISSING_TOLERANCE = 0.30` |
| 2%/98% Winsorize | `winsorize_by_group()` |
| 中位数/MAD Robust Z-score | `robust_zscore_by_group()` |

### 模块二：多因子评分与平滑引擎

| 规约 | 实现 |
|------|------|
| 三因子：净股东回报 + FCF 收益率 + EPS 修正率/BVPS | `compute_pit_factors()` |
| 行业内百分位排名 | `rank(ascending=False, pct=True)` |
| 等权合成 | `(P1 + P2 + P3) / 3` |
| 指数平滑（0.7/0.3） | `Score_final = 0.7×St + 0.3×St-1` |

### 模块三：宏观状态机与软约束

| 规约 | 实现 |
|------|------|
| Breadth（收盘价>MA60 比例） | `compute_breadth()` |
| 迟滞确认（连续 3 日） | `BREADTH_CONFIRM_DAYS = 3` |
| STRONG：>50%，仓位 95%，单票 10% | `TOTAL_CAP_STRONG=0.95`, `SINGLE_CAP_STRONG=0.10` |
| WEAK：<30%，仓位 65%，单票 5% | `TOTAL_CAP_WEAK=0.65`, `SINGLE_CAP_WEAK=0.05` |
| NEUTRAL：30%~50%，仓位 85%，单票 8% | `TOTAL_CAP_NEUTRAL=0.85`, `SINGLE_CAP_NEUTRAL=0.08` |
| 行业权重上限 25%（低估值放宽 35%） | `IND_WEIGHT_BASE=0.25`, `IND_WEIGHT_RELAX=0.35` |
| 行业持仓数量 ≤ 总数 25% | `IND_COUNT_MAX_PCT=0.25` |
| 风格暴露 ±0.7σ | `STYLE_EXPOSURE_LIMIT=0.7` |

### 模块四：自适应进出场状态机

| 规约 | 实现 |
|------|------|
| 买入区：行业前 20% | `BUY_PCT = 0.20` |
| 持有区：行业前 35% | `HOLD_PCT = 0.35` |
| 缓冲区：行业前 45% | `BUFFER_PCT = 0.45` |
| 买入三重过滤（分位 + MA20 + 非过热） | `_filter_month_end_candidates()` |
| ATR 动态止损（2.5×ATR） | `ATR_MULT = 2.5` |
| 绝对止损 8% | `LOSS_MAX = 0.08` |
| 缓冲区延缓（衰减 < 20%） | `DECAY_LIMIT = 0.20` |
| 强制锁仓 20 日 | `LOCK_DAYS = 20` |

### 模块五：资金闭环与极限风控

| 规约 | 实现 |
|------|------|
| 目标持仓 25-45 只 | `TARGET_HOLDINGS_MIN=25`, `MAX=45` |
| 权重 ∝ 1/Vol^0.8 | `VOL_POWER = 0.8` |
| 止损资金锁入防御池 | `portfolio.locked_cash` |
| 严禁月中补仓 | `_daily_risk_loop` guardrail |
| 阶梯熔断：-12% 砍 30% | `DD_LVL1=0.12`, `DD_LVL1_CUT=0.30` |
| 阶梯熔断：-15% 再砍 20% | `DD_LVL2=0.15`, `DD_LVL2_CUT=0.20` |

### 模块六：实盘摩擦与检验标准

| 规约 | 实现 |
|------|------|
| 双边佣金万 3 | `COMMISSION_RATE = 0.0003` |
| 印花税千 1（仅卖出） | `STAMP_DUTY_RATE = 0.001` |
| 滑点 0.2% | `SLIPPAGE_RATE = 0.002` |
| 冲击成本（非线性） | `estimate_trade_cost()` |

---

## 自定义数据适配器

若使用自有数据源，需实现 `AbstractDataAdapter` 接口：

```python
from backtest.data_adapter import AbstractDataAdapter
import pandas as pd

class MyDataAdapter(AbstractDataAdapter):
    def get_trading_dates(self, start: str, end: str) -> pd.DatetimeIndex:
        """返回交易日期序列"""
        pass

    def get_price_df(self) -> pd.DataFrame:
        """返回完整价格数据 [symbol, date, close, amount]"""
        pass

    def get_fundamental_df(self) -> pd.DataFrame:
        """返回完整基本面数据（含财务字段 + industry + market_cap）"""
        pass

    def get_industry_pe_df(self) -> pd.DataFrame:
        """返回行业 PE 时序 [industry, date, pe]"""
        pass
```

**使用方式：**

```python
from backtest.engine import BacktestEngine

adapter = MyDataAdapter()
engine = BacktestEngine(data_adapter=adapter, initial_capital=10_000_000)
nav_df, trade_df = engine.run(start="2020-01-01", end="2025-12-31")
```

---

## 配置参数调整

所有策略参数集中在 `config/settings.py`，可根据需要调整：

### 关键调参建议

| 参数 | 默认值 | 影响 |
|------|--------|------|
| `BUY_PCT` | 0.20 | 越小持仓越集中（Alpha 越高，风险越大）|
| `HOLD_PCT` | 0.35 | 调仓频率：越小换手率越高 |
| `BUFFER_PCT` | 0.45 | 缓冲宽度：越大持仓越稳定 |
| `LOCK_DAYS` | 20 | 强制锁仓期：过长错过趋势，过短增加换手 |
| `STYLE_EXPOSURE_LIMIT` | 0.7 | 风格中性化：越小组合越偏离基准 |
| `VOL_POWER` | 0.8 | 权重分配：越大低波动股权重越高 |

---

## 性能指标

回测结束后，可通过 `backtest.metrics` 模块计算：

- 年化收益率
- 夏普比率
- 最大回撤
- 胜率
- 平均持仓天数
- 换手率

---

## 注意事项

1. **防前瞻**：所有数据切片严格 `<= current_date`，禁止使用未来数据
2. **资金闭环**：`BacktestPortfolio` 是唯一资金真相源，引擎不追踪资金
3. **月中风控**：仅止损 + 熔断，严禁运行选股引擎
4. **月末调仓**：唯一允许买入的时机
5. **参数鲁棒性**：上线前通过 `backtest/validation.py` 进行三维测试

---

## 许可证

本项目仅用于学术研究和教育目的。

---

## 联系方式

如有问题，请提交 Issue 或 Pull Request。
