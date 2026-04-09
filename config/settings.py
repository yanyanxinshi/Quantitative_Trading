# Universe
MARKET_CAP_MIN = 100e8
VOL_MIN = 1e8
MISSING_TOLERANCE = 0.30

# Factor
SMOOTH_ALPHA = 0.7

# Ranking thresholds（分位数）
BUY_PCT = 0.20
HOLD_PCT = 0.35
BUFFER_PCT = 0.45
DECAY_LIMIT = 0.20
LOCK_DAYS = 20

# Macro
BREADTH_STRONG = 0.50
BREADTH_WEAK = 0.30
BREADTH_CONFIRM_DAYS = 3   # 必须用于施密特触发器
TOTAL_CAP_STRONG = 0.95
TOTAL_CAP_NEUTRAL = 0.85
TOTAL_CAP_WEAK = 0.65
SINGLE_CAP_STRONG = 0.10
SINGLE_CAP_NEUTRAL = 0.08
SINGLE_CAP_WEAK = 0.05

# Risk & Constraints
ATR_MULT = 2.5
ATR_PERIOD = 14            # 必须固定，禁止默认
LOSS_MAX = 0.08
DD_LVL1 = 0.12             # 回撤 12%
DD_LVL1_CUT = 0.30         # 削减 30% 仓位
DD_LVL2 = 0.15             # 回撤 15%
DD_LVL2_CUT = 0.20         # 叠加削减 20% 仓位

# Portfolio & Style
TARGET_HOLDINGS_MIN = 25
TARGET_HOLDINGS_MAX = 45
VOL_WINDOW = 60
VOL_POWER = 0.8            # 权重必须使用 1 / (vol^0.8)
IND_WEIGHT_BASE = 0.25     # 行业默认上限
IND_WEIGHT_RELAX = 0.35    # 行业低估值放宽上限
PE_BOTTOM_PCT = 0.30       # 行业低估值判定分位数
STYLE_EXPOSURE_LIMIT = 0.7 # 市值/波动率暴露 ±0.7σ
