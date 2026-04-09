"""DQVR 3.5 回测模块包初始化。"""

from .data_adapter import AbstractDataAdapter, SyntheticDataAdapter
from .engine import BacktestEngine
from .metrics import compute_performance_metrics, print_metrics
from .validation import (
    RegimeAnalyzer,
    SensitivityAnalyzer,
    WalkForwardAnalyzer,
    run_full_validation,
)

__all__ = [
    "AbstractDataAdapter",
    "SyntheticDataAdapter",
    "BacktestEngine",
    "compute_performance_metrics",
    "print_metrics",
    "SensitivityAnalyzer",
    "WalkForwardAnalyzer",
    "RegimeAnalyzer",
    "run_full_validation",
]
