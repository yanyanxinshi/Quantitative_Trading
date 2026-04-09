"""横截面鲁棒数学工具。"""

from __future__ import annotations

import numpy as np
import pandas as pd


def winsorize_by_group(
    df: pd.DataFrame,
    group_col: str,
    value_col: str,
) -> pd.Series:
    """
    在每个分组内做 2%/98% 分位缩尾。

    参数
    ----------
    df : pd.DataFrame
        输入数据，必须包含分组列和值列。
    group_col : str
        分组字段名。
    value_col : str
        需要缩尾的字段名。

    返回
    -------
    pd.Series
        与原索引对齐的缩尾后序列。
    """
    _validate_columns(df=df, required_cols=[group_col, value_col])

    grouped = df.groupby(group_col, observed=False)[value_col]
    lower = grouped.transform(lambda s: s.quantile(0.02))
    upper = grouped.transform(lambda s: s.quantile(0.98))

    values = df[value_col]
    winsorized = values.where(values >= lower, lower).where(values <= upper, upper)
    return winsorized


def robust_zscore_by_group(
    df: pd.DataFrame,
    group_col: str,
    value_col: str,
) -> pd.Series:
    """
    在每个分组内计算鲁棒 Z 分数。

    公式：Z = (x - median) / MAD
    其中：MAD = median(|x - median|)

    当 MAD = 0 时，返回 0，避免 NaN 或 inf。
    """
    _validate_columns(df=df, required_cols=[group_col, value_col])

    grouped = df.groupby(group_col, observed=False)[value_col]
    med = grouped.transform("median")
    abs_dev = (df[value_col] - med).abs()
    mad = abs_dev.groupby(df[group_col], observed=False).transform("median")

    numerator = df[value_col] - med
    zscore = pd.Series(np.zeros(len(df), dtype=float), index=df.index)

    valid = mad != 0
    zscore.loc[valid] = (numerator.loc[valid] / mad.loc[valid]).astype(float)
    zscore.loc[~valid] = 0.0
    return zscore


def _validate_columns(df: pd.DataFrame, required_cols: list[str]) -> None:
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise KeyError(f"缺少必要列: {missing}")
