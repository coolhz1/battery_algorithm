"""
评估指标模块
MAE、RMSE、MAPE、置信区间覆盖率
"""

import numpy as np
import pandas as pd
from typing import Dict, Optional, Tuple


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    计算平均绝对误差 (MAE)

    参数:
        y_true: 真实值数组
        y_pred: 预测值数组

    返回:
        MAE 值
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(y_true - y_pred)))


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    计算均方根误差 (RMSE)

    参数:
        y_true: 真实值数组
        y_pred: 预测值数组

    返回:
        RMSE 值
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mape(y_true: np.ndarray, y_pred: np.ndarray, eps: float = 1e-6) -> float:
    """
    计算平均绝对百分比误差 (MAPE)

    参数:
        y_true: 真实值数组
        y_pred: 预测值数组
        eps: 防止除零的小数

    返回:
        MAPE 值（百分比形式，如 5.0 表示 5%）
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.abs(y_true) > eps
    if mask.sum() == 0:
        return 0.0
    return float(np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100.0)


def coverage_rate(
    y_true: np.ndarray,
    y_lower: np.ndarray,
    y_upper: np.ndarray,
) -> float:
    """
    计算置信区间覆盖率

    参数:
        y_true: 真实值数组
        y_lower: 置信区间下界数组
        y_upper: 置信区间上界数组

    返回:
        覆盖率（0~1）
    """
    y_true = np.asarray(y_true, dtype=float)
    y_lower = np.asarray(y_lower, dtype=float)
    y_upper = np.asarray(y_upper, dtype=float)
    covered = ((y_true >= y_lower) & (y_true <= y_upper)).sum()
    return float(covered / len(y_true))


def evaluate_rul_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_lower: Optional[np.ndarray] = None,
    y_upper: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """
    综合评估 RUL 预测结果

    参数:
        y_true: 真实 RUL 数组
        y_pred: 预测 RUL 数组
        y_lower: 预测置信区间下界（可选）
        y_upper: 预测置信区间上界（可选）

    返回:
        评估指标字典
    """
    metrics = {
        "MAE": mae(y_true, y_pred),
        "RMSE": rmse(y_true, y_pred),
        "MAPE(%)": mape(y_true, y_pred),
    }

    if y_lower is not None and y_upper is not None:
        metrics["CoverageRate"] = coverage_rate(y_true, y_lower, y_upper)

    return metrics


def print_metrics(metrics: Dict[str, float], title: str = "评估结果") -> None:
    """
    打印评估指标

    参数:
        metrics: 评估指标字典
        title: 标题
    """
    print(f"\n{'='*40}")
    print(f"  {title}")
    print(f"{'='*40}")
    for k, v in metrics.items():
        print(f"  {k:20s}: {v:.4f}")
    print(f"{'='*40}\n")
