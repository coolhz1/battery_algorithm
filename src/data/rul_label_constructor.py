"""
RUL 标签构造模块
从 SOH 历史数据中自动构造 RUL 标签

场景 A：电池已到 EOL（SOH <= eol_threshold） → 直接 RUL = EOL_cycle - current_cycle
场景 B：电池未到 EOL → 多模型拟合外推 EOL → 再反推 RUL
"""

import logging
from typing import Optional, Dict, Any, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.stats import pearsonr

logger = logging.getLogger(__name__)


class RULLabelConstructor:
    """
    RUL 标签构造器
    从 SOH 历史序列自动构造 RUL 标签（适合监督学习）
    """

    def __init__(
        self,
        eol_threshold: float = 0.80,
        max_extrapolation_factor: float = 5.0,
        min_cycles_for_fit: int = 5,
    ):
        """
        初始化 RUL 标签构造器

        参数:
            eol_threshold: EOL（End of Life）SOH 阈值，默认 0.80（IEC 62660-1 标准）
            max_extrapolation_factor: 最大外推倍数（相对于当前最大循环数），防止过度外推
            min_cycles_for_fit: 触发模型拟合所需的最少循环数
        """
        self.eol_threshold = eol_threshold
        self.max_extrapolation_factor = max_extrapolation_factor
        self.min_cycles_for_fit = min_cycles_for_fit

    def construct_rul_labels(
        self,
        df: pd.DataFrame,
        cycle_col: str = "cycle_number",
        soh_col: str = "SOH",
    ) -> pd.DataFrame:
        """
        为循环级 DataFrame 构造 RUL 标签

        参数:
            df: 循环级 DataFrame（含 cycle_number 和 SOH 列）
            cycle_col: 循环编号列名
            soh_col: SOH 列名

        返回:
            增加 'RUL' 列的 DataFrame
        """
        df = df.copy().sort_values(cycle_col).reset_index(drop=True)

        if soh_col not in df.columns:
            raise KeyError(f"找不到 SOH 列: {soh_col}")

        cycles = df[cycle_col].values
        soh = df[soh_col].values

        # 检查是否已到 EOL
        eol_mask = soh <= self.eol_threshold
        if eol_mask.any():
            # 场景 A：找到第一个 EOL 循环
            eol_cycle = cycles[eol_mask][0]
            logger.info(f"场景 A：电池已到 EOL，EOL 循环 = {eol_cycle}")
            rul = np.maximum(eol_cycle - cycles, 0).astype(float)
        else:
            # 场景 B：需要外推 EOL
            logger.info("场景 B：电池未到 EOL，通过曲线拟合外推 EOL")
            eol_cycle_predicted = self._predict_eol(cycles, soh)

            if eol_cycle_predicted is not None:
                rul = np.maximum(eol_cycle_predicted - cycles, 0).astype(float)
                logger.info(f"预测 EOL 循环 = {eol_cycle_predicted:.1f}")
            else:
                # 无法外推，使用基于先验的估计
                logger.warning("无法可靠地外推 EOL，使用先验估计（4500 循环）")
                assumed_eol = max(cycles[-1] * self.max_extrapolation_factor, 4500.0)
                rul = np.maximum(assumed_eol - cycles, 0).astype(float)

        df["RUL"] = rul
        return df

    def construct_rul_from_soh_series(
        self,
        cycles: np.ndarray,
        soh: np.ndarray,
    ) -> Tuple[np.ndarray, float, str]:
        """
        从 SOH 序列直接构造 RUL 数组

        参数:
            cycles: 循环编号数组
            soh: SOH 数组

        返回:
            (RUL 数组, 预测的 EOL 循环数, 使用的场景)
        """
        eol_mask = soh <= self.eol_threshold
        if eol_mask.any():
            eol_cycle = float(cycles[eol_mask][0])
            rul = np.maximum(eol_cycle - cycles, 0).astype(float)
            return rul, eol_cycle, "A"
        else:
            eol_cycle_predicted = self._predict_eol(cycles, soh)
            if eol_cycle_predicted is not None:
                rul = np.maximum(eol_cycle_predicted - cycles, 0).astype(float)
                return rul, eol_cycle_predicted, "B"
            else:
                assumed_eol = max(float(cycles[-1]) * self.max_extrapolation_factor, 4500.0)
                rul = np.maximum(assumed_eol - cycles, 0).astype(float)
                return rul, assumed_eol, "B_prior"

    def _predict_eol(
        self,
        cycles: np.ndarray,
        soh: np.ndarray,
    ) -> Optional[float]:
        """
        使用多模型拟合预测 EOL 循环数

        参数:
            cycles: 循环编号数组
            soh: SOH 数组

        返回:
            预测的 EOL 循环数，若无法预测则返回 None
        """
        if len(cycles) < self.min_cycles_for_fit:
            return None

        max_cycle = float(cycles[-1])
        max_eol = max_cycle * self.max_extrapolation_factor

        predictions = []
        weights = []

        # ---- 模型 1：线性 ----
        try:
            p = np.polyfit(cycles, soh, 1)
            if p[0] < 0:  # 衰减方向正确
                eol_linear = (self.eol_threshold - p[1]) / p[0]
                if max_cycle < eol_linear <= max_eol:
                    # 计算拟合质量（R²）
                    soh_pred = np.polyval(p, cycles)
                    r2 = self._r_squared(soh, soh_pred)
                    if r2 > 0:
                        predictions.append(eol_linear)
                        weights.append(r2)
        except Exception:
            pass

        # ---- 模型 2：平方根（SEI 生长机理）----
        try:
            def sqrt_model(n, a, b):
                return a * np.sqrt(n) + b

            popt, _ = curve_fit(
                sqrt_model, cycles, soh, p0=[-0.001, 1.0], maxfev=2000
            )
            if popt[0] < 0:
                # 求解 a*sqrt(n) + b = eol_threshold
                val = (self.eol_threshold - popt[1]) / popt[0]
                if val > 0:
                    eol_sqrt = val ** 2
                    if max_cycle < eol_sqrt <= max_eol:
                        soh_pred = sqrt_model(cycles, *popt)
                        r2 = self._r_squared(soh, soh_pred)
                        if r2 > 0:
                            predictions.append(eol_sqrt)
                            weights.append(r2)
        except Exception:
            pass

        # ---- 模型 3：指数 ----
        try:
            def exp_model(n, a, b, c):
                return a * np.exp(b * n) + c

            popt, _ = curve_fit(
                exp_model,
                cycles,
                soh,
                p0=[0.1, -0.0001, 0.9],
                maxfev=5000,
                bounds=([-np.inf, -1.0, 0.0], [np.inf, 0.0, np.inf]),
            )
            # 数值求解 EOL
            n_test = np.linspace(max_cycle, max_eol, 10000)
            soh_test = exp_model(n_test, *popt)
            cross_idx = np.where(soh_test <= self.eol_threshold)[0]
            if len(cross_idx) > 0:
                eol_exp = float(n_test[cross_idx[0]])
                if max_cycle < eol_exp <= max_eol:
                    soh_pred = exp_model(cycles, *popt)
                    r2 = self._r_squared(soh, soh_pred)
                    if r2 > 0:
                        predictions.append(eol_exp)
                        weights.append(r2)
        except Exception:
            pass

        # ---- 模型 4：幂律 ----
        try:
            def power_model(n, a, b, c):
                return a * np.power(np.maximum(n, 1e-10), b) + c

            popt, _ = curve_fit(
                power_model,
                cycles,
                soh,
                p0=[-0.001, 0.5, 1.0],
                maxfev=5000,
                bounds=([-np.inf, 0.0, 0.0], [0.0, 1.0, np.inf]),
            )
            n_test = np.linspace(max_cycle, max_eol, 10000)
            soh_test = power_model(n_test, *popt)
            cross_idx = np.where(soh_test <= self.eol_threshold)[0]
            if len(cross_idx) > 0:
                eol_power = float(n_test[cross_idx[0]])
                if max_cycle < eol_power <= max_eol:
                    soh_pred = power_model(cycles, *popt)
                    r2 = self._r_squared(soh, soh_pred)
                    if r2 > 0:
                        predictions.append(eol_power)
                        weights.append(r2)
        except Exception:
            pass

        if not predictions:
            return None

        # AIC 加权平均（此处用 R² 作为权重代理）
        weights_arr = np.array(weights)
        weights_arr = weights_arr / weights_arr.sum()
        eol_weighted = float(np.dot(weights_arr, predictions))
        return eol_weighted

    @staticmethod
    def _r_squared(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """计算 R² 决定系数"""
        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
        if ss_tot == 0:
            return 0.0
        return float(1.0 - ss_res / ss_tot)

    def get_eol_info(
        self,
        cycles: np.ndarray,
        soh: np.ndarray,
    ) -> Dict[str, Any]:
        """
        获取 EOL 预测详细信息

        参数:
            cycles: 循环编号数组
            soh: SOH 数组

        返回:
            包含 EOL 预测信息的字典
        """
        rul, eol_cycle, scenario = self.construct_rul_from_soh_series(cycles, soh)

        current_cycle = int(cycles[-1])
        current_soh = float(soh[-1])
        current_rul = float(rul[-1])

        return {
            "scenario": scenario,
            "eol_threshold": self.eol_threshold,
            "predicted_eol_cycle": float(eol_cycle),
            "current_cycle": current_cycle,
            "current_soh": current_soh,
            "current_rul": current_rul,
            "is_eol_reached": bool(current_soh <= self.eol_threshold),
        }
