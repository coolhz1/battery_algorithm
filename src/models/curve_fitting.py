"""
多模型曲线拟合模块
实现线性、平方根、指数、幂律四种 SOH 衰退模型
使用 AIC 进行模型选择和加权集成
"""

import logging
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

logger = logging.getLogger(__name__)


def _aic(n: int, k: int, rss: float) -> float:
    """
    计算 AIC（Akaike Information Criterion）

    参数:
        n: 样本数
        k: 模型参数数量
        rss: 残差平方和

    返回:
        AIC 值
    """
    if rss <= 0 or n <= k:
        return np.inf
    sigma2 = rss / n
    return n * np.log(sigma2) + 2 * k


class MultiModelCurveFitter:
    """
    多模型 SOH 衰退曲线拟合器
    支持线性、平方根、指数、幂律四种模型
    使用 AIC 加权集成输出 EOL 预测
    """

    def __init__(
        self,
        eol_threshold: float = 0.80,
        max_extrapolation_factor: float = 3.0,
    ):
        """
        初始化曲线拟合器

        参数:
            eol_threshold: EOL SOH 阈值
            max_extrapolation_factor: 最大外推倍数
        """
        self.eol_threshold = eol_threshold
        self.max_extrapolation_factor = max_extrapolation_factor

        # 拟合结果存储
        self.fit_results_: Dict[str, Dict[str, Any]] = {}
        self.ensemble_eol_: Optional[float] = None
        self.model_weights_: Dict[str, float] = {}
        self._is_fitted = False

    # ------------------------------------------------------------------ #
    #                         单模型定义                                   #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _linear(n: np.ndarray, a: float, b: float) -> np.ndarray:
        """线性模型：SOH(n) = a*n + b"""
        return a * n + b

    @staticmethod
    def _sqrt(n: np.ndarray, a: float, b: float) -> np.ndarray:
        """平方根模型（SEI 生长机理）：SOH(n) = a*sqrt(n) + b"""
        return a * np.sqrt(np.maximum(n, 0)) + b

    @staticmethod
    def _exponential(n: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
        """指数模型：SOH(n) = a*exp(b*n) + c"""
        return a * np.exp(b * n) + c

    @staticmethod
    def _power(n: np.ndarray, a: float, b: float, c: float) -> np.ndarray:
        """幂律模型：SOH(n) = a*n^b + c"""
        return a * np.power(np.maximum(n, 1e-10), b) + c

    # ------------------------------------------------------------------ #
    #                         拟合接口                                     #
    # ------------------------------------------------------------------ #

    def fit(self, cycles: np.ndarray, soh: np.ndarray) -> "MultiModelCurveFitter":
        """
        拟合所有模型

        参数:
            cycles: 循环编号数组
            soh: SOH 数组

        返回:
            self
        """
        cycles = np.asarray(cycles, dtype=float)
        soh = np.asarray(soh, dtype=float)

        if len(cycles) < 3:
            logger.warning("数据点不足（<3），无法拟合")
            return self

        max_cycle = float(cycles[-1])
        max_eol = max_cycle * self.max_extrapolation_factor

        self.fit_results_ = {}

        # ---- 线性模型 ----
        self._fit_linear(cycles, soh, max_cycle, max_eol)

        # ---- 平方根模型 ----
        self._fit_sqrt(cycles, soh, max_cycle, max_eol)

        # ---- 指数模型 ----
        self._fit_exponential(cycles, soh, max_cycle, max_eol)

        # ---- 幂律模型 ----
        self._fit_power(cycles, soh, max_cycle, max_eol)

        # ---- AIC 加权集成 ----
        self._compute_aic_weights()

        self._is_fitted = True
        return self

    def _fit_linear(
        self,
        cycles: np.ndarray,
        soh: np.ndarray,
        max_cycle: float,
        max_eol: float,
    ) -> None:
        """拟合线性模型"""
        try:
            p, cov = np.polyfit(cycles, soh, 1, cov=True)
            a, b = p
            soh_pred = self._linear(cycles, a, b)
            rss = float(np.sum((soh - soh_pred) ** 2))
            aic = _aic(len(cycles), 2, rss)

            # 预测 EOL
            eol = None
            if a < 0:
                eol_val = (self.eol_threshold - b) / a
                if max_cycle < eol_val <= max_eol:
                    eol = float(eol_val)

            self.fit_results_["linear"] = {
                "params": [float(a), float(b)],
                "aic": aic,
                "rss": rss,
                "r2": self._r_squared(soh, soh_pred),
                "eol": eol,
                "model_fn": self._linear,
            }
        except Exception as e:
            logger.debug(f"线性模型拟合失败: {e}")

    def _fit_sqrt(
        self,
        cycles: np.ndarray,
        soh: np.ndarray,
        max_cycle: float,
        max_eol: float,
    ) -> None:
        """拟合平方根模型"""
        try:
            popt, _ = curve_fit(
                self._sqrt, cycles, soh, p0=[-0.001, 1.0], maxfev=3000
            )
            a, b = popt
            soh_pred = self._sqrt(cycles, a, b)
            rss = float(np.sum((soh - soh_pred) ** 2))
            aic = _aic(len(cycles), 2, rss)

            eol = None
            if a < 0:
                val = (self.eol_threshold - b) / a
                if val > 0:
                    eol_val = val ** 2
                    if max_cycle < eol_val <= max_eol:
                        eol = float(eol_val)

            self.fit_results_["sqrt"] = {
                "params": [float(p) for p in popt],
                "aic": aic,
                "rss": rss,
                "r2": self._r_squared(soh, soh_pred),
                "eol": eol,
                "model_fn": self._sqrt,
            }
        except Exception as e:
            logger.debug(f"平方根模型拟合失败: {e}")

    def _fit_exponential(
        self,
        cycles: np.ndarray,
        soh: np.ndarray,
        max_cycle: float,
        max_eol: float,
    ) -> None:
        """拟合指数模型"""
        try:
            popt, _ = curve_fit(
                self._exponential,
                cycles,
                soh,
                p0=[0.1, -0.0001, 0.9],
                maxfev=5000,
                bounds=([-np.inf, -1.0, 0.0], [np.inf, 0.0, np.inf]),
            )
            soh_pred = self._exponential(cycles, *popt)
            rss = float(np.sum((soh - soh_pred) ** 2))
            aic = _aic(len(cycles), 3, rss)

            # 数值求解 EOL
            eol = self._find_eol_numerical(
                lambda n: self._exponential(n, *popt),
                max_cycle,
                max_eol,
            )

            self.fit_results_["exponential"] = {
                "params": [float(p) for p in popt],
                "aic": aic,
                "rss": rss,
                "r2": self._r_squared(soh, soh_pred),
                "eol": eol,
                "model_fn": lambda n, params=popt: self._exponential(n, *params),
            }
        except Exception as e:
            logger.debug(f"指数模型拟合失败: {e}")

    def _fit_power(
        self,
        cycles: np.ndarray,
        soh: np.ndarray,
        max_cycle: float,
        max_eol: float,
    ) -> None:
        """拟合幂律模型"""
        try:
            popt, _ = curve_fit(
                self._power,
                cycles,
                soh,
                p0=[-0.001, 0.5, 1.0],
                maxfev=5000,
                bounds=([-np.inf, 0.0, 0.0], [0.0, 1.0, np.inf]),
            )
            soh_pred = self._power(cycles, *popt)
            rss = float(np.sum((soh - soh_pred) ** 2))
            aic = _aic(len(cycles), 3, rss)

            eol = self._find_eol_numerical(
                lambda n: self._power(n, *popt),
                max_cycle,
                max_eol,
            )

            self.fit_results_["power"] = {
                "params": [float(p) for p in popt],
                "aic": aic,
                "rss": rss,
                "r2": self._r_squared(soh, soh_pred),
                "eol": eol,
                "model_fn": lambda n, params=popt: self._power(n, *params),
            }
        except Exception as e:
            logger.debug(f"幂律模型拟合失败: {e}")

    def _find_eol_numerical(
        self,
        model_fn,
        max_cycle: float,
        max_eol: float,
        n_points: int = 10000,
    ) -> Optional[float]:
        """数值方法求解 EOL"""
        n_test = np.linspace(max_cycle, max_eol, n_points)
        soh_test = model_fn(n_test)
        cross_idx = np.where(soh_test <= self.eol_threshold)[0]
        if len(cross_idx) > 0:
            return float(n_test[cross_idx[0]])
        return None

    def _compute_aic_weights(self) -> None:
        """基于 AIC 计算模型权重"""
        valid_models = {
            k: v for k, v in self.fit_results_.items()
            if v.get("eol") is not None and np.isfinite(v["aic"])
        }

        if not valid_models:
            self.model_weights_ = {}
            self.ensemble_eol_ = None
            return

        # AIC 权重：exp(-0.5 * delta_AIC) 归一化
        aic_values = np.array([v["aic"] for v in valid_models.values()])
        delta_aic = aic_values - aic_values.min()
        raw_weights = np.exp(-0.5 * delta_aic)
        weights = raw_weights / raw_weights.sum()

        model_names = list(valid_models.keys())
        self.model_weights_ = dict(zip(model_names, weights.tolist()))

        # 加权集成 EOL
        eol_values = np.array([valid_models[k]["eol"] for k in model_names])
        self.ensemble_eol_ = float(np.dot(weights, eol_values))

        logger.info(f"AIC 加权集成 EOL = {self.ensemble_eol_:.1f}，模型权重: {self.model_weights_}")

    def predict_soh(self, cycles: np.ndarray) -> Dict[str, np.ndarray]:
        """
        用各模型预测 SOH 曲线

        参数:
            cycles: 预测的循环编号数组

        返回:
            {模型名: SOH 预测数组}
        """
        if not self._is_fitted:
            raise RuntimeError("请先调用 fit() 方法拟合模型")

        predictions = {}
        for name, result in self.fit_results_.items():
            if "model_fn" in result:
                try:
                    predictions[name] = result["model_fn"](np.asarray(cycles, dtype=float))
                except Exception:
                    pass

        # 集成预测
        if self.model_weights_ and len(self.model_weights_) > 0:
            ensemble = np.zeros(len(cycles))
            total_w = 0.0
            for name, w in self.model_weights_.items():
                if name in predictions:
                    ensemble += w * predictions[name]
                    total_w += w
            if total_w > 0:
                predictions["ensemble"] = ensemble / total_w

        return predictions

    def get_eol_predictions(self) -> Dict[str, Optional[float]]:
        """
        获取各模型和集成的 EOL 预测

        返回:
            {模型名: EOL 循环数}
        """
        if not self._is_fitted:
            return {}

        result = {k: v.get("eol") for k, v in self.fit_results_.items()}
        result["ensemble"] = self.ensemble_eol_
        return result

    def get_summary(self) -> pd.DataFrame:
        """
        获取各模型拟合摘要

        返回:
            包含 AIC、R²、EOL 预测的 DataFrame
        """
        if not self._is_fitted:
            return pd.DataFrame()

        rows = []
        for name, result in self.fit_results_.items():
            rows.append(
                {
                    "模型": name,
                    "AIC": result.get("aic", np.nan),
                    "R²": result.get("r2", np.nan),
                    "预测EOL循环": result.get("eol"),
                    "AIC权重": self.model_weights_.get(name, 0.0),
                }
            )

        if self.ensemble_eol_ is not None:
            rows.append(
                {
                    "模型": "ensemble",
                    "AIC": np.nan,
                    "R²": np.nan,
                    "预测EOL循环": self.ensemble_eol_,
                    "AIC权重": 1.0,
                }
            )

        return pd.DataFrame(rows)

    @staticmethod
    def _r_squared(y_true: np.ndarray, y_pred: np.ndarray) -> float:
        """计算 R² 决定系数"""
        ss_res = np.sum((y_true - y_pred) ** 2)
        ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
        if ss_tot == 0:
            return 1.0
        return float(1.0 - ss_res / ss_tot)
