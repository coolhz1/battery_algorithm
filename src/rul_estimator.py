"""
统一 RUL 估计器
三阶段自动切换策略：
  阶段 1 (<30 循环)：行业先验 + 有限数据线性外推
  阶段 2 (30~100 循环)：多模型曲线拟合 + AIC 加权集成
  阶段 3 (100+ 循环)：贝叶斯更新 + 可选 LSTM
"""

import logging
import os
from typing import Dict, List, Optional, Tuple, Any

import numpy as np
import pandas as pd

from .models.curve_fitting import MultiModelCurveFitter
from .models.bayesian_estimator import BayesianRULEstimator, INDUSTRY_PRIORS
from .data.rul_label_constructor import RULLabelConstructor

logger = logging.getLogger(__name__)


class IndustrialBatteryRUL:
    """
    工业级大容量电池 RUL 估计器
    三阶段自动切换策略，适应不同数据量阶段的估计精度
    """

    # 阶段分界
    STAGE1_MAX = 30
    STAGE2_MAX = 100

    def __init__(
        self,
        nominal_capacity: float = 280.0,
        battery_type: str = "lfp_280ah",
        eol_threshold: float = 0.80,
        use_lstm: bool = False,
        lstm_model_path: Optional[str] = None,
        n_bayesian_samples: int = 10000,
    ):
        """
        初始化 RUL 估计器

        参数:
            nominal_capacity: 电池额定容量（Ah）
            battery_type: 电池类型，用于选择先验
            eol_threshold: EOL SOH 阈值
            use_lstm: 是否在阶段 3 使用 LSTM 辅助预测
            lstm_model_path: LSTM 模型文件路径（use_lstm=True 时需要）
            n_bayesian_samples: 贝叶斯蒙特卡洛采样数量
        """
        self.nominal_capacity = nominal_capacity
        self.battery_type = battery_type
        self.eol_threshold = eol_threshold
        self.use_lstm = use_lstm
        self.lstm_model_path = lstm_model_path

        # 子模块
        self.curve_fitter = MultiModelCurveFitter(eol_threshold=eol_threshold)
        self.bayesian = BayesianRULEstimator(
            battery_type=battery_type,
            eol_threshold=eol_threshold,
            n_samples=n_bayesian_samples,
        )
        self.rul_constructor = RULLabelConstructor(eol_threshold=eol_threshold)

        # 数据存储
        self._cycles: List[int] = []
        self._soh: List[float] = []
        self._features: Optional[pd.DataFrame] = None

        # 可选 LSTM
        self._lstm_trainer = None
        if use_lstm and lstm_model_path and os.path.exists(lstm_model_path):
            self._load_lstm(lstm_model_path)

        # 先验参数（从行业先验中获取）
        prior = INDUSTRY_PRIORS.get(battery_type, INDUSTRY_PRIORS["lfp_280ah"])
        self._prior_eol_mean = prior["eol_cycle_mean"]
        self._prior_eol_std = prior["eol_cycle_std"]

    def add_cycle_data(
        self,
        cycle: int,
        soh: float,
        features: Optional[Dict[str, float]] = None,
    ) -> None:
        """
        增量添加循环数据

        参数:
            cycle: 循环编号
            soh: 当前循环的 SOH
            features: 可选的循环级特征字典
        """
        self._cycles.append(int(cycle))
        self._soh.append(float(soh))

        if features is not None:
            row = {"cycle_number": cycle, "SOH": soh}
            row.update(features)
            if self._features is None:
                self._features = pd.DataFrame([row])
            else:
                self._features = pd.concat(
                    [self._features, pd.DataFrame([row])], ignore_index=True
                )

    def add_cycle_dataframe(self, df: pd.DataFrame, cycle_col: str = "cycle_number", soh_col: str = "SOH") -> None:
        """
        批量添加循环数据（从 DataFrame）

        参数:
            df: 循环级 DataFrame
            cycle_col: 循环编号列名
            soh_col: SOH 列名
        """
        df = df.sort_values(cycle_col).reset_index(drop=True)
        for _, row in df.iterrows():
            self._cycles.append(int(row[cycle_col]))
            self._soh.append(float(row[soh_col]))

        if self._features is None:
            self._features = df.copy()
        else:
            self._features = pd.concat([self._features, df], ignore_index=True)

    def estimate_rul(self) -> Dict[str, Any]:
        """
        估计 RUL（自动选择估计阶段）

        返回:
            包含 RUL、置信度、置信区间的字典：
            {
                "rul": float,              # RUL 点估计（循环数）
                "rul_lower": float,        # RUL 置信区间下界
                "rul_upper": float,        # RUL 置信区间上界
                "confidence": float,       # 置信度（0~1）
                "stage": int,              # 当前阶段（1/2/3）
                "current_cycle": int,      # 当前循环编号
                "current_soh": float,      # 当前 SOH
                "method": str,             # 使用的估计方法
            }
        """
        if not self._cycles:
            raise ValueError("尚未添加任何循环数据，请先调用 add_cycle_data()")

        n_cycles = len(self._cycles)
        current_cycle = self._cycles[-1]
        current_soh = self._soh[-1]

        cycles_arr = np.array(self._cycles, dtype=float)
        soh_arr = np.array(self._soh, dtype=float)

        # 确定当前阶段
        stage = self._determine_stage(n_cycles)

        if stage == 1:
            result = self._estimate_stage1(cycles_arr, soh_arr, current_cycle, current_soh)
        elif stage == 2:
            result = self._estimate_stage2(cycles_arr, soh_arr, current_cycle, current_soh)
        else:
            result = self._estimate_stage3(cycles_arr, soh_arr, current_cycle, current_soh)

        result["stage"] = stage
        result["current_cycle"] = current_cycle
        result["current_soh"] = current_soh
        result["n_data_points"] = n_cycles

        logger.info(
            f"RUL 估计（阶段 {stage}）: RUL = {result['rul']:.1f} 循环, "
            f"置信区间 [{result['rul_lower']:.1f}, {result['rul_upper']:.1f}], "
            f"置信度 = {result['confidence']:.2f}"
        )

        return result

    def _determine_stage(self, n_cycles: int) -> int:
        """根据数据量确定当前阶段"""
        if n_cycles < self.STAGE1_MAX:
            return 1
        elif n_cycles < self.STAGE2_MAX:
            return 2
        else:
            return 3

    def _estimate_stage1(
        self,
        cycles: np.ndarray,
        soh: np.ndarray,
        current_cycle: int,
        current_soh: float,
    ) -> Dict[str, Any]:
        """
        阶段 1：行业先验 + 有限数据线性外推
        数据量 < 30 循环，主要依赖先验
        """
        # 先验 EOL
        prior_eol = self._prior_eol_mean
        prior_std = self._prior_eol_std

        # 如果有足够数据，线性外推修正先验
        if len(cycles) >= 5:
            slope, intercept = np.polyfit(cycles, soh, 1)
            if slope < 0:
                eol_linear = (self.eol_threshold - intercept) / slope
                if eol_linear > current_cycle:
                    # 用线性外推结果与先验加权平均（权重根据数据量调整）
                    data_weight = min(len(cycles) / self.STAGE1_MAX, 0.3)
                    prior_weight = 1.0 - data_weight
                    prior_eol = prior_weight * prior_eol + data_weight * eol_linear

        rul = max(prior_eol - current_cycle, 0.0)
        rul_lower = max(prior_eol - prior_std * 1.645 - current_cycle, 0.0)
        rul_upper = max(prior_eol + prior_std * 1.645 - current_cycle, 0.0)

        # 阶段 1 置信度较低
        confidence = 0.3 + 0.01 * len(cycles)

        return {
            "rul": float(rul),
            "rul_lower": float(rul_lower),
            "rul_upper": float(rul_upper),
            "confidence": float(min(confidence, 0.6)),
            "method": "industry_prior_with_linear",
            "eol_predicted": float(prior_eol),
        }

    def _estimate_stage2(
        self,
        cycles: np.ndarray,
        soh: np.ndarray,
        current_cycle: int,
        current_soh: float,
    ) -> Dict[str, Any]:
        """
        阶段 2：多模型曲线拟合 + AIC 加权集成
        数据量 30~100 循环
        """
        self.curve_fitter.fit(cycles, soh)
        eol_ensemble = self.curve_fitter.ensemble_eol_

        if eol_ensemble is None:
            # 曲线拟合失败，回退到阶段 1
            logger.warning("曲线拟合失败，回退到先验估计")
            result = self._estimate_stage1(cycles, soh, current_cycle, current_soh)
            result["method"] = "curve_fitting_fallback_to_prior"
            return result

        rul = max(eol_ensemble - current_cycle, 0.0)

        # 各模型 EOL 预测的不确定性
        eol_predictions = [
            v for v in self.curve_fitter.get_eol_predictions().values()
            if v is not None and v > current_cycle
        ]

        if len(eol_predictions) > 1:
            eol_std = float(np.std(eol_predictions))
            rul_lower = max(rul - 1.645 * eol_std, 0.0)
            rul_upper = rul + 1.645 * eol_std
        else:
            rul_lower = max(rul * 0.8, 0.0)
            rul_upper = rul * 1.2

        # 阶段 2 置信度中等
        confidence = 0.5 + 0.005 * len(cycles)

        return {
            "rul": float(rul),
            "rul_lower": float(rul_lower),
            "rul_upper": float(rul_upper),
            "confidence": float(min(confidence, 0.8)),
            "method": "multi_model_curve_fitting_aic_ensemble",
            "eol_predicted": float(eol_ensemble),
            "model_predictions": self.curve_fitter.get_eol_predictions(),
        }

    def _estimate_stage3(
        self,
        cycles: np.ndarray,
        soh: np.ndarray,
        current_cycle: int,
        current_soh: float,
    ) -> Dict[str, Any]:
        """
        阶段 3：贝叶斯更新 + 可选 LSTM
        数据量 100+ 循环
        """
        # 贝叶斯更新
        bayesian_result = self.bayesian.estimate_rul(
            current_cycle=current_cycle,
            current_soh=current_soh,
            cycles=cycles,
            soh=soh,
        )

        rul = bayesian_result["rul_mean"]
        rul_lower = bayesian_result["rul_lower"]
        rul_upper = bayesian_result["rul_upper"]
        method = "bayesian_mcmc"

        # 曲线拟合辅助
        self.curve_fitter.fit(cycles, soh)
        eol_curve = self.curve_fitter.ensemble_eol_

        if eol_curve is not None and eol_curve > current_cycle:
            rul_curve = eol_curve - current_cycle
            # 加权平均（贝叶斯 70%，曲线拟合 30%）
            rul = 0.7 * rul + 0.3 * rul_curve
            method = "bayesian_curve_ensemble"

        # 可选 LSTM 辅助（需要已训练的模型）
        if self.use_lstm and self._lstm_trainer is not None and self._features is not None:
            try:
                lstm_rul = self._predict_lstm_rul()
                if lstm_rul is not None and lstm_rul > 0:
                    rul = 0.6 * rul + 0.4 * lstm_rul
                    method = "bayesian_curve_lstm_ensemble"
            except Exception as e:
                logger.warning(f"LSTM 预测失败: {e}")

        # 阶段 3 置信度较高
        confidence = 0.7 + 0.001 * len(cycles)

        return {
            "rul": float(rul),
            "rul_lower": float(rul_lower),
            "rul_upper": float(rul_upper),
            "confidence": float(min(confidence, 0.95)),
            "method": method,
            "eol_predicted": float(current_cycle + rul),
            "bayesian_eol_mean": float(bayesian_result["posterior_eol_mean"]),
        }

    def _predict_lstm_rul(self) -> Optional[float]:
        """用 LSTM 模型预测 RUL"""
        from .data.feature_engineering import BatteryFeatureEngineer

        if self._features is None or len(self._features) < 30:
            return None

        engineer = BatteryFeatureEngineer(nominal_capacity=self.nominal_capacity)
        feature_cols = [
            c for c in self._features.columns
            if c not in ["cycle_number", "SOH", "RUL", "dSOH", "dSOH_rate"]
            and self._features[c].dtype in [float, int]
        ]

        if len(feature_cols) == 0:
            return None

        X = self._features[feature_cols].fillna(0.0).values
        window = min(30, len(X) - 1)
        X_window = X[-(window + 1) : -1].reshape(1, window, -1).astype(np.float32)

        prediction = self._lstm_trainer.predict(X_window)
        return float(prediction[0]) if len(prediction) > 0 else None

    def _load_lstm(self, model_path: str) -> None:
        """加载 LSTM 模型"""
        try:
            from .models.lstm_model import BatteryRULModel, LSTMTrainer
            checkpoint = __import__("torch").load(model_path, map_location="cpu")
            config = checkpoint.get("model_config", {})
            model = BatteryRULModel(**config)
            trainer = LSTMTrainer(model)
            trainer.load_model(model_path)
            self._lstm_trainer = trainer
            logger.info(f"LSTM 模型已加载: {model_path}")
        except Exception as e:
            logger.warning(f"LSTM 模型加载失败: {e}")

    def get_rul_history(self) -> Optional[pd.DataFrame]:
        """
        获取所有循环的 RUL 历史标签（用于回溯分析）

        返回:
            包含 cycle_number、SOH、RUL 的 DataFrame
        """
        if not self._cycles:
            return None

        cycles = np.array(self._cycles)
        soh = np.array(self._soh)

        rul, eol, scenario = self.rul_constructor.construct_rul_from_soh_series(cycles, soh)

        return pd.DataFrame({
            "cycle_number": cycles,
            "SOH": soh,
            "RUL": rul,
        })

    def reset(self) -> None:
        """清空所有数据，重新开始"""
        self._cycles = []
        self._soh = []
        self._features = None
        self.bayesian.reset_to_prior()
        logger.info("RUL 估计器已重置")

    def get_stage_info(self) -> Dict[str, Any]:
        """获取当前阶段信息"""
        n = len(self._cycles)
        stage = self._determine_stage(n)
        return {
            "current_stage": stage,
            "n_data_points": n,
            "stage1_threshold": self.STAGE1_MAX,
            "stage2_threshold": self.STAGE2_MAX,
            "progress_to_next_stage": (
                min(n / self.STAGE1_MAX, 1.0) if stage == 1
                else min((n - self.STAGE1_MAX) / (self.STAGE2_MAX - self.STAGE1_MAX), 1.0) if stage == 2
                else 1.0
            ),
        }
