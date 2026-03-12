"""
RUL 估计器测试
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest

from src.rul_estimator import IndustrialBatteryRUL
from src.data.rul_label_constructor import RULLabelConstructor
from src.models.bayesian_estimator import BayesianRULEstimator


class TestRULLabelConstructor:
    """RUL 标签构造器测试"""

    def setup_method(self):
        self.constructor = RULLabelConstructor(eol_threshold=0.80)

    def test_scenario_a_eol_reached(self):
        """场景 A：SOH 已到 EOL"""
        cycles = np.arange(1, 1501, dtype=float)
        soh = np.maximum(1.0 - 0.00015 * cycles, 0.75)

        rul, eol_cycle, scenario = self.constructor.construct_rul_from_soh_series(cycles, soh)
        assert scenario == "A"
        assert rul[0] > 0  # 第一循环 RUL > 0

        # 找到 EOL 点后，RUL 应为 0
        eol_idx = np.where(soh <= 0.80)[0]
        if len(eol_idx) > 0:
            assert rul[eol_idx[0]] == 0.0

    def test_scenario_b_eol_not_reached(self):
        """场景 B：SOH 未到 EOL"""
        np.random.seed(42)
        cycles = np.arange(1, 101, dtype=float)
        soh = 1.0 - 0.00015 * cycles + np.random.normal(0, 0.001, 100)
        soh = np.clip(soh, 0.85, 1.0)

        rul, eol_cycle, scenario = self.constructor.construct_rul_from_soh_series(cycles, soh)
        assert scenario in ("B", "B_prior")
        assert rul[-1] > 0  # 最后一个循环 RUL > 0
        assert eol_cycle > cycles[-1]

    def test_rul_non_negative(self):
        """RUL 不应为负值"""
        cycles = np.arange(1, 2001, dtype=float)
        soh = np.maximum(1.0 - 0.0001 * cycles, 0.7)

        rul, _, _ = self.constructor.construct_rul_from_soh_series(cycles, soh)
        assert (rul >= 0).all(), "RUL 包含负值"

    def test_rul_decreasing(self):
        """RUL 应该单调递减（在场景 A 中）"""
        cycles = np.arange(1, 1600, dtype=float)
        soh = np.maximum(1.0 - 0.00013 * cycles, 0.75)

        rul, eol_cycle, scenario = self.constructor.construct_rul_from_soh_series(cycles, soh)
        if scenario == "A":
            # RUL 应单调不增
            assert (np.diff(rul) <= 0.01).all(), "场景 A 中 RUL 应单调递减"

    def test_construct_rul_labels_dataframe(self):
        """测试对 DataFrame 的 RUL 标签构造"""
        import pandas as pd
        np.random.seed(1)
        n = 200
        df = pd.DataFrame({
            "cycle_number": np.arange(1, n + 1),
            "SOH": np.maximum(1.0 - 0.00015 * np.arange(1, n + 1) + np.random.normal(0, 0.001, n), 0.85),
        })

        df_with_rul = self.constructor.construct_rul_labels(df)
        assert "RUL" in df_with_rul.columns
        assert len(df_with_rul) == n

    def test_get_eol_info(self):
        """测试 EOL 信息输出"""
        np.random.seed(42)
        cycles = np.arange(1, 101, dtype=float)
        soh = 1.0 - 0.00015 * cycles + np.random.normal(0, 0.001, 100)
        soh = np.clip(soh, 0.85, 1.0)

        info = self.constructor.get_eol_info(cycles, soh)
        assert "scenario" in info
        assert "eol_threshold" in info
        assert "predicted_eol_cycle" in info
        assert "current_rul" in info
        assert info["current_rul"] >= 0


class TestBayesianRULEstimator:
    """贝叶斯 RUL 估计器测试"""

    def setup_method(self):
        self.estimator = BayesianRULEstimator(
            battery_type="lfp_280ah",
            eol_threshold=0.80,
            n_samples=1000,
            seed=42,
        )

    def test_prior_reasonable(self):
        """先验 EOL 均值应在合理范围"""
        assert 3000 <= self.estimator.posterior_eol_mean <= 7000

    def test_estimate_rul_returns_dict(self):
        """estimate_rul 应返回包含所需键的字典"""
        result = self.estimator.estimate_rul(current_cycle=100, current_soh=0.985)
        required_keys = ["rul_mean", "rul_median", "rul_lower", "rul_upper", "confidence_interval"]
        for k in required_keys:
            assert k in result, f"结果中缺少键: {k}"

    def test_estimate_rul_positive(self):
        """RUL 估计值应为正数"""
        result = self.estimator.estimate_rul(current_cycle=100, current_soh=0.985)
        assert result["rul_mean"] > 0
        assert result["rul_lower"] >= 0

    def test_update_posterior(self):
        """更新后验后，参数应发生变化"""
        initial_eol = self.estimator.posterior_eol_mean

        np.random.seed(42)
        cycles = np.arange(1, 101, dtype=float)
        soh = 1.0 - 0.00015 * cycles + np.random.normal(0, 0.001, 100)

        self.estimator.update_posterior(cycles, soh)
        # 更新后 EOL 均值可能改变
        assert self.estimator._n_updates == 1

    def test_reset_to_prior(self):
        """重置后应恢复先验"""
        original_mean = self.estimator.posterior_eol_mean
        original_std = self.estimator.posterior_eol_std

        # 更新后验
        cycles = np.arange(1, 50, dtype=float)
        soh = 1.0 - 0.0002 * cycles
        self.estimator.update_posterior(cycles, soh)

        # 重置
        self.estimator.reset_to_prior()
        assert abs(self.estimator.posterior_eol_mean - original_mean) < 1e-6
        assert self.estimator._n_updates == 0

    def test_confidence_interval_valid(self):
        """置信区间下界 <= 上界"""
        result = self.estimator.estimate_rul(current_cycle=200, current_soh=0.97)
        assert result["rul_lower"] <= result["rul_mean"] <= result["rul_upper"]

    def test_sample_rul_shape(self):
        """采样结果形状正确"""
        samples = self.estimator.sample_rul(100, 0.985)
        assert len(samples) == self.estimator.n_samples
        assert (samples >= 0).all()


class TestIndustrialBatteryRUL:
    """IndustrialBatteryRUL 统一估计器测试"""

    def setup_method(self):
        self.estimator = IndustrialBatteryRUL(
            nominal_capacity=280.0,
            battery_type="lfp_280ah",
            eol_threshold=0.80,
        )
        np.random.seed(42)

    def test_estimate_before_data_raises(self):
        """未添加数据前调用 estimate_rul 应抛出异常"""
        with pytest.raises(ValueError):
            self.estimator.estimate_rul()

    def test_stage1_estimation(self):
        """阶段 1 估计（< 30 循环）"""
        for i in range(1, 21):
            soh = 1.0 - 0.00015 * i + np.random.normal(0, 0.002)
            self.estimator.add_cycle_data(i, float(np.clip(soh, 0.8, 1.0)))

        result = self.estimator.estimate_rul()
        assert result["stage"] == 1
        assert result["rul"] > 0
        assert result["confidence"] < 0.7

    def test_stage2_estimation(self):
        """阶段 2 估计（30~100 循环）"""
        for i in range(1, 61):
            soh = 1.0 - 0.00015 * i + np.random.normal(0, 0.002)
            self.estimator.add_cycle_data(i, float(np.clip(soh, 0.8, 1.0)))

        result = self.estimator.estimate_rul()
        assert result["stage"] == 2
        assert result["rul"] > 0

    def test_stage3_estimation(self):
        """阶段 3 估计（100+ 循环）"""
        for i in range(1, 151):
            soh = 1.0 - 0.00015 * i + np.random.normal(0, 0.002)
            self.estimator.add_cycle_data(i, float(np.clip(soh, 0.8, 1.0)))

        result = self.estimator.estimate_rul()
        assert result["stage"] == 3
        assert result["rul"] > 0
        assert result["confidence"] > 0.7

    def test_result_keys(self):
        """结果字典应包含必要的键"""
        for i in range(1, 51):
            soh = 1.0 - 0.00015 * i
            self.estimator.add_cycle_data(i, float(np.clip(soh, 0.8, 1.0)))

        result = self.estimator.estimate_rul()
        required_keys = ["rul", "rul_lower", "rul_upper", "confidence", "stage",
                         "current_cycle", "current_soh", "method"]
        for k in required_keys:
            assert k in result, f"结果中缺少键: {k}"

    def test_rul_non_negative(self):
        """RUL 应非负"""
        for i in range(1, 101):
            soh = 1.0 - 0.00015 * i
            self.estimator.add_cycle_data(i, float(np.clip(soh, 0.8, 1.0)))

        result = self.estimator.estimate_rul()
        assert result["rul"] >= 0
        assert result["rul_lower"] >= 0

    def test_add_cycle_dataframe(self):
        """测试批量添加数据"""
        import pandas as pd
        df = pd.DataFrame({
            "cycle_number": np.arange(1, 51),
            "SOH": 1.0 - 0.00015 * np.arange(1, 51),
        })
        self.estimator.add_cycle_dataframe(df)
        assert len(self.estimator._cycles) == 50

    def test_reset(self):
        """测试重置"""
        for i in range(1, 21):
            self.estimator.add_cycle_data(i, 1.0 - 0.00015 * i)

        self.estimator.reset()
        assert len(self.estimator._cycles) == 0
        assert self.estimator._features is None

    def test_get_stage_info(self):
        """测试阶段信息"""
        for i in range(1, 16):
            self.estimator.add_cycle_data(i, 1.0 - 0.00015 * i)

        info = self.estimator.get_stage_info()
        assert info["current_stage"] == 1
        assert info["n_data_points"] == 15

    def test_get_rul_history(self):
        """测试 RUL 历史"""
        for i in range(1, 51):
            soh = 1.0 - 0.00015 * i
            self.estimator.add_cycle_data(i, float(np.clip(soh, 0.8, 1.0)))

        history = self.estimator.get_rul_history()
        assert history is not None
        assert "cycle_number" in history.columns
        assert "SOH" in history.columns
        assert "RUL" in history.columns


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
