"""
特征工程模块测试
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import pytest

from src.data.feature_engineering import BatteryFeatureEngineer


class TestBatteryFeatureEngineer:
    """BatteryFeatureEngineer 测试类"""

    def setup_method(self):
        """每个测试前初始化"""
        self.engineer = BatteryFeatureEngineer(nominal_capacity=280.0)

    def _make_cycle_ts(self, n_points: int = 100, cycle_number: int = 1, soh: float = 0.98) -> pd.DataFrame:
        """生成单循环时序数据"""
        t = np.linspace(0, 3600, n_points)
        return pd.DataFrame({
            "voltage": 3.2 + 0.3 * np.sin(np.linspace(0, np.pi, n_points)) + np.random.normal(0, 0.01, n_points),
            "current": np.where(t < 1800, 140.0, -140.0) + np.random.normal(0, 2, n_points),
            "temperature": 25.0 + 5.0 * np.abs(np.sin(np.linspace(0, np.pi, n_points))) + np.random.normal(0, 0.5, n_points),
            "SOC": np.clip(np.linspace(0.2, 1.0, n_points), 0, 1),
            "SOH": soh,
        })

    def test_extract_features_from_cycle_basic(self):
        """测试基本特征提取"""
        ts = self._make_cycle_ts()
        features = self.engineer.extract_features_from_cycle(ts, cycle_number=1)

        assert "cycle_number" in features
        assert features["cycle_number"] == 1
        assert "V_mean" in features
        assert "V_std" in features
        assert "V_range" in features
        assert "T_mean" in features
        assert "T_max" in features
        assert "C_rate_mean" in features
        assert "SOC_range" in features
        assert "SOH" in features

    def test_crate_normalization(self):
        """测试 C-rate 归一化"""
        ts = self._make_cycle_ts()
        features = self.engineer.extract_features_from_cycle(ts, cycle_number=1)

        # C-rate 应该约为 |140| / 280 = 0.5
        assert 0.3 < features["C_rate_mean"] < 0.7, \
            f"C-rate 应接近 0.5，实际 {features['C_rate_mean']}"

    def test_extract_features_from_cycle_summary(self):
        """测试从循环摘要 DataFrame 中提取衍生特征"""
        n = 50
        df = pd.DataFrame({
            "cycle_number": np.arange(1, n + 1),
            "SOH": 1.0 - 0.00015 * np.arange(1, n + 1) + np.random.normal(0, 0.002, n),
            "V_mean": 3.28 + np.random.normal(0, 0.01, n),
            "T_mean": 25.0 + np.random.normal(0, 1.0, n),
        })

        df_feat = self.engineer.extract_features_from_cycle_summary(df, soh_window=5)

        assert "dSOH" in df_feat.columns
        assert "dSOH_rate" in df_feat.columns
        assert len(df_feat) == n

    def test_fit_transform(self):
        """测试归一化"""
        n = 50
        df = pd.DataFrame({
            "cycle_number": np.arange(1, n + 1),
            "SOH": 1.0 - 0.00015 * np.arange(1, n + 1),
            "V_mean": 3.28 + np.random.normal(0, 0.05, n),
            "T_mean": 25.0 + np.random.normal(0, 2.0, n),
            "C_rate_mean": 0.5 + np.random.normal(0, 0.05, n),
        })

        df_normalized = self.engineer.fit_transform(df)

        # 归一化后特征列的均值应接近 0，标准差接近 1
        for col in ["V_mean", "T_mean", "C_rate_mean"]:
            assert abs(df_normalized[col].mean()) < 0.5, f"{col} 均值应接近 0"

    def test_create_sliding_window_features(self):
        """测试滑动窗口特征构造"""
        n = 100
        df = pd.DataFrame({
            "cycle_number": np.arange(1, n + 1),
            "SOH": 1.0 - 0.00015 * np.arange(1, n + 1),
            "V_mean": np.ones(n) * 3.28,
            "T_mean": np.ones(n) * 25.0,
            "RUL": np.maximum(4500 - np.arange(1, n + 1), 0).astype(float),
        })

        window = 10
        X, y = self.engineer.create_sliding_window_features(
            df, window_size=window, target_col="RUL", feature_cols=["V_mean", "T_mean", "SOH"]
        )

        # 期望样本数 = n - window
        assert len(X) == n - window
        assert X.shape == (n - window, window, 3)
        assert y.shape == (n - window,)

    def test_empty_dataframe(self):
        """测试空 DataFrame"""
        df = pd.DataFrame(columns=["cycle_number", "SOH"])
        df_feat = self.engineer.extract_features_from_cycle_summary(df)
        assert len(df_feat) == 0

    def test_insufficient_window_for_sliding(self):
        """测试数据不足以创建滑动窗口时返回空数组"""
        df = pd.DataFrame({
            "cycle_number": [1, 2, 3],
            "V_mean": [3.28, 3.27, 3.26],
            "RUL": [100.0, 99.0, 98.0],
        })
        X, y = self.engineer.create_sliding_window_features(
            df, window_size=10, target_col="RUL", feature_cols=["V_mean"]
        )
        assert len(X) == 0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
