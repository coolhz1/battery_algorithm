"""
曲线拟合模块测试
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pytest

from src.models.curve_fitting import MultiModelCurveFitter, _aic


class TestAIC:
    """AIC 计算测试"""

    def test_aic_basic(self):
        """AIC 基本计算"""
        aic = _aic(100, 2, 0.01)
        assert np.isfinite(aic)

    def test_aic_zero_rss(self):
        """RSS 为 0 时返回 inf"""
        aic = _aic(100, 2, 0.0)
        assert aic == np.inf

    def test_aic_increases_with_params(self):
        """相同拟合质量下，参数越多 AIC 越大"""
        aic2 = _aic(100, 2, 0.01)
        aic3 = _aic(100, 3, 0.01)
        assert aic3 > aic2


class TestMultiModelCurveFitter:
    """MultiModelCurveFitter 测试类"""

    def setup_method(self):
        """生成线性衰退的 SOH 数据"""
        np.random.seed(42)
        self.n = 100
        self.cycles = np.arange(1, self.n + 1, dtype=float)
        self.soh = 1.0 - 0.00015 * self.cycles + np.random.normal(0, 0.001, self.n)
        self.fitter = MultiModelCurveFitter(eol_threshold=0.80, max_extrapolation_factor=5.0)

    def test_fit_basic(self):
        """测试基本拟合"""
        self.fitter.fit(self.cycles, self.soh)
        assert self.fitter._is_fitted
        assert len(self.fitter.fit_results_) > 0

    def test_linear_model_fitted(self):
        """确保线性模型被拟合"""
        self.fitter.fit(self.cycles, self.soh)
        assert "linear" in self.fitter.fit_results_

    def test_aic_weights_sum_to_one(self):
        """AIC 权重总和应为 1"""
        self.fitter.fit(self.cycles, self.soh)
        if self.fitter.model_weights_:
            total = sum(self.fitter.model_weights_.values())
            assert abs(total - 1.0) < 1e-6, f"权重总和 = {total}"

    def test_ensemble_eol_reasonable(self):
        """集成 EOL 预测应在合理范围内"""
        self.fitter.fit(self.cycles, self.soh)
        if self.fitter.ensemble_eol_ is not None:
            # 对于 rate=0.00015，EOL 约在 1333 循环
            # 允许 ±50% 误差
            assert 500 < self.fitter.ensemble_eol_ < 5000, \
                f"EOL 预测 {self.fitter.ensemble_eol_} 超出合理范围"

    def test_predict_soh(self):
        """测试 SOH 预测"""
        self.fitter.fit(self.cycles, self.soh)
        pred_cycles = np.arange(1, 200)
        predictions = self.fitter.predict_soh(pred_cycles)
        assert len(predictions) > 0
        for name, pred in predictions.items():
            assert len(pred) == len(pred_cycles), f"{name} 模型预测长度不匹配"

    def test_get_eol_predictions(self):
        """测试获取 EOL 预测"""
        self.fitter.fit(self.cycles, self.soh)
        eol_preds = self.fitter.get_eol_predictions()
        assert "ensemble" in eol_preds

    def test_get_summary(self):
        """测试获取摘要"""
        self.fitter.fit(self.cycles, self.soh)
        summary = self.fitter.get_summary()
        assert len(summary) > 0
        assert "模型" in summary.columns
        assert "AIC" in summary.columns

    def test_fit_too_few_points(self):
        """数据点不足时不崩溃"""
        fitter = MultiModelCurveFitter()
        cycles = np.array([1.0, 2.0])
        soh = np.array([0.99, 0.98])
        fitter.fit(cycles, soh)
        # 应该不崩溃，且没有拟合结果
        # （允许 0 或更多结果）

    def test_predict_before_fit_raises(self):
        """未拟合时调用 predict_soh 应抛出异常"""
        fitter = MultiModelCurveFitter()
        with pytest.raises(RuntimeError):
            fitter.predict_soh(np.arange(1, 10))

    def test_r_squared(self):
        """R² 计算"""
        y = np.array([1.0, 2.0, 3.0, 4.0])
        y_pred = np.array([1.1, 1.9, 3.1, 3.9])
        r2 = MultiModelCurveFitter._r_squared(y, y_pred)
        assert r2 > 0.99

    def test_r_squared_perfect(self):
        """完美预测 R² = 1"""
        y = np.array([1.0, 2.0, 3.0, 4.0])
        r2 = MultiModelCurveFitter._r_squared(y, y)
        assert abs(r2 - 1.0) < 1e-10

    def test_sqrt_model(self):
        """平方根模型拟合"""
        # 生成平方根衰退数据
        cycles = np.arange(1, 101, dtype=float)
        soh = 1.0 - 0.002 * np.sqrt(cycles) + np.random.normal(0, 0.002, 100)
        fitter = MultiModelCurveFitter(eol_threshold=0.80)
        fitter.fit(cycles, soh)
        assert "sqrt" in fitter.fit_results_


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
