"""
基础 RUL 估计示例
演示如何使用 IndustrialBatteryRUL 进行三阶段 RUL 估计

运行方式：
    cd battery_algorithm
    python examples/example_basic_rul.py
"""

import sys
import os

# 添加项目根目录到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import matplotlib
matplotlib.use("Agg")   # 非交互后端，避免显示问题

from src.data.data_loader import BatteryDataLoader
from src.data.rul_label_constructor import RULLabelConstructor
from src.models.curve_fitting import MultiModelCurveFitter
from src.models.bayesian_estimator import BayesianRULEstimator
from src.rul_estimator import IndustrialBatteryRUL
from src.utils.metrics import evaluate_rul_predictions, print_metrics
from src.utils.visualization import BatteryVisualizer


def demo_stage1():
    """演示阶段 1（< 30 循环）：先验估计"""
    print("\n" + "=" * 60)
    print("阶段 1 演示：行业先验 + 有限数据线性外推（< 30 循环）")
    print("=" * 60)

    estimator = IndustrialBatteryRUL(nominal_capacity=280.0, battery_type="lfp_280ah")

    # 添加少量循环数据
    np.random.seed(42)
    for i in range(1, 21):
        soh = 1.0 - 0.00015 * i + np.random.normal(0, 0.002)
        estimator.add_cycle_data(cycle=i, soh=float(np.clip(soh, 0.8, 1.0)))

    result = estimator.estimate_rul()
    print(f"当前循环: {result['current_cycle']}")
    print(f"当前 SOH: {result['current_soh']:.4f}")
    print(f"预测 RUL: {result['rul']:.1f} 循环")
    print(f"置信区间: [{result['rul_lower']:.1f}, {result['rul_upper']:.1f}]")
    print(f"置信度: {result['confidence']:.2f}")
    print(f"使用方法: {result['method']}")
    print(f"当前阶段: {result['stage']}")


def demo_stage2():
    """演示阶段 2（30~100 循环）：多模型曲线拟合"""
    print("\n" + "=" * 60)
    print("阶段 2 演示：多模型曲线拟合 + AIC 加权集成（30~100 循环）")
    print("=" * 60)

    estimator = IndustrialBatteryRUL(nominal_capacity=280.0, battery_type="lfp_280ah")

    # 添加 60 个循环数据
    np.random.seed(42)
    for i in range(1, 61):
        soh = 1.0 - 0.00015 * i - 2e-9 * i**2 + np.random.normal(0, 0.002)
        estimator.add_cycle_data(cycle=i, soh=float(np.clip(soh, 0.8, 1.0)))

    result = estimator.estimate_rul()
    print(f"当前循环: {result['current_cycle']}")
    print(f"当前 SOH: {result['current_soh']:.4f}")
    print(f"预测 RUL: {result['rul']:.1f} 循环")
    print(f"置信区间: [{result['rul_lower']:.1f}, {result['rul_upper']:.1f}]")
    print(f"置信度: {result['confidence']:.2f}")
    print(f"使用方法: {result['method']}")
    print(f"当前阶段: {result['stage']}")

    if "model_predictions" in result:
        print("\n各模型 EOL 预测：")
        for model, eol in result["model_predictions"].items():
            if eol:
                print(f"  {model:15s}: {eol:.1f} 循环 (RUL ≈ {eol - result['current_cycle']:.1f})")


def demo_stage3():
    """演示阶段 3（100+ 循环）：贝叶斯更新"""
    print("\n" + "=" * 60)
    print("阶段 3 演示：贝叶斯更新 + 曲线拟合集成（100+ 循环）")
    print("=" * 60)

    estimator = IndustrialBatteryRUL(nominal_capacity=280.0, battery_type="lfp_280ah")

    # 添加 150 个循环数据
    np.random.seed(42)
    for i in range(1, 151):
        soh = 1.0 - 0.00015 * i - 2e-9 * i**2 + np.random.normal(0, 0.002)
        estimator.add_cycle_data(cycle=i, soh=float(np.clip(soh, 0.8, 1.0)))

    result = estimator.estimate_rul()
    print(f"当前循环: {result['current_cycle']}")
    print(f"当前 SOH: {result['current_soh']:.4f}")
    print(f"预测 RUL: {result['rul']:.1f} 循环")
    print(f"置信区间: [{result['rul_lower']:.1f}, {result['rul_upper']:.1f}]")
    print(f"置信度: {result['confidence']:.2f}")
    print(f"使用方法: {result['method']}")
    print(f"当前阶段: {result['stage']}")

    # 获取历史 RUL 标签
    rul_history = estimator.get_rul_history()
    print(f"\n历史 RUL 标签（前5行）：")
    print(rul_history.head(5).to_string(index=False))


def demo_full_lifecycle():
    """演示完整生命周期 RUL 估计，并计算预测误差"""
    print("\n" + "=" * 60)
    print("完整生命周期演示：500 循环 RUL 估计与误差评估")
    print("=" * 60)

    # 使用数据加载器生成模拟数据
    df = BatteryDataLoader.generate_mock_data(
        n_cycles=500,
        nominal_capacity=280.0,
        degradation_rate=0.00015,
        noise_level=0.002,
    )

    cycles = df["cycle_number"].values
    soh = df["SOH"].values

    # 构造真实 RUL 标签
    constructor = RULLabelConstructor(eol_threshold=0.80)
    rul_arr, eol_cycle, scenario = constructor.construct_rul_from_soh_series(cycles, soh)
    print(f"场景: {scenario}，预测 EOL 循环: {eol_cycle:.1f}")

    # 使用多模型曲线拟合（前150循环）
    fitter = MultiModelCurveFitter(eol_threshold=0.80)
    fitter.fit(cycles[:150], soh[:150])
    print("\n多模型曲线拟合结果（前150循环）：")
    summary = fitter.get_summary()
    print(summary[["模型", "AIC", "R²", "预测EOL循环", "AIC权重"]].to_string(index=False))

    # 误差评估
    if fitter.ensemble_eol_ is not None:
        rul_pred = np.maximum(fitter.ensemble_eol_ - cycles[:150], 0)
        rul_true = rul_arr[:150]
        metrics = evaluate_rul_predictions(rul_true, rul_pred)
        print_metrics(metrics, "曲线拟合集成 RUL 评估（前150循环）")

    # 可视化 SOH 衰退趋势
    visualizer = BatteryVisualizer(figsize=(12, 6))

    # 预测整个生命周期的 SOH 曲线
    if fitter._is_fitted:
        pred_cycles_full = np.linspace(1, max(eol_cycle * 1.05, cycles[-1] * 1.1), 500)
        soh_preds = fitter.predict_soh(pred_cycles_full)

        fig = visualizer.plot_soh_degradation(
            cycles[:150], soh[:150],
            curve_predictions=soh_preds,
            eol_threshold=0.80,
            eol_cycle_predicted=fitter.ensemble_eol_,
            title="280Ah LFP 储能电池 SOH 衰退趋势与预测",
        )
        output_path = "/tmp/soh_degradation.png"
        fig.savefig(output_path, dpi=100, bbox_inches="tight")
        print(f"\nSOH 衰退图已保存至: {output_path}")

    print("\n演示完成！")


if __name__ == "__main__":
    demo_stage1()
    demo_stage2()
    demo_stage3()
    demo_full_lifecycle()
