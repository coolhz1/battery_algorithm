"""
迁移学习示例
演示如何使用公开 LFP 数据集预训练模型，然后在 280Ah 储能电池数据上微调

运行方式：
    cd battery_algorithm
    python examples/example_transfer_learning.py
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import matplotlib
matplotlib.use("Agg")

from src.data.data_loader import BatteryDataLoader
from src.data.feature_engineering import BatteryFeatureEngineer
from src.data.rul_label_constructor import RULLabelConstructor
from src.models.transfer_learning import TransferLearningTrainer, ScaleInvariantFeatures


def generate_public_dataset(n_batteries: int = 10, n_cycles: int = 600, seed: int = 0):
    """
    模拟 MIT 风格的公开小容量 LFP 数据集（约 1.1Ah 电池）

    参数:
        n_batteries: 电池数量
        n_cycles: 每个电池的循环数
        seed: 随机种子

    返回:
        (X, y)：特征数组和 RUL 标签数组
    """
    rng = np.random.default_rng(seed)
    all_X, all_y = [], []

    constructor = RULLabelConstructor(eol_threshold=0.80)
    engineer = BatteryFeatureEngineer(nominal_capacity=1.1)  # 1.1Ah 小容量

    for b in range(n_batteries):
        n_cyc = rng.integers(400, 900)
        rate = rng.uniform(0.0008, 0.0015)
        noise = rng.uniform(0.001, 0.004)

        df = BatteryDataLoader.generate_mock_data(
            n_cycles=int(n_cyc),
            nominal_capacity=1.1,
            degradation_rate=rate,
            noise_level=noise,
            seed=b * 100 + seed,
        )
        # 提取衍生特征
        df = engineer.extract_features_from_cycle_summary(df)

        cycles = df["cycle_number"].values
        soh = df["SOH"].values
        rul_arr, _, _ = constructor.construct_rul_from_soh_series(cycles, soh)
        df["RUL"] = rul_arr

        # 构造滑动窗口样本
        feature_cols = ["V_mean", "V_std", "T_mean", "T_max", "C_rate_mean", "SOC_range", "dSOH", "dSOH_rate"]
        feature_cols = [c for c in feature_cols if c in df.columns]

        X, y = engineer.create_sliding_window_features(
            df, window_size=20, target_col="RUL", feature_cols=feature_cols
        )
        if len(X) > 0:
            all_X.append(X)
            all_y.append(y)

    if not all_X:
        return np.array([]).reshape(0, 20, 1), np.array([])

    return np.concatenate(all_X, axis=0), np.concatenate(all_y, axis=0)


def generate_target_dataset(n_batteries: int = 3, n_cycles: int = 150, seed: int = 100):
    """
    模拟用户实际的 280Ah LFP 储能电池数据（仅约一个月历史）

    参数:
        n_batteries: 电池数量（场站中的电池组数）
        n_cycles: 每个电池的循环数
        seed: 随机种子

    返回:
        (X, y)：特征数组和 RUL 标签数组
    """
    rng = np.random.default_rng(seed)
    all_X, all_y = [], []

    constructor = RULLabelConstructor(eol_threshold=0.80)
    engineer = BatteryFeatureEngineer(nominal_capacity=280.0)  # 280Ah 大容量

    for b in range(n_batteries):
        rate = rng.uniform(0.00012, 0.00018)
        noise = rng.uniform(0.001, 0.003)

        df = BatteryDataLoader.generate_mock_data(
            n_cycles=n_cycles,
            nominal_capacity=280.0,
            degradation_rate=rate,
            noise_level=noise,
            seed=b * 200 + seed,
        )
        df = engineer.extract_features_from_cycle_summary(df)

        cycles = df["cycle_number"].values
        soh = df["SOH"].values
        rul_arr, _, _ = constructor.construct_rul_from_soh_series(cycles, soh)
        df["RUL"] = rul_arr

        feature_cols = ["V_mean", "V_std", "T_mean", "T_max", "C_rate_mean", "SOC_range", "dSOH", "dSOH_rate"]
        feature_cols = [c for c in feature_cols if c in df.columns]

        X, y = engineer.create_sliding_window_features(
            df, window_size=20, target_col="RUL", feature_cols=feature_cols
        )
        if len(X) > 0:
            all_X.append(X)
            all_y.append(y)

    if not all_X:
        return np.array([]).reshape(0, 20, 1), np.array([])

    return np.concatenate(all_X, axis=0), np.concatenate(all_y, axis=0)


def main():
    print("=" * 60)
    print("迁移学习示例：MIT LFP 公开数据 → 280Ah 储能电池")
    print("=" * 60)

    # ---- 生成公开数据集（模拟 MIT LFP 数据集）----
    print("\n[1/4] 生成公开小容量 LFP 数据集（模拟 MIT 风格）...")
    X_public, y_public = generate_public_dataset(n_batteries=8, seed=0)
    print(f"      公开数据集：X.shape={X_public.shape}, y.shape={y_public.shape}")
    if len(X_public) == 0:
        print("      公开数据集生成失败，跳过演示")
        return

    # ---- 生成目标域数据（用户 280Ah 电池，少量数据）----
    print("\n[2/4] 生成目标域 280Ah 储能电池数据（模拟约一个月数据）...")
    X_target, y_target = generate_target_dataset(n_batteries=3, n_cycles=120, seed=100)
    print(f"      目标域数据：X.shape={X_target.shape}, y.shape={y_target.shape}")
    if len(X_target) == 0:
        print("      目标域数据生成失败，跳过演示")
        return

    n_features = X_public.shape[-1]

    # ---- 初始化迁移学习训练器 ----
    trainer = TransferLearningTrainer(
        input_size=n_features,
        hidden_size=32,   # 用小模型加快演示速度
        num_layers=2,
        dropout=0.2,
    )

    # ---- 阶段 1：在公开数据集上预训练 ----
    print("\n[3/4] 在公开数据集上预训练 LSTM 模型...")
    split = int(len(X_public) * 0.8)
    history_pretrain = trainer.pretrain_on_public_data(
        X_public[:split], y_public[:split],
        X_val=X_public[split:], y_val=y_public[split:],
        epochs=20,   # 演示用，减少轮数
        batch_size=32,
        learning_rate=0.001,
        patience=5,
        verbose=True,
    )
    print(f"      预训练完成！训练损失: {history_pretrain['train_losses'][-1]:.4f}")

    # ---- 阶段 2：在目标域微调（冻结 LSTM）----
    print("\n[4/4] 在 280Ah 目标域数据上微调（仅微调 FC 层）...")
    split_t = int(len(X_target) * 0.8)
    history_finetune = trainer.finetune_on_your_data(
        X_target[:split_t], y_target[:split_t],
        X_val=X_target[split_t:], y_val=y_target[split_t:],
        epochs=20,
        batch_size=16,
        learning_rate=0.0001,
        patience=10,
        verbose=True,
        freeze_lstm=True,
    )
    print(f"      微调完成！训练损失: {history_finetune['train_losses'][-1]:.4f}")

    # ---- 预测 ----
    predictions = trainer.predict(X_target[split_t:], is_target_domain=True)
    true_rul = y_target[split_t:]

    if len(true_rul) > 0:
        from src.utils.metrics import evaluate_rul_predictions, print_metrics
        metrics = evaluate_rul_predictions(true_rul, predictions)
        print_metrics(metrics, "迁移学习 RUL 预测评估")
    else:
        print("      验证集为空，跳过评估")

    # 保存模型
    model_path = "/tmp/transfer_lstm_model.pt"
    trainer.save_model(model_path)
    print(f"\n模型已保存至: {model_path}")
    print("\n演示完成！")


if __name__ == "__main__":
    main()
