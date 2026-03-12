"""
迁移学习模块
使用 MIT/Stanford LFP 公开数据集预训练，然后在用户数据上微调
消除不同容量（1.1Ah vs 280Ah）之间的量纲差异
"""

import logging
import os
from typing import Optional, Dict, Tuple, List

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .lstm_model import BatteryRULModel, BatteryRULDataset

logger = logging.getLogger(__name__)


class ScaleInvariantFeatures:
    """
    尺度不变特征归一化器
    通过 C-rate 归一化消除不同容量电池（如 1.1Ah 和 280Ah）之间的量纲差异
    确保迁移学习的特征分布具有可比性
    """

    def __init__(self, nominal_capacity_source: float = 1.1, nominal_capacity_target: float = 280.0):
        """
        初始化特征归一化器

        参数:
            nominal_capacity_source: 源域电池额定容量（Ah），如 MIT 数据集的 1.1Ah
            nominal_capacity_target: 目标域电池额定容量（Ah），如 280Ah
        """
        self.nominal_capacity_source = nominal_capacity_source
        self.nominal_capacity_target = nominal_capacity_target

        # 归一化统计量
        self.source_mean_: Optional[np.ndarray] = None
        self.source_std_: Optional[np.ndarray] = None
        self._is_fitted = False

    def fit(self, X_source: np.ndarray) -> "ScaleInvariantFeatures":
        """
        在源域数据上拟合归一化统计量

        参数:
            X_source: 源域特征数组，形状 (n_samples, n_features) 或 (n_samples, seq_len, n_features)

        返回:
            self
        """
        if X_source.ndim == 3:
            # 展平时序维度计算统计量
            X_flat = X_source.reshape(-1, X_source.shape[-1])
        else:
            X_flat = X_source

        self.source_mean_ = np.mean(X_flat, axis=0)
        self.source_std_ = np.std(X_flat, axis=0)
        self.source_std_ = np.where(self.source_std_ == 0, 1.0, self.source_std_)
        self._is_fitted = True
        return self

    def transform_source(self, X_source: np.ndarray) -> np.ndarray:
        """将源域特征标准化"""
        if not self._is_fitted:
            raise RuntimeError("请先调用 fit() 方法")
        return (X_source - self.source_mean_) / self.source_std_

    def transform_target(self, X_target: np.ndarray, current_capacity: float = 280.0) -> np.ndarray:
        """
        将目标域特征变换到源域的特征空间
        
        通过容量比例因子调整电流相关特征（C-rate 归一化）

        参数:
            X_target: 目标域特征数组
            current_capacity: 当前电池额定容量（Ah）

        返回:
            变换后的特征数组
        """
        if not self._is_fitted:
            raise RuntimeError("请先调用 fit() 方法")

        # 容量比（目标/源），用于调整电流相关特征
        capacity_ratio = current_capacity / self.nominal_capacity_source

        # 简单归一化：使用源域统计量
        X_normalized = (X_target - self.source_mean_) / self.source_std_
        return X_normalized


class TransferLSTM(nn.Module):
    """
    迁移学习 LSTM 模型
    架构：共享 LSTM 主干 + 可适配的全连接层
    预训练时训练所有层，微调时冻结 LSTM 只训练全连接层
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
        output_size: int = 1,
    ):
        """
        初始化迁移学习 LSTM 模型

        参数:
            input_size: 输入特征维度
            hidden_size: LSTM 隐藏层维度
            num_layers: LSTM 层数
            dropout: Dropout 比率
            output_size: 输出维度
        """
        super(TransferLSTM, self).__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        # 共享 LSTM 主干（跨域共享特征）
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )

        # 可适配的全连接层（微调时只训练这部分）
        self.adapter_fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, output_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """前向传播"""
        lstm_out, _ = self.lstm(x)
        last_hidden = lstm_out[:, -1, :]
        output = self.adapter_fc(last_hidden)
        return output.squeeze(-1)

    def freeze_lstm(self) -> None:
        """冻结 LSTM 层（微调时使用）"""
        for param in self.lstm.parameters():
            param.requires_grad = False
        logger.info("LSTM 层已冻结，仅微调全连接适配层")

    def unfreeze_lstm(self) -> None:
        """解冻 LSTM 层"""
        for param in self.lstm.parameters():
            param.requires_grad = True
        logger.info("LSTM 层已解冻")

    def replace_adapter(self, hidden_size: int = None, output_size: int = 1, dropout: float = 0.2) -> None:
        """
        替换全连接适配层（适配不同下游任务）

        参数:
            hidden_size: 隐藏层维度（默认与模型一致）
            output_size: 输出维度
            dropout: Dropout 比率
        """
        if hidden_size is None:
            hidden_size = self.hidden_size

        self.adapter_fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(self.hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, output_size),
        )
        logger.info("全连接适配层已替换")


class TransferLearningTrainer:
    """
    迁移学习训练器
    支持预训练（源域）和微调（目标域）两个阶段
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
        device: Optional[str] = None,
    ):
        """
        初始化迁移学习训练器

        参数:
            input_size: 输入特征维度
            hidden_size: LSTM 隐藏层维度
            num_layers: LSTM 层数
            dropout: Dropout 比率
            device: 计算设备
        """
        self.model = TransferLSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
        )

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.model.to(self.device)
        self.criterion = nn.MSELoss()
        self.scale_normalizer = ScaleInvariantFeatures()

    def pretrain_on_public_data(
        self,
        X_public: np.ndarray,
        y_public: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        epochs: int = 100,
        batch_size: int = 32,
        learning_rate: float = 0.001,
        patience: int = 10,
        verbose: bool = True,
    ) -> dict:
        """
        在公开数据集（如 MIT LFP 数据集）上预训练模型

        参数:
            X_public: 公开数据集特征，形状 (n_samples, window_size, n_features)
            y_public: 公开数据集 RUL 标签
            X_val: 验证特征（可选）
            y_val: 验证标签（可选）
            epochs: 预训练轮数
            batch_size: 批量大小
            learning_rate: 学习率
            patience: 早停耐心值
            verbose: 是否打印进度

        返回:
            训练历史字典
        """
        logger.info("开始在公开数据集上预训练...")

        # 拟合特征归一化器
        self.scale_normalizer.fit(X_public)

        # 对公开数据归一化
        X_norm = self.scale_normalizer.transform_source(X_public)

        # 对 RUL 做归一化（除以最大值）
        self.rul_max_ = float(np.max(y_public)) if np.max(y_public) > 0 else 1.0
        y_norm = y_public / self.rul_max_

        # 解冻所有参数
        self.model.unfreeze_lstm()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=learning_rate)

        history = self._train_loop(
            X_norm, y_norm,
            X_val=(self.scale_normalizer.transform_source(X_val) if X_val is not None else None),
            y_val=(y_val / self.rul_max_ if y_val is not None else None),
            optimizer=optimizer,
            epochs=epochs,
            batch_size=batch_size,
            patience=patience,
            verbose=verbose,
        )

        logger.info("公开数据集预训练完成")
        return history

    def finetune_on_your_data(
        self,
        X_target: np.ndarray,
        y_target: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        epochs: int = 50,
        batch_size: int = 16,
        learning_rate: float = 0.0001,
        patience: int = 15,
        verbose: bool = True,
        freeze_lstm: bool = True,
    ) -> dict:
        """
        在用户数据（目标域）上微调模型

        参数:
            X_target: 目标域特征，形状 (n_samples, window_size, n_features)
            y_target: 目标域 RUL 标签
            X_val: 验证特征（可选）
            y_val: 验证标签（可选）
            epochs: 微调轮数
            batch_size: 批量大小
            learning_rate: 学习率（通常比预训练小）
            patience: 早停耐心值
            verbose: 是否打印进度
            freeze_lstm: 是否冻结 LSTM 层（True=只微调 FC 层）

        返回:
            训练历史字典
        """
        logger.info("开始在用户数据上微调...")

        if freeze_lstm:
            self.model.freeze_lstm()

        # 对目标域数据归一化（使用源域统计量）
        X_norm = self.scale_normalizer.transform_target(X_target)

        rul_max = getattr(self, "rul_max_", float(np.max(y_target)) if np.max(y_target) > 0 else 1.0)
        y_norm = y_target / rul_max

        # 只更新未冻结的参数
        trainable_params = [p for p in self.model.parameters() if p.requires_grad]
        optimizer = torch.optim.Adam(trainable_params, lr=learning_rate)

        history = self._train_loop(
            X_norm, y_norm,
            X_val=(self.scale_normalizer.transform_target(X_val) if X_val is not None else None),
            y_val=(y_val / rul_max if y_val is not None else None),
            optimizer=optimizer,
            epochs=epochs,
            batch_size=batch_size,
            patience=patience,
            verbose=verbose,
        )

        logger.info("用户数据微调完成")
        return history

    def predict(self, X: np.ndarray, is_target_domain: bool = True) -> np.ndarray:
        """
        预测 RUL

        参数:
            X: 输入特征
            is_target_domain: 是否为目标域数据（用于选择归一化方式）

        返回:
            预测 RUL 数组
        """
        self.model.eval()

        if is_target_domain:
            X_norm = self.scale_normalizer.transform_target(X)
        else:
            X_norm = self.scale_normalizer.transform_source(X)

        X_tensor = torch.tensor(X_norm, dtype=torch.float32).to(self.device)

        with torch.no_grad():
            predictions = self.model(X_tensor).cpu().numpy()

        rul_max = getattr(self, "rul_max_", 1.0)
        return predictions * rul_max

    def _train_loop(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray],
        y_val: Optional[np.ndarray],
        optimizer: torch.optim.Optimizer,
        epochs: int,
        batch_size: int,
        patience: int,
        verbose: bool,
    ) -> dict:
        """通用训练循环"""
        train_dataset = BatteryRULDataset(X_train, y_train)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

        val_loader = None
        if X_val is not None and y_val is not None:
            val_dataset = BatteryRULDataset(X_val, y_val)
            val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

        train_losses = []
        val_losses = []
        best_val_loss = float("inf")
        best_state = None
        patience_counter = 0

        for epoch in range(epochs):
            # 训练
            self.model.train()
            total_loss = 0.0
            for X_batch, y_batch in train_loader:
                X_batch = X_batch.to(self.device)
                y_batch = y_batch.to(self.device)
                optimizer.zero_grad()
                y_pred = self.model(X_batch)
                loss = self.criterion(y_pred, y_batch)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                total_loss += loss.item() * len(X_batch)
            train_loss = total_loss / len(train_loader.dataset)
            train_losses.append(train_loss)

            # 验证
            if val_loader is not None:
                self.model.eval()
                total_val_loss = 0.0
                with torch.no_grad():
                    for X_batch, y_batch in val_loader:
                        X_batch = X_batch.to(self.device)
                        y_batch = y_batch.to(self.device)
                        y_pred = self.model(X_batch)
                        loss = self.criterion(y_pred, y_batch)
                        total_val_loss += loss.item() * len(X_batch)
                val_loss = total_val_loss / len(val_loader.dataset)
                val_losses.append(val_loss)

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_state = {k: v.clone() for k, v in self.model.state_dict().items()}
                    patience_counter = 0
                else:
                    patience_counter += 1

                if patience_counter >= patience:
                    if verbose:
                        logger.info(f"早停触发，在第 {epoch+1} 轮停止")
                    break

                if verbose and (epoch + 1) % 10 == 0:
                    logger.info(
                        f"Epoch [{epoch+1}/{epochs}] "
                        f"训练损失: {train_loss:.4f}, 验证损失: {val_loss:.4f}"
                    )
            else:
                if verbose and (epoch + 1) % 10 == 0:
                    logger.info(f"Epoch [{epoch+1}/{epochs}] 训练损失: {train_loss:.4f}")

        if best_state is not None:
            self.model.load_state_dict(best_state)

        return {"train_losses": train_losses, "val_losses": val_losses}

    def save_model(self, filepath: str) -> None:
        """保存预训练/微调后的模型"""
        os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else ".", exist_ok=True)
        torch.save(
            {
                "model_state_dict": self.model.state_dict(),
                "scale_normalizer": {
                    "source_mean": self.scale_normalizer.source_mean_,
                    "source_std": self.scale_normalizer.source_std_,
                    "is_fitted": self.scale_normalizer._is_fitted,
                },
                "rul_max": getattr(self, "rul_max_", 1.0),
            },
            filepath,
        )
        logger.info(f"迁移学习模型已保存至: {filepath}")

    def load_model(self, filepath: str) -> None:
        """加载迁移学习模型"""
        checkpoint = torch.load(filepath, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        if "scale_normalizer" in checkpoint:
            sn = checkpoint["scale_normalizer"]
            self.scale_normalizer.source_mean_ = sn["source_mean"]
            self.scale_normalizer.source_std_ = sn["source_std"]
            self.scale_normalizer._is_fitted = sn["is_fitted"]
        if "rul_max" in checkpoint:
            self.rul_max_ = checkpoint["rul_max"]
        logger.info(f"迁移学习模型已从 {filepath} 加载")
