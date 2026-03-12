"""
LSTM 深度学习模型模块
用于电池 RUL 预测的 PyTorch LSTM 模型
"""

import logging
import os
from typing import Optional, Tuple, List

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

logger = logging.getLogger(__name__)


class BatteryRULDataset(Dataset):
    """
    电池 RUL 时序数据集
    将特征序列和对应的 RUL 标签包装为 PyTorch Dataset
    """

    def __init__(self, X: np.ndarray, y: np.ndarray):
        """
        初始化数据集

        参数:
            X: 特征数组，形状 (n_samples, window_size, n_features)
            y: RUL 标签数组，形状 (n_samples,)
        """
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.X[idx], self.y[idx]


class BatteryRULModel(nn.Module):
    """
    电池 RUL 预测 LSTM 模型
    架构：LSTM 层 + 全连接层（带 Dropout）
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
        初始化模型

        参数:
            input_size: 输入特征维度
            hidden_size: LSTM 隐藏层维度
            num_layers: LSTM 层数
            dropout: Dropout 比率
            output_size: 输出维度（默认 1，预测单个 RUL 值）
        """
        super(BatteryRULModel, self).__init__()

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers

        # LSTM 层
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
        )

        # 全连接层
        self.fc = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(hidden_size, hidden_size // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_size // 2, output_size),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        参数:
            x: 输入张量，形状 (batch_size, seq_len, input_size)

        返回:
            输出张量，形状 (batch_size, output_size)
        """
        # LSTM 输出：(batch, seq_len, hidden_size)
        lstm_out, _ = self.lstm(x)
        # 取最后一个时间步
        last_hidden = lstm_out[:, -1, :]
        # 全连接层
        output = self.fc(last_hidden)
        return output.squeeze(-1)


class LSTMTrainer:
    """
    LSTM 模型训练器
    封装完整的训练/验证/预测流程
    """

    def __init__(
        self,
        model: BatteryRULModel,
        learning_rate: float = 0.001,
        device: Optional[str] = None,
    ):
        """
        初始化训练器

        参数:
            model: BatteryRULModel 实例
            learning_rate: 学习率
            device: 计算设备（'cpu' 或 'cuda'），默认自动选择
        """
        self.model = model

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.model.to(self.device)
        self.optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
        self.criterion = nn.MSELoss()
        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, patience=5, factor=0.5, verbose=False
        )

        self.train_losses: List[float] = []
        self.val_losses: List[float] = []

    def train(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        epochs: int = 100,
        batch_size: int = 32,
        patience: int = 10,
        verbose: bool = True,
    ) -> dict:
        """
        训练模型

        参数:
            X_train: 训练特征，形状 (n_samples, window_size, n_features)
            y_train: 训练标签，形状 (n_samples,)
            X_val: 验证特征（可选）
            y_val: 验证标签（可选）
            epochs: 训练轮数
            batch_size: 批量大小
            patience: 早停耐心值
            verbose: 是否打印训练进度

        返回:
            训练历史字典
        """
        train_dataset = BatteryRULDataset(X_train, y_train)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

        val_loader = None
        if X_val is not None and y_val is not None:
            val_dataset = BatteryRULDataset(X_val, y_val)
            val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

        best_val_loss = float("inf")
        best_model_state = None
        patience_counter = 0

        self.train_losses = []
        self.val_losses = []

        for epoch in range(epochs):
            # 训练阶段
            train_loss = self._train_epoch(train_loader)
            self.train_losses.append(train_loss)

            # 验证阶段
            if val_loader is not None:
                val_loss = self._validate(val_loader)
                self.val_losses.append(val_loss)
                self.scheduler.step(val_loss)

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_model_state = {
                        k: v.clone() for k, v in self.model.state_dict().items()
                    }
                    patience_counter = 0
                else:
                    patience_counter += 1

                if patience_counter >= patience:
                    if verbose:
                        logger.info(f"早停触发，训练在第 {epoch+1} 轮停止")
                    break

                if verbose and (epoch + 1) % 10 == 0:
                    logger.info(
                        f"Epoch [{epoch+1}/{epochs}] "
                        f"训练损失: {train_loss:.4f}, "
                        f"验证损失: {val_loss:.4f}"
                    )
            else:
                if verbose and (epoch + 1) % 10 == 0:
                    logger.info(f"Epoch [{epoch+1}/{epochs}] 训练损失: {train_loss:.4f}")

        # 恢复最佳模型
        if best_model_state is not None:
            self.model.load_state_dict(best_model_state)
            logger.info(f"已恢复最佳模型（验证损失: {best_val_loss:.4f}）")

        return {
            "train_losses": self.train_losses,
            "val_losses": self.val_losses,
            "best_val_loss": best_val_loss,
        }

    def _train_epoch(self, loader: DataLoader) -> float:
        """执行一轮训练"""
        self.model.train()
        total_loss = 0.0
        for X_batch, y_batch in loader:
            X_batch = X_batch.to(self.device)
            y_batch = y_batch.to(self.device)
            self.optimizer.zero_grad()
            y_pred = self.model(X_batch)
            loss = self.criterion(y_pred, y_batch)
            loss.backward()
            nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.optimizer.step()
            total_loss += loss.item() * len(X_batch)
        return total_loss / len(loader.dataset)

    def _validate(self, loader: DataLoader) -> float:
        """执行验证"""
        self.model.eval()
        total_loss = 0.0
        with torch.no_grad():
            for X_batch, y_batch in loader:
                X_batch = X_batch.to(self.device)
                y_batch = y_batch.to(self.device)
                y_pred = self.model(X_batch)
                loss = self.criterion(y_pred, y_batch)
                total_loss += loss.item() * len(X_batch)
        return total_loss / len(loader.dataset)

    def predict(self, X: np.ndarray, batch_size: int = 64) -> np.ndarray:
        """
        预测 RUL

        参数:
            X: 输入特征，形状 (n_samples, window_size, n_features)
            batch_size: 批量大小

        返回:
            预测 RUL 数组，形状 (n_samples,)
        """
        self.model.eval()
        X_tensor = torch.tensor(X, dtype=torch.float32)
        dataset = torch.utils.data.TensorDataset(X_tensor)
        loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

        predictions = []
        with torch.no_grad():
            for (X_batch,) in loader:
                X_batch = X_batch.to(self.device)
                y_pred = self.model(X_batch)
                predictions.append(y_pred.cpu().numpy())

        return np.concatenate(predictions, axis=0)

    def save_model(self, filepath: str) -> None:
        """
        保存模型

        参数:
            filepath: 保存路径（.pt 或 .pth 文件）
        """
        os.makedirs(os.path.dirname(filepath) if os.path.dirname(filepath) else ".", exist_ok=True)
        torch.save(
            {
                "model_state_dict": self.model.state_dict(),
                "model_config": {
                    "input_size": self.model.input_size,
                    "hidden_size": self.model.hidden_size,
                    "num_layers": self.model.num_layers,
                },
            },
            filepath,
        )
        logger.info(f"模型已保存至: {filepath}")

    def load_model(self, filepath: str) -> None:
        """
        加载模型

        参数:
            filepath: 模型文件路径
        """
        checkpoint = torch.load(filepath, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        logger.info(f"模型已从 {filepath} 加载")

    @classmethod
    def create_and_train(
        cls,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.2,
        learning_rate: float = 0.001,
        epochs: int = 100,
        batch_size: int = 32,
        patience: int = 10,
        verbose: bool = True,
    ) -> "LSTMTrainer":
        """
        快速创建并训练 LSTM 模型（工厂方法）

        参数:
            X_train: 训练特征
            y_train: 训练标签
            X_val: 验证特征（可选）
            y_val: 验证标签（可选）
            hidden_size: LSTM 隐藏层维度
            num_layers: LSTM 层数
            dropout: Dropout 比率
            learning_rate: 学习率
            epochs: 训练轮数
            batch_size: 批量大小
            patience: 早停耐心值
            verbose: 是否打印训练进度

        返回:
            已训练的 LSTMTrainer 实例
        """
        input_size = X_train.shape[-1]
        model = BatteryRULModel(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            dropout=dropout,
        )
        trainer = cls(model, learning_rate=learning_rate)
        trainer.train(
            X_train, y_train,
            X_val=X_val, y_val=y_val,
            epochs=epochs,
            batch_size=batch_size,
            patience=patience,
            verbose=verbose,
        )
        return trainer
