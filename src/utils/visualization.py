"""
可视化工具模块
SOH 衰退趋势图、RUL 预测图、健康指标仪表盘、多模型对比图
支持中文显示（matplotlib）
"""

import logging
import warnings
from typing import Dict, List, Optional, Tuple

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import pandas as pd

logger = logging.getLogger(__name__)

# 设置中文字体（优先使用系统中文字体）
def _setup_chinese_font():
    """配置 matplotlib 中文字体"""
    # 尝试常见中文字体
    chinese_fonts = [
        "SimHei", "STHeiti", "WenQuanYi Micro Hei",
        "Noto Sans CJK SC", "Source Han Sans CN",
        "Arial Unicode MS", "DejaVu Sans",
    ]
    available = {f.name for f in fm.fontManager.ttflist}
    for font in chinese_fonts:
        if font in available:
            plt.rcParams["font.family"] = [font]
            plt.rcParams["axes.unicode_minus"] = False
            return font

    # 若没有中文字体，使用默认并忽略字体警告
    plt.rcParams["axes.unicode_minus"] = False
    warnings.filterwarnings("ignore", category=UserWarning, module="matplotlib")
    return None


_CHINESE_FONT = _setup_chinese_font()


class BatteryVisualizer:
    """
    电池数据可视化工具
    提供 SOH 衰退、RUL 预测、健康仪表盘等可视化功能
    """

    def __init__(self, figsize: Tuple[int, int] = (12, 8), dpi: int = 100):
        """
        初始化可视化器

        参数:
            figsize: 默认图表尺寸
            dpi: 图表 DPI
        """
        self.figsize = figsize
        self.dpi = dpi
        self.colors = {
            "soh": "#2196F3",       # 蓝色
            "rul": "#4CAF50",       # 绿色
            "predicted": "#FF9800", # 橙色
            "confidence": "#90CAF9",# 浅蓝色
            "warning": "#FF5722",   # 红色
            "anomaly": "#F44336",   # 深红色
            "linear": "#E91E63",
            "sqrt": "#9C27B0",
            "exponential": "#FF9800",
            "power": "#009688",
            "ensemble": "#F44336",
        }

    def plot_soh_degradation(
        self,
        cycles: np.ndarray,
        soh: np.ndarray,
        curve_predictions: Optional[Dict[str, np.ndarray]] = None,
        eol_threshold: float = 0.80,
        eol_cycle_predicted: Optional[float] = None,
        title: str = "SOH 衰退趋势",
        save_path: Optional[str] = None,
    ) -> plt.Figure:
        """
        绘制 SOH 衰退趋势图

        参数:
            cycles: 循环编号数组
            soh: SOH 数组
            curve_predictions: {模型名: SOH 预测数组}（含外推部分）
            eol_threshold: EOL SOH 阈值
            eol_cycle_predicted: 预测 EOL 循环数
            title: 图表标题
            save_path: 保存路径（None 则不保存）

        返回:
            matplotlib Figure 对象
        """
        fig, ax = plt.subplots(figsize=self.figsize, dpi=self.dpi)

        # 实测 SOH 数据
        ax.plot(cycles, soh, "o-", color=self.colors["soh"], linewidth=2,
                markersize=4, label="实测 SOH", zorder=5)

        # 拟合曲线和外推
        if curve_predictions:
            # 延伸到预测 EOL
            max_cycle = float(cycles[-1])
            if eol_cycle_predicted:
                pred_cycles = np.linspace(1, eol_cycle_predicted * 1.05, 500)
            else:
                pred_cycles = np.linspace(1, max_cycle * 1.5, 500)

            for model_name, pred_soh in curve_predictions.items():
                if model_name == "ensemble":
                    ax.plot(
                        pred_cycles[:len(pred_soh)], pred_soh,
                        "--", color=self.colors["ensemble"], linewidth=2.5,
                        label="集成预测", zorder=4,
                    )
                else:
                    color = self.colors.get(model_name, "#888888")
                    ax.plot(
                        pred_cycles[:len(pred_soh)], pred_soh,
                        "-.", color=color, linewidth=1.2, alpha=0.7,
                        label=f"{model_name} 模型",
                    )

        # EOL 阈值线
        ax.axhline(
            y=eol_threshold, color=self.colors["warning"],
            linestyle="--", linewidth=1.5, label=f"EOL 阈值 ({eol_threshold:.0%})", zorder=3,
        )

        # 预测 EOL 竖线
        if eol_cycle_predicted and eol_cycle_predicted > cycles[-1]:
            ax.axvline(
                x=eol_cycle_predicted, color=self.colors["warning"],
                linestyle=":", linewidth=1.5,
                label=f"预测 EOL = {eol_cycle_predicted:.0f} 循环",
            )

        ax.set_xlabel("循环次数", fontsize=12)
        ax.set_ylabel("健康状态 SOH", fontsize=12)
        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.legend(loc="upper right", fontsize=10)
        ax.set_ylim(0.7, 1.05)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches="tight")
        return fig

    def plot_rul_prediction(
        self,
        cycles: np.ndarray,
        rul_true: Optional[np.ndarray] = None,
        rul_pred: Optional[np.ndarray] = None,
        rul_lower: Optional[np.ndarray] = None,
        rul_upper: Optional[np.ndarray] = None,
        title: str = "RUL 预测结果",
        save_path: Optional[str] = None,
    ) -> plt.Figure:
        """
        绘制 RUL 预测结果图（含置信区间）

        参数:
            cycles: 循环编号数组
            rul_true: 真实 RUL 数组（可选）
            rul_pred: 预测 RUL 数组
            rul_lower: 置信区间下界
            rul_upper: 置信区间上界
            title: 图表标题
            save_path: 保存路径

        返回:
            matplotlib Figure 对象
        """
        fig, ax = plt.subplots(figsize=self.figsize, dpi=self.dpi)

        # 真实 RUL（如有）
        if rul_true is not None:
            ax.plot(cycles, rul_true, "o-", color=self.colors["soh"],
                    linewidth=2, markersize=4, label="真实 RUL", zorder=5)

        # 预测 RUL
        if rul_pred is not None:
            ax.plot(cycles, rul_pred, "--", color=self.colors["predicted"],
                    linewidth=2, label="预测 RUL", zorder=4)

        # 置信区间
        if rul_lower is not None and rul_upper is not None:
            ax.fill_between(
                cycles, rul_lower, rul_upper,
                alpha=0.25, color=self.colors["confidence"],
                label="90% 置信区间",
            )

        ax.set_xlabel("循环次数", fontsize=12)
        ax.set_ylabel("剩余寿命 (循环)", fontsize=12)
        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.legend(loc="upper right", fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(bottom=0)

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches="tight")
        return fig

    def plot_health_dashboard(
        self,
        df: pd.DataFrame,
        title: str = "电池健康监控仪表盘",
        save_path: Optional[str] = None,
    ) -> plt.Figure:
        """
        绘制健康监控仪表盘（4 子图）

        参数:
            df: 包含 cycle_number, SOH, T_max/T_mean, V_mean 等列的 DataFrame
            title: 总标题
            save_path: 保存路径

        返回:
            matplotlib Figure 对象
        """
        fig, axes = plt.subplots(2, 2, figsize=(self.figsize[0], self.figsize[1] + 2), dpi=self.dpi)
        fig.suptitle(title, fontsize=14, fontweight="bold")

        cycles = df.get("cycle_number", df.index).values

        # 子图 1：SOH 趋势
        ax1 = axes[0, 0]
        if "SOH" in df.columns:
            ax1.plot(cycles, df["SOH"].values, color=self.colors["soh"], linewidth=2)
            ax1.axhline(y=0.80, color=self.colors["warning"], linestyle="--", alpha=0.7)
            ax1.set_title("SOH 健康状态")
            ax1.set_ylabel("SOH")
            ax1.set_ylim(0.7, 1.05)
        ax1.grid(True, alpha=0.3)
        ax1.set_xlabel("循环次数")

        # 子图 2：温度趋势
        ax2 = axes[0, 1]
        temp_col = "T_max" if "T_max" in df.columns else "T_mean"
        if temp_col in df.columns:
            ax2.plot(cycles, df[temp_col].values, color="#FF7043", linewidth=2)
            ax2.axhline(y=45, color=self.colors["warning"], linestyle="--", alpha=0.7, label="45°C 警戒线")
            ax2.set_title("温度趋势")
            ax2.set_ylabel("温度 (°C)")
            ax2.legend(fontsize=8)
        ax2.grid(True, alpha=0.3)
        ax2.set_xlabel("循环次数")

        # 子图 3：电压趋势
        ax3 = axes[1, 0]
        if "V_mean" in df.columns:
            ax3.plot(cycles, df["V_mean"].values, color="#7B1FA2", linewidth=2)
            ax3.set_title("平均电压趋势")
            ax3.set_ylabel("电压 (V)")
        ax3.grid(True, alpha=0.3)
        ax3.set_xlabel("循环次数")

        # 子图 4：衰退速率
        ax4 = axes[1, 1]
        if "SOH" in df.columns and len(df) > 10:
            window = 10
            soh_arr = df["SOH"].values
            deg_rate = np.zeros(len(soh_arr))
            for i in range(window, len(soh_arr)):
                seg = soh_arr[i - window : i]
                deg_rate[i] = (seg[-1] - seg[0]) / (window - 1) if window > 1 else 0
            ax4.plot(cycles, deg_rate * 100, color=self.colors["rul"], linewidth=2)
            ax4.axhline(y=0, color="gray", linestyle="-", alpha=0.3)
            ax4.axhline(y=-0.5, color=self.colors["warning"], linestyle="--", alpha=0.7, label="警戒线")
            ax4.set_title(f"SOH 衰退速率 (滑动窗口={window})")
            ax4.set_ylabel("衰退速率 (%/循环)")
            ax4.legend(fontsize=8)
        ax4.grid(True, alpha=0.3)
        ax4.set_xlabel("循环次数")

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches="tight")
        return fig

    def plot_model_comparison(
        self,
        cycles: np.ndarray,
        soh: np.ndarray,
        model_predictions: Dict[str, np.ndarray],
        eol_threshold: float = 0.80,
        title: str = "多模型 SOH 预测对比",
        save_path: Optional[str] = None,
    ) -> plt.Figure:
        """
        绘制多模型对比图

        参数:
            cycles: 历史循环编号
            soh: 历史 SOH
            model_predictions: {模型名: 预测曲线数组}（已含外推）
            eol_threshold: EOL 阈值
            title: 图表标题
            save_path: 保存路径

        返回:
            matplotlib Figure 对象
        """
        fig, ax = plt.subplots(figsize=self.figsize, dpi=self.dpi)

        # 实测数据
        ax.plot(cycles, soh, "ko", markersize=4, alpha=0.6, label="实测数据", zorder=5)

        # 各模型预测
        color_list = ["#E91E63", "#9C27B0", "#FF9800", "#009688", "#F44336"]
        linestyles = ["-", "--", "-.", ":", "-"]

        for i, (model_name, pred) in enumerate(model_predictions.items()):
            color = color_list[i % len(color_list)]
            ls = linestyles[i % len(linestyles)]
            lw = 2.5 if model_name == "ensemble" else 1.5
            ax.plot(
                np.linspace(1, len(pred), len(pred)), pred,
                linestyle=ls, color=color, linewidth=lw, label=f"{model_name}",
            )

        ax.axhline(y=eol_threshold, color=self.colors["warning"],
                   linestyle="--", linewidth=1.5, label=f"EOL 阈值 ({eol_threshold:.0%})")
        ax.set_xlabel("循环次数", fontsize=12)
        ax.set_ylabel("SOH", fontsize=12)
        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.legend(loc="upper right", fontsize=10)
        ax.set_ylim(0.7, 1.05)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches="tight")
        return fig

    def plot_rul_distribution(
        self,
        rul_samples: np.ndarray,
        current_rul: float,
        title: str = "RUL 概率分布",
        save_path: Optional[str] = None,
    ) -> plt.Figure:
        """
        绘制 RUL 概率分布图（贝叶斯后验）

        参数:
            rul_samples: 蒙特卡洛 RUL 样本数组
            current_rul: 当前 RUL 点估计
            title: 图表标题
            save_path: 保存路径

        返回:
            matplotlib Figure 对象
        """
        fig, ax = plt.subplots(figsize=self.figsize, dpi=self.dpi)

        ax.hist(
            rul_samples, bins=50, density=True, alpha=0.7,
            color=self.colors["rul"], edgecolor="white", label="RUL 样本分布",
        )

        # 标注均值
        mean_rul = float(np.mean(rul_samples))
        ax.axvline(x=mean_rul, color=self.colors["predicted"], linewidth=2, label=f"均值 = {mean_rul:.0f}")

        # 90% 置信区间
        lower = float(np.percentile(rul_samples, 5))
        upper = float(np.percentile(rul_samples, 95))
        ax.axvline(x=lower, color=self.colors["warning"], linewidth=1.5, linestyle="--",
                   label=f"90% CI: [{lower:.0f}, {upper:.0f}]")
        ax.axvline(x=upper, color=self.colors["warning"], linewidth=1.5, linestyle="--")

        ax.set_xlabel("剩余寿命 (循环)", fontsize=12)
        ax.set_ylabel("概率密度", fontsize=12)
        ax.set_title(title, fontsize=14, fontweight="bold")
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        if save_path:
            plt.savefig(save_path, dpi=self.dpi, bbox_inches="tight")
        return fig

    @staticmethod
    def close_all() -> None:
        """关闭所有图表"""
        plt.close("all")
