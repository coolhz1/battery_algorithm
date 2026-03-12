"""
贝叶斯 RUL 估计模块
基于蒙特卡洛采样的贝叶斯 RUL 估计
内置大容量 LFP 储能电池行业先验
"""

import logging
from typing import Dict, Optional, Tuple

import numpy as np
from scipy import stats

logger = logging.getLogger(__name__)


# 大容量 LFP 储能电池行业先验参数
# 来源：行业经验，CATL/比亚迪/亿纬锂能等主流供应商数据
INDUSTRY_PRIORS = {
    "lfp_280ah": {
        "eol_cycle_mean": 4500.0,   # 典型 EOL 循环数均值
        "eol_cycle_std": 500.0,     # EOL 循环数标准差
        "degradation_rate_mean": 0.00018,  # 每循环平均衰退率
        "degradation_rate_std": 0.00003,   # 衰退率标准差
    },
    "lfp_240ah": {
        "eol_cycle_mean": 4500.0,
        "eol_cycle_std": 500.0,
        "degradation_rate_mean": 0.00018,
        "degradation_rate_std": 0.00003,
    },
    "lfp_320ah": {
        "eol_cycle_mean": 4500.0,
        "eol_cycle_std": 500.0,
        "degradation_rate_mean": 0.00018,
        "degradation_rate_std": 0.00003,
    },
    # MIT LFP 公开数据集（小容量实验室电池，用于迁移学习预训练）
    "lfp_mit": {
        "eol_cycle_mean": 800.0,
        "eol_cycle_std": 200.0,
        "degradation_rate_mean": 0.001,
        "degradation_rate_std": 0.0003,
    },
}


class BayesianRULEstimator:
    """
    贝叶斯 RUL 估计器
    从先验分布出发，用观测数据更新后验，蒙特卡洛采样得到 RUL 概率分布
    """

    def __init__(
        self,
        battery_type: str = "lfp_280ah",
        eol_threshold: float = 0.80,
        n_samples: int = 10000,
        confidence_interval: float = 0.90,
        seed: int = 42,
    ):
        """
        初始化贝叶斯 RUL 估计器

        参数:
            battery_type: 电池类型，用于选择先验参数
            eol_threshold: EOL SOH 阈值
            n_samples: 蒙特卡洛采样数量
            confidence_interval: 置信区间（0.0~1.0）
            seed: 随机种子
        """
        self.battery_type = battery_type
        self.eol_threshold = eol_threshold
        self.n_samples = n_samples
        self.confidence_interval = confidence_interval
        self.rng = np.random.default_rng(seed)

        # 加载先验
        if battery_type not in INDUSTRY_PRIORS:
            logger.warning(
                f"未知电池类型 '{battery_type}'，使用 lfp_280ah 先验"
            )
            self.prior = INDUSTRY_PRIORS["lfp_280ah"]
        else:
            self.prior = INDUSTRY_PRIORS[battery_type]

        # 后验参数（初始等于先验）
        self.posterior_eol_mean = self.prior["eol_cycle_mean"]
        self.posterior_eol_std = self.prior["eol_cycle_std"]
        self.posterior_rate_mean = self.prior["degradation_rate_mean"]
        self.posterior_rate_std = self.prior["degradation_rate_std"]

        self._n_updates = 0

    def update_posterior(
        self,
        cycles: np.ndarray,
        soh: np.ndarray,
    ) -> None:
        """
        使用观测数据更新后验参数（贝叶斯更新）

        参数:
            cycles: 循环编号数组
            soh: SOH 观测数组
        """
        if len(cycles) < 2:
            return

        # 估计观测衰退率（用线性回归）
        obs_rate, obs_intercept = np.polyfit(cycles, soh, 1)
        obs_rate = abs(obs_rate)  # 取绝对值（衰退率为正数）

        # 贝叶斯更新衰退率（正态先验 + 正态似然）
        # 先验精度 = 1/sigma_prior^2，似然精度 = n/sigma_obs^2
        n = len(cycles)
        residuals = soh - (obs_rate * cycles + obs_intercept)
        sigma_obs = max(float(np.std(residuals)), 1e-6)

        prior_precision = 1.0 / (self.posterior_rate_std ** 2)
        likelihood_precision = n / (sigma_obs ** 2)
        posterior_precision = prior_precision + likelihood_precision

        self.posterior_rate_mean = (
            prior_precision * self.posterior_rate_mean
            + likelihood_precision * obs_rate
        ) / posterior_precision
        self.posterior_rate_std = 1.0 / np.sqrt(posterior_precision)

        # 从更新的衰退率估计 EOL 循环数
        current_soh = float(soh[-1])
        current_cycle = float(cycles[-1])

        if self.posterior_rate_mean > 0:
            cycles_to_eol = (current_soh - self.eol_threshold) / self.posterior_rate_mean
            eol_from_rate = current_cycle + cycles_to_eol

            # 更新 EOL 先验
            prior_eol_precision = 1.0 / (self.posterior_eol_std ** 2)
            eol_obs_std = self.posterior_eol_std * 0.5  # 观测不确定性
            likelihood_eol_precision = 1.0 / (eol_obs_std ** 2)
            posterior_eol_precision = prior_eol_precision + likelihood_eol_precision

            self.posterior_eol_mean = (
                prior_eol_precision * self.posterior_eol_mean
                + likelihood_eol_precision * eol_from_rate
            ) / posterior_eol_precision
            self.posterior_eol_std = 1.0 / np.sqrt(posterior_eol_precision)

        self._n_updates += 1
        logger.debug(
            f"贝叶斯更新 #{self._n_updates}: "
            f"后验 EOL = {self.posterior_eol_mean:.1f} ± {self.posterior_eol_std:.1f}"
        )

    def sample_rul(
        self,
        current_cycle: int,
        current_soh: float,
    ) -> np.ndarray:
        """
        蒙特卡洛采样 RUL 分布

        参数:
            current_cycle: 当前循环编号
            current_soh: 当前 SOH 值

        返回:
            RUL 样本数组（n_samples 个样本）
        """
        # 从后验 EOL 分布采样
        eol_samples = self.rng.normal(
            self.posterior_eol_mean,
            self.posterior_eol_std,
            self.n_samples,
        )

        # 确保 EOL > current_cycle（EOL 必须在未来）
        eol_samples = np.maximum(eol_samples, current_cycle + 1)

        # RUL = EOL - current_cycle
        rul_samples = eol_samples - current_cycle
        rul_samples = np.maximum(rul_samples, 0)

        return rul_samples

    def estimate_rul(
        self,
        current_cycle: int,
        current_soh: float,
        cycles: Optional[np.ndarray] = None,
        soh: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        """
        估计 RUL 及置信区间

        参数:
            current_cycle: 当前循环编号
            current_soh: 当前 SOH 值
            cycles: 历史循环编号（可选，用于更新后验）
            soh: 历史 SOH 数组（可选）

        返回:
            包含 RUL 统计的字典
        """
        # 如果提供了历史数据，先更新后验
        if cycles is not None and soh is not None and len(cycles) >= 2:
            self.update_posterior(cycles, soh)

        # 采样 RUL 分布
        rul_samples = self.sample_rul(current_cycle, current_soh)

        # 计算置信区间
        alpha = (1.0 - self.confidence_interval) / 2.0
        lower = float(np.percentile(rul_samples, alpha * 100))
        upper = float(np.percentile(rul_samples, (1 - alpha) * 100))
        median = float(np.median(rul_samples))
        mean = float(np.mean(rul_samples))

        return {
            "rul_mean": mean,
            "rul_median": median,
            "rul_lower": lower,
            "rul_upper": upper,
            "confidence_interval": self.confidence_interval,
            "posterior_eol_mean": float(self.posterior_eol_mean),
            "posterior_eol_std": float(self.posterior_eol_std),
            "n_updates": self._n_updates,
        }

    def get_rul_distribution(
        self,
        current_cycle: int,
        current_soh: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        获取 RUL 概率密度分布（用于可视化）

        参数:
            current_cycle: 当前循环编号
            current_soh: 当前 SOH 值

        返回:
            (rul_values, pdf_values)：RUL 值和对应的概率密度
        """
        rul_samples = self.sample_rul(current_cycle, current_soh)

        # 核密度估计
        from scipy.stats import gaussian_kde
        kde = gaussian_kde(rul_samples)
        rul_range = np.linspace(0, np.percentile(rul_samples, 99), 200)
        pdf = kde(rul_range)

        return rul_range, pdf

    def reset_to_prior(self) -> None:
        """将后验重置为先验（重新开始估计）"""
        self.posterior_eol_mean = self.prior["eol_cycle_mean"]
        self.posterior_eol_std = self.prior["eol_cycle_std"]
        self.posterior_rate_mean = self.prior["degradation_rate_mean"]
        self.posterior_rate_std = self.prior["degradation_rate_std"]
        self._n_updates = 0
        logger.info("后验已重置为先验分布")

    def set_custom_prior(
        self,
        eol_mean: float,
        eol_std: float,
        rate_mean: Optional[float] = None,
        rate_std: Optional[float] = None,
    ) -> None:
        """
        设置自定义先验参数

        参数:
            eol_mean: EOL 循环数均值
            eol_std: EOL 循环数标准差
            rate_mean: 衰退率均值（可选）
            rate_std: 衰退率标准差（可选）
        """
        self.posterior_eol_mean = eol_mean
        self.posterior_eol_std = eol_std
        if rate_mean is not None:
            self.posterior_rate_mean = rate_mean
        if rate_std is not None:
            self.posterior_rate_std = rate_std
        logger.info(f"自定义先验设置完成：EOL = {eol_mean:.1f} ± {eol_std:.1f}")
