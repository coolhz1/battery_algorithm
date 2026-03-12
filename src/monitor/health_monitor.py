"""
实时健康监控模块
从实时数据中提取健康指标，追踪健康趋势，计算衰退速率
"""

import logging
from collections import deque
from typing import Dict, List, Optional, Tuple
from datetime import datetime

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class HealthIndicator:
    """单个健康指标的封装"""

    def __init__(self, name: str, unit: str = "", normal_range: Optional[Tuple[float, float]] = None):
        self.name = name
        self.unit = unit
        self.normal_range = normal_range
        self.history: List[Tuple[int, float]] = []  # (cycle, value)

    def add_value(self, cycle: int, value: float) -> None:
        self.history.append((cycle, value))

    @property
    def current_value(self) -> Optional[float]:
        if self.history:
            return self.history[-1][1]
        return None

    @property
    def is_normal(self) -> Optional[bool]:
        if self.current_value is None or self.normal_range is None:
            return None
        return self.normal_range[0] <= self.current_value <= self.normal_range[1]

    def get_trend(self, window: int = 10) -> Optional[float]:
        """计算最近 window 个点的趋势斜率"""
        if len(self.history) < 2:
            return None
        recent = self.history[-window:]
        cycles = np.array([r[0] for r in recent], dtype=float)
        values = np.array([r[1] for r in recent], dtype=float)
        if len(cycles) < 2:
            return None
        slope = np.polyfit(cycles, values, 1)[0]
        return float(slope)


class BatteryHealthMonitor:
    """
    电池健康监控器
    实时追踪健康状态指标，计算衰退速率，输出健康摘要
    """

    def __init__(
        self,
        nominal_capacity: float = 280.0,
        eol_threshold: float = 0.80,
        history_window: int = 100,
    ):
        """
        初始化健康监控器

        参数:
            nominal_capacity: 电池额定容量（Ah）
            eol_threshold: EOL SOH 阈值
            history_window: 历史数据窗口大小
        """
        self.nominal_capacity = nominal_capacity
        self.eol_threshold = eol_threshold
        self.history_window = history_window

        # 健康指标
        self.indicators: Dict[str, HealthIndicator] = {
            "SOH": HealthIndicator("健康状态", "%", (eol_threshold, 1.05)),
            "capacity": HealthIndicator("实际容量", "Ah", (eol_threshold * nominal_capacity, nominal_capacity * 1.05)),
            "internal_resistance": HealthIndicator("内阻", "mΩ"),
            "T_max": HealthIndicator("最高温度", "°C", (0, 45)),
            "V_mean": HealthIndicator("平均电压", "V", (3.0, 3.4)),
            "degradation_rate": HealthIndicator("衰退速率", "%/循环"),
        }

        # 循环历史
        self._cycle_data: deque = deque(maxlen=history_window)
        self._monthly_degradation: List[float] = []

        # 当前状态
        self.current_cycle: int = 0
        self.current_soh: float = 1.0
        self.start_time: Optional[datetime] = None

    def update(
        self,
        cycle: int,
        soh: Optional[float] = None,
        voltage: Optional[float] = None,
        temperature: Optional[float] = None,
        current: Optional[float] = None,
        capacity: Optional[float] = None,
        internal_resistance: Optional[float] = None,
        timestamp: Optional[datetime] = None,
    ) -> Dict[str, float]:
        """
        更新健康指标

        参数:
            cycle: 当前循环编号
            soh: 当前 SOH 值
            voltage: 平均电压（V）
            temperature: 最高温度（°C）
            current: 电流（A）
            capacity: 实际容量（Ah）
            internal_resistance: 内阻（mΩ）
            timestamp: 时间戳

        返回:
            当前健康指标摘要
        """
        self.current_cycle = cycle

        # 记录 SOH
        if soh is not None:
            self.current_soh = soh
            self.indicators["SOH"].add_value(cycle, soh)

        # 记录容量
        if capacity is not None:
            self.indicators["capacity"].add_value(cycle, capacity)
        elif soh is not None:
            self.indicators["capacity"].add_value(cycle, soh * self.nominal_capacity)

        # 记录温度
        if temperature is not None:
            self.indicators["T_max"].add_value(cycle, temperature)

        # 记录电压
        if voltage is not None:
            self.indicators["V_mean"].add_value(cycle, voltage)

        # 记录内阻
        if internal_resistance is not None:
            self.indicators["internal_resistance"].add_value(cycle, internal_resistance)

        # 计算衰退速率
        soh_history = self.indicators["SOH"].history
        if len(soh_history) >= 5:
            rate = self._compute_degradation_rate(soh_history)
            if rate is not None:
                self.indicators["degradation_rate"].add_value(cycle, rate)

        # 存储循环数据
        record = {
            "cycle": cycle,
            "soh": soh,
            "voltage": voltage,
            "temperature": temperature,
            "current": current,
            "capacity": capacity,
            "timestamp": timestamp,
        }
        self._cycle_data.append(record)

        if self.start_time is None and timestamp is not None:
            self.start_time = timestamp

        return self.get_summary()

    def _compute_degradation_rate(
        self,
        soh_history: List[Tuple[int, float]],
        window: int = 10,
    ) -> Optional[float]:
        """
        计算滑动窗口内的平均衰退速率（每循环）

        参数:
            soh_history: SOH 历史数据
            window: 滑动窗口大小

        返回:
            衰退速率（每循环 SOH 变化量，负数为衰退）
        """
        recent = soh_history[-window:]
        if len(recent) < 2:
            return None

        cycles = np.array([r[0] for r in recent], dtype=float)
        soh_vals = np.array([r[1] for r in recent], dtype=float)

        if cycles[-1] == cycles[0]:
            return None

        rate = (soh_vals[-1] - soh_vals[0]) / (cycles[-1] - cycles[0])
        return float(rate)

    def get_summary(self) -> Dict[str, float]:
        """
        获取当前健康状态摘要

        返回:
            健康指标摘要字典
        """
        summary = {
            "current_cycle": self.current_cycle,
            "current_soh": self.current_soh,
            "soh_percentage": self.current_soh * 100,
        }

        for name, indicator in self.indicators.items():
            if indicator.current_value is not None:
                summary[name] = indicator.current_value
                summary[f"{name}_normal"] = indicator.is_normal

        # 剩余寿命估算（基于当前衰退速率）
        deg_rate = self.indicators["degradation_rate"].current_value
        if deg_rate is not None and deg_rate < 0:
            remaining_soh = self.current_soh - self.eol_threshold
            cycles_to_eol = remaining_soh / abs(deg_rate)
            summary["estimated_rul_cycles"] = float(cycles_to_eol)
        else:
            summary["estimated_rul_cycles"] = None

        return summary

    def get_soh_series(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        获取 SOH 历史序列

        返回:
            (cycles, soh_values)
        """
        history = self.indicators["SOH"].history
        if not history:
            return np.array([]), np.array([])

        cycles = np.array([h[0] for h in history])
        soh_vals = np.array([h[1] for h in history])
        return cycles, soh_vals

    def get_degradation_rate_monthly(self, cycles_per_month: float = 30.0) -> Optional[float]:
        """
        计算月衰退速率

        参数:
            cycles_per_month: 每月循环次数

        返回:
            月衰退速率（SOH %/月）
        """
        deg_rate = self.indicators["degradation_rate"].current_value
        if deg_rate is None:
            return None
        return float(deg_rate * cycles_per_month * 100)  # 转换为百分比/月

    def get_health_report(self) -> Dict:
        """
        生成健康报告

        返回:
            包含健康状态、趋势、建议的报告字典
        """
        summary = self.get_summary()
        cycles, soh_vals = self.get_soh_series()

        # 衰退趋势
        soh_trend = self.indicators["SOH"].get_trend(window=20)

        # 温度趋势
        temp_trend = self.indicators["T_max"].get_trend(window=20)

        # 健康等级评估
        if self.current_soh >= 0.95:
            health_grade = "优秀"
        elif self.current_soh >= 0.90:
            health_grade = "良好"
        elif self.current_soh >= 0.85:
            health_grade = "一般"
        elif self.current_soh >= self.eol_threshold:
            health_grade = "注意"
        else:
            health_grade = "已到EOL"

        return {
            "health_grade": health_grade,
            "current_cycle": self.current_cycle,
            "current_soh": float(self.current_soh),
            "soh_trend_per_cycle": float(soh_trend) if soh_trend else None,
            "temperature_trend": float(temp_trend) if temp_trend else None,
            "estimated_rul": summary.get("estimated_rul_cycles"),
            "monthly_degradation_pct": self.get_degradation_rate_monthly(),
            "warnings": self._generate_warnings(),
        }

    def _generate_warnings(self) -> List[str]:
        """生成健康警告列表"""
        warnings = []

        # SOH 接近 EOL
        if self.current_soh <= self.eol_threshold + 0.05:
            warnings.append(f"警告：SOH ({self.current_soh:.1%}) 接近 EOL 阈值 ({self.eol_threshold:.1%})")

        # 温度过高
        temp = self.indicators["T_max"].current_value
        if temp is not None and temp > 45:
            warnings.append(f"警告：最高温度 ({temp:.1f}°C) 超过安全阈值 (45°C)")

        # 衰退速率过快
        deg_rate = self.indicators["degradation_rate"].current_value
        if deg_rate is not None and deg_rate < -0.005:
            warnings.append(f"警告：SOH 衰退速率异常 ({deg_rate:.4f}/循环)，建议检查")

        return warnings

    def to_dataframe(self) -> pd.DataFrame:
        """将历史数据转换为 DataFrame"""
        records = list(self._cycle_data)
        if not records:
            return pd.DataFrame()
        return pd.DataFrame(records)
