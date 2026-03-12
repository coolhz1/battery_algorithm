"""
异常检测模块
使用 Z-score 和滑动窗口检测 SOH 加速衰退、温升异常、电压异常等
"""

import logging
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class AnomalyEvent:
    """异常事件"""

    def __init__(
        self,
        cycle: int,
        anomaly_type: str,
        severity: str,
        description: str,
        value: float,
        threshold: float,
    ):
        self.cycle = cycle
        self.anomaly_type = anomaly_type
        self.severity = severity  # "warning" / "critical"
        self.description = description
        self.value = value
        self.threshold = threshold

    def to_dict(self) -> dict:
        return {
            "cycle": self.cycle,
            "type": self.anomaly_type,
            "severity": self.severity,
            "description": self.description,
            "value": self.value,
            "threshold": self.threshold,
        }

    def __repr__(self) -> str:
        return (
            f"AnomalyEvent(cycle={self.cycle}, type={self.anomaly_type}, "
            f"severity={self.severity}, value={self.value:.4f})"
        )


class AnomalyDetector:
    """
    电池异常检测器
    支持 Z-score 异常检测和滑动窗口规则检测
    """

    def __init__(
        self,
        zscore_threshold: float = 3.0,
        window_size: int = 10,
        soh_rapid_degradation_threshold: float = 0.005,
        temperature_anomaly_threshold: float = 45.0,
        temperature_rise_threshold: float = 10.0,
        voltage_anomaly_threshold: float = 0.1,
    ):
        """
        初始化异常检测器

        参数:
            zscore_threshold: Z-score 阈值（超过此值视为异常）
            window_size: 滑动窗口大小
            soh_rapid_degradation_threshold: SOH 快速衰退阈值（每循环）
            temperature_anomaly_threshold: 温度异常阈值（°C）
            temperature_rise_threshold: 温升阈值（°C/循环）
            voltage_anomaly_threshold: 电压异常阈值（相对偏差）
        """
        self.zscore_threshold = zscore_threshold
        self.window_size = window_size
        self.soh_rapid_degradation_threshold = soh_rapid_degradation_threshold
        self.temperature_anomaly_threshold = temperature_anomaly_threshold
        self.temperature_rise_threshold = temperature_rise_threshold
        self.voltage_anomaly_threshold = voltage_anomaly_threshold

        self.anomaly_events: List[AnomalyEvent] = []

    def detect_zscore_anomalies(
        self,
        cycles: np.ndarray,
        values: np.ndarray,
        feature_name: str = "feature",
    ) -> List[AnomalyEvent]:
        """
        使用 Z-score 滑动窗口检测异常点

        参数:
            cycles: 循环编号数组
            values: 特征值数组
            feature_name: 特征名称

        返回:
            检测到的异常事件列表
        """
        anomalies = []
        n = len(values)

        for i in range(self.window_size, n):
            window = values[i - self.window_size : i]
            mu = float(np.mean(window))
            sigma = float(np.std(window))

            if sigma < 1e-8:
                continue

            z_score = abs(values[i] - mu) / sigma

            if z_score > self.zscore_threshold:
                severity = "critical" if z_score > self.zscore_threshold * 1.5 else "warning"
                event = AnomalyEvent(
                    cycle=int(cycles[i]),
                    anomaly_type=f"{feature_name}_zscore",
                    severity=severity,
                    description=f"{feature_name} Z-score 异常: {z_score:.2f} (阈值 {self.zscore_threshold})",
                    value=float(values[i]),
                    threshold=self.zscore_threshold,
                )
                anomalies.append(event)

        return anomalies

    def detect_soh_anomalies(
        self,
        cycles: np.ndarray,
        soh: np.ndarray,
    ) -> List[AnomalyEvent]:
        """
        检测 SOH 异常（快速衰退和 Z-score 突变）

        参数:
            cycles: 循环编号数组
            soh: SOH 数组

        返回:
            异常事件列表
        """
        anomalies = []

        # Z-score 检测
        anomalies.extend(self.detect_zscore_anomalies(cycles, soh, "SOH"))

        # 滑动窗口衰退速率检测
        for i in range(self.window_size, len(soh)):
            window_cycles = cycles[i - self.window_size : i]
            window_soh = soh[i - self.window_size : i]

            if len(window_cycles) < 2:
                continue

            delta_cycles = float(window_cycles[-1] - window_cycles[0])
            if delta_cycles == 0:
                continue

            rate = (float(window_soh[-1]) - float(window_soh[0])) / delta_cycles

            if rate < -self.soh_rapid_degradation_threshold:
                severity = "critical" if rate < -self.soh_rapid_degradation_threshold * 2 else "warning"
                event = AnomalyEvent(
                    cycle=int(cycles[i]),
                    anomaly_type="soh_rapid_degradation",
                    severity=severity,
                    description=(
                        f"SOH 快速衰退: {rate:.4f}/循环 "
                        f"(阈值 -{self.soh_rapid_degradation_threshold:.4f}/循环)"
                    ),
                    value=float(rate),
                    threshold=-self.soh_rapid_degradation_threshold,
                )
                anomalies.append(event)

        # 去重（同一循环只保留一个事件）
        seen_cycles = set()
        unique_anomalies = []
        for event in anomalies:
            if event.cycle not in seen_cycles:
                seen_cycles.add(event.cycle)
                unique_anomalies.append(event)

        return unique_anomalies

    def detect_temperature_anomalies(
        self,
        cycles: np.ndarray,
        temperatures: np.ndarray,
    ) -> List[AnomalyEvent]:
        """
        检测温度异常（过高温度和快速温升）

        参数:
            cycles: 循环编号数组
            temperatures: 温度数组（°C）

        返回:
            异常事件列表
        """
        anomalies = []

        # 绝对阈值检测
        for i, (cycle, temp) in enumerate(zip(cycles, temperatures)):
            if temp > self.temperature_anomaly_threshold:
                severity = "critical" if temp > self.temperature_anomaly_threshold + 10 else "warning"
                event = AnomalyEvent(
                    cycle=int(cycle),
                    anomaly_type="high_temperature",
                    severity=severity,
                    description=(
                        f"温度过高: {temp:.1f}°C (阈值 {self.temperature_anomaly_threshold}°C)"
                    ),
                    value=float(temp),
                    threshold=self.temperature_anomaly_threshold,
                )
                anomalies.append(event)

        # 温升速率检测（滑动窗口）
        for i in range(1, len(temperatures)):
            delta_cycles = float(cycles[i] - cycles[i - 1])
            if delta_cycles == 0:
                continue
            delta_temp = (float(temperatures[i]) - float(temperatures[i - 1])) / delta_cycles
            if delta_temp > self.temperature_rise_threshold:
                event = AnomalyEvent(
                    cycle=int(cycles[i]),
                    anomaly_type="rapid_temperature_rise",
                    severity="warning",
                    description=(
                        f"温升异常: {delta_temp:.2f}°C/循环 "
                        f"(阈值 {self.temperature_rise_threshold}°C/循环)"
                    ),
                    value=float(delta_temp),
                    threshold=self.temperature_rise_threshold,
                )
                anomalies.append(event)

        # Z-score 检测
        anomalies.extend(self.detect_zscore_anomalies(cycles, temperatures, "temperature"))

        return anomalies

    def detect_voltage_anomalies(
        self,
        cycles: np.ndarray,
        voltages: np.ndarray,
    ) -> List[AnomalyEvent]:
        """
        检测电压异常

        参数:
            cycles: 循环编号数组
            voltages: 电压数组（V）

        返回:
            异常事件列表
        """
        anomalies = []

        # Z-score 检测
        anomalies.extend(self.detect_zscore_anomalies(cycles, voltages, "voltage"))

        # 相对偏差检测
        if len(voltages) > 0:
            v_mean = np.mean(voltages)
            for i, (cycle, v) in enumerate(zip(cycles, voltages)):
                if v_mean > 0:
                    rel_dev = abs(v - v_mean) / v_mean
                    if rel_dev > self.voltage_anomaly_threshold:
                        event = AnomalyEvent(
                            cycle=int(cycle),
                            anomaly_type="voltage_anomaly",
                            severity="warning",
                            description=(
                                f"电压异常: {v:.3f}V (偏差 {rel_dev:.1%}, "
                                f"阈值 {self.voltage_anomaly_threshold:.1%})"
                            ),
                            value=float(v),
                            threshold=self.voltage_anomaly_threshold,
                        )
                        anomalies.append(event)

        return anomalies

    def detect_all(self, df: pd.DataFrame) -> List[AnomalyEvent]:
        """
        对 DataFrame 执行全量异常检测

        参数:
            df: 循环级 DataFrame，需包含 cycle_number 列

        返回:
            所有检测到的异常事件列表
        """
        all_anomalies = []
        cycles = df["cycle_number"].values if "cycle_number" in df.columns else np.arange(len(df))

        if "SOH" in df.columns:
            all_anomalies.extend(
                self.detect_soh_anomalies(cycles, df["SOH"].values)
            )

        if "T_max" in df.columns:
            all_anomalies.extend(
                self.detect_temperature_anomalies(cycles, df["T_max"].values)
            )
        elif "T_mean" in df.columns:
            all_anomalies.extend(
                self.detect_temperature_anomalies(cycles, df["T_mean"].values)
            )

        if "V_mean" in df.columns:
            all_anomalies.extend(
                self.detect_voltage_anomalies(cycles, df["V_mean"].values)
            )

        self.anomaly_events = all_anomalies
        logger.info(f"异常检测完成，共发现 {len(all_anomalies)} 个异常事件")
        return all_anomalies

    def get_anomaly_report(self) -> pd.DataFrame:
        """
        获取异常报告 DataFrame

        返回:
            异常事件 DataFrame
        """
        if not self.anomaly_events:
            return pd.DataFrame()

        return pd.DataFrame([e.to_dict() for e in self.anomaly_events])

    def get_critical_anomalies(self) -> List[AnomalyEvent]:
        """获取所有严重级别的异常"""
        return [e for e in self.anomaly_events if e.severity == "critical"]

    def summarize(self) -> Dict[str, int]:
        """
        返回异常统计摘要

        返回:
            {异常类型: 数量}
        """
        summary: Dict[str, int] = {}
        for event in self.anomaly_events:
            summary[event.anomaly_type] = summary.get(event.anomaly_type, 0) + 1
        return summary
