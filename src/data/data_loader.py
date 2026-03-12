"""
数据加载模块
支持从 CSV、JSON 和数据库加载电池循环数据
"""

import os
import json
import logging
from typing import Optional, Dict, Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class BatteryDataLoader:
    """
    电池数据加载器
    支持 CSV、JSON 格式的电池循环数据加载
    """

    # 默认列名映射
    DEFAULT_COLUMNS = {
        "timestamp": "timestamp",
        "cycle_number": "cycle_number",
        "voltage": "voltage",
        "current": "current",
        "temperature": "temperature",
        "soc": "SOC",
        "soh": "SOH",
    }

    def __init__(
        self,
        nominal_capacity: float = 280.0,
        column_mapping: Optional[Dict[str, str]] = None,
    ):
        """
        初始化数据加载器

        参数:
            nominal_capacity: 电池额定容量（Ah），默认 280 Ah
            column_mapping: 列名映射，用于处理不同数据源的列名差异
        """
        self.nominal_capacity = nominal_capacity
        self.col = {**self.DEFAULT_COLUMNS}
        if column_mapping:
            self.col.update(column_mapping)

    def load_csv(
        self,
        filepath: str,
        parse_dates: bool = True,
        **kwargs,
    ) -> pd.DataFrame:
        """
        从 CSV 文件加载数据

        参数:
            filepath: CSV 文件路径
            parse_dates: 是否解析日期列
            **kwargs: 传递给 pd.read_csv 的其他参数

        返回:
            标准化后的 DataFrame
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"找不到文件: {filepath}")

        logger.info(f"从 CSV 加载数据: {filepath}")
        df = pd.read_csv(filepath, **kwargs)

        if parse_dates and self.col["timestamp"] in df.columns:
            df[self.col["timestamp"]] = pd.to_datetime(
                df[self.col["timestamp"]], errors="coerce"
            )

        df = self._validate_and_clean(df)
        logger.info(f"加载完成：{len(df)} 行数据，循环数: {df[self.col['cycle_number']].nunique()}")
        return df

    def load_json(self, filepath: str) -> pd.DataFrame:
        """
        从 JSON 文件加载数据

        参数:
            filepath: JSON 文件路径

        返回:
            标准化后的 DataFrame
        """
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"找不到文件: {filepath}")

        logger.info(f"从 JSON 加载数据: {filepath}")
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)

        if isinstance(data, list):
            df = pd.DataFrame(data)
        elif isinstance(data, dict):
            # 支持 {"cycles": [...]} 格式
            if "cycles" in data:
                df = pd.DataFrame(data["cycles"])
            else:
                df = pd.DataFrame([data])
        else:
            raise ValueError(f"不支持的 JSON 格式: {type(data)}")

        df = self._validate_and_clean(df)
        logger.info(f"加载完成：{len(df)} 行数据")
        return df

    def load_cycle_summary(self, filepath: str, file_format: str = "csv") -> pd.DataFrame:
        """
        加载循环级摘要数据（每行代表一个充放电循环）

        参数:
            filepath: 文件路径
            file_format: 文件格式 ('csv' 或 'json')

        返回:
            循环级 DataFrame
        """
        if file_format == "csv":
            df = self.load_csv(filepath)
        elif file_format == "json":
            df = self.load_json(filepath)
        else:
            raise ValueError(f"不支持的文件格式: {file_format}，仅支持 'csv' 和 'json'")

        return df

    def load_timeseries(
        self,
        filepath: str,
        file_format: str = "csv",
    ) -> Dict[int, pd.DataFrame]:
        """
        加载时序数据，按循环编号分组

        参数:
            filepath: 文件路径
            file_format: 文件格式

        返回:
            字典 {循环编号: 该循环的时序 DataFrame}
        """
        if file_format == "csv":
            df = self.load_csv(filepath)
        elif file_format == "json":
            df = self.load_json(filepath)
        else:
            raise ValueError(f"不支持的文件格式: {file_format}")

        cycle_col = self.col["cycle_number"]
        if cycle_col not in df.columns:
            raise KeyError(f"找不到循环编号列: {cycle_col}")

        cycles = {}
        for cycle_id, group in df.groupby(cycle_col):
            cycles[int(cycle_id)] = group.reset_index(drop=True)

        logger.info(f"时序数据加载完成，共 {len(cycles)} 个循环")
        return cycles

    def create_cycle_summary_from_timeseries(
        self,
        timeseries_dict: Dict[int, pd.DataFrame],
    ) -> pd.DataFrame:
        """
        从时序数据字典生成循环级摘要

        参数:
            timeseries_dict: {循环编号: 时序 DataFrame}

        返回:
            循环级摘要 DataFrame
        """
        records = []
        for cycle_id, ts in sorted(timeseries_dict.items()):
            record = {self.col["cycle_number"]: cycle_id}

            # 电压统计
            if self.col["voltage"] in ts.columns:
                record["V_mean"] = ts[self.col["voltage"]].mean()
                record["V_std"] = ts[self.col["voltage"]].std()
                record["V_min"] = ts[self.col["voltage"]].min()
                record["V_max"] = ts[self.col["voltage"]].max()

            # 电流统计
            if self.col["current"] in ts.columns:
                record["I_mean"] = ts[self.col["current"]].mean()
                record["I_std"] = ts[self.col["current"]].std()
                record["I_max"] = ts[self.col["current"]].max()

            # 温度统计
            if self.col["temperature"] in ts.columns:
                record["T_mean"] = ts[self.col["temperature"]].mean()
                record["T_max"] = ts[self.col["temperature"]].max()
                record["T_min"] = ts[self.col["temperature"]].min()

            # SOC 统计
            if self.col["soc"] in ts.columns:
                record["SOC_max"] = ts[self.col["soc"]].max()
                record["SOC_min"] = ts[self.col["soc"]].min()
                record[self.col["soc"]] = ts[self.col["soc"]].mean()

            # SOH（取最后一个值）
            if self.col["soh"] in ts.columns:
                record[self.col["soh"]] = ts[self.col["soh"]].iloc[-1]

            records.append(record)

        df = pd.DataFrame(records)
        return df

    def _validate_and_clean(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        数据验证和清洗

        参数:
            df: 原始 DataFrame

        返回:
            清洗后的 DataFrame
        """
        # 删除全空行
        df = df.dropna(how="all")

        # 对 SOH 进行范围检查（0~1 或 0~100%）
        soh_col = self.col["soh"]
        if soh_col in df.columns:
            soh_values = df[soh_col].dropna()
            if len(soh_values) > 0:
                if soh_values.max() > 1.5:
                    # 百分比形式，转换为小数
                    logger.info("SOH 值为百分比格式，自动转换为小数形式")
                    df[soh_col] = df[soh_col] / 100.0
                # 过滤掉明显异常值
                df = df[
                    (df[soh_col].isna()) | ((df[soh_col] >= 0.5) & (df[soh_col] <= 1.05))
                ]

        # 对 SOC 进行范围检查
        soc_col = self.col["soc"]
        if soc_col in df.columns:
            soc_values = df[soc_col].dropna()
            if len(soc_values) > 0 and soc_values.max() > 1.5:
                logger.info("SOC 值为百分比格式，自动转换为小数形式")
                df[soc_col] = df[soc_col] / 100.0

        # 按循环编号排序
        cycle_col = self.col["cycle_number"]
        if cycle_col in df.columns:
            df = df.sort_values(cycle_col).reset_index(drop=True)

        return df

    def get_soh_series(self, df: pd.DataFrame) -> pd.Series:
        """
        获取 SOH 时间序列（以循环编号为索引）

        参数:
            df: 循环级 DataFrame

        返回:
            以循环编号为索引的 SOH 序列
        """
        cycle_col = self.col["cycle_number"]
        soh_col = self.col["soh"]

        if soh_col not in df.columns:
            raise KeyError(f"找不到 SOH 列: {soh_col}")

        soh = df.set_index(cycle_col)[soh_col].dropna()
        return soh

    @staticmethod
    def generate_mock_data(
        n_cycles: int = 500,
        nominal_capacity: float = 280.0,
        initial_soh: float = 1.0,
        degradation_rate: float = 0.00015,
        noise_level: float = 0.002,
        seed: int = 42,
    ) -> pd.DataFrame:
        """
        生成模拟循环级数据（用于测试和演示）

        参数:
            n_cycles: 循环数量
            nominal_capacity: 额定容量 (Ah)
            initial_soh: 初始 SOH
            degradation_rate: 每循环 SOH 衰退率
            noise_level: 噪声水平
            seed: 随机种子

        返回:
            模拟循环级 DataFrame
        """
        rng = np.random.default_rng(seed)
        cycles = np.arange(1, n_cycles + 1)

        # SOH 衰退：线性 + 轻微加速（后期）
        soh = initial_soh - degradation_rate * cycles - 0.00005e-4 * cycles**2
        soh += rng.normal(0, noise_level, n_cycles)
        soh = np.clip(soh, 0.7, 1.0)

        # 电压特征
        v_mean = 3.2 + 0.05 * soh + rng.normal(0, 0.01, n_cycles)
        v_std = 0.15 + rng.normal(0, 0.005, n_cycles)

        # 温度特征
        t_mean = 25.0 + 5.0 * (1 - soh) * 10 + rng.normal(0, 1.0, n_cycles)
        t_max = t_mean + rng.uniform(3, 8, n_cycles)

        # 电流特征（C-rate）
        c_rate_mean = 0.5 + rng.normal(0, 0.05, n_cycles)

        # SOC 特征
        soc_range = 0.8 + rng.normal(0, 0.02, n_cycles)
        soc_range = np.clip(soc_range, 0.6, 1.0)

        df = pd.DataFrame(
            {
                "cycle_number": cycles,
                "SOH": soh,
                "SOC": 0.5 + rng.normal(0, 0.05, n_cycles),
                "V_mean": v_mean,
                "V_std": v_std,
                "V_min": v_mean - v_std * 2,
                "V_max": v_mean + v_std * 2,
                "T_mean": t_mean,
                "T_max": t_max,
                "C_rate_mean": np.abs(c_rate_mean),
                "SOC_range": soc_range,
            }
        )

        return df
