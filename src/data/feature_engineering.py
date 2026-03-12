"""
特征工程模块
从每个充放电循环的原始时间序列数据中提取循环级特征
支持不同容量规格的电池（归一化处理使得1.1Ah和280Ah的特征可比）
"""

import logging
from typing import Optional, Dict, List

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger(__name__)


class BatteryFeatureEngineer:
    """
    电池特征工程类
    提取电压、电流、温度、SOC、SOH等循环级特征
    并做归一化处理，消除不同容量规格的量纲差异
    """

    def __init__(self, nominal_capacity: float = 280.0):
        """
        初始化特征工程器

        参数:
            nominal_capacity: 电池额定容量（Ah），用于归一化电流为 C-rate
        """
        self.nominal_capacity = nominal_capacity
        self.scaler = StandardScaler()
        self._is_fitted = False

        # 特征列名
        self.feature_columns: List[str] = []

    def extract_features_from_cycle(
        self,
        cycle_ts: pd.DataFrame,
        cycle_number: int,
        voltage_col: str = "voltage",
        current_col: str = "current",
        temperature_col: str = "temperature",
        soc_col: str = "SOC",
        soh_col: str = "SOH",
        time_col: Optional[str] = "timestamp",
    ) -> Dict[str, float]:
        """
        从单个循环的时序数据中提取特征

        参数:
            cycle_ts: 单个循环的时序 DataFrame
            cycle_number: 循环编号
            voltage_col: 电压列名
            current_col: 电流列名
            temperature_col: 温度列名
            soc_col: SOC 列名
            soh_col: SOH 列名
            time_col: 时间戳列名（用于计算充放电时长）

        返回:
            特征字典
        """
        features = {"cycle_number": cycle_number}

        # ---- 电压特征 ----
        if voltage_col in cycle_ts.columns:
            v = cycle_ts[voltage_col].dropna().values
            if len(v) > 0:
                features["V_mean"] = float(np.mean(v))
                features["V_std"] = float(np.std(v))
                features["V_range"] = float(np.max(v) - np.min(v))
                features["V_min"] = float(np.min(v))
                features["V_max"] = float(np.max(v))
                # 中段斜率：取中间50%数据段的线性斜率
                if len(v) >= 4:
                    quarter = len(v) // 4
                    v_mid = v[quarter : 3 * quarter]
                    x_mid = np.arange(len(v_mid))
                    if len(v_mid) > 1:
                        coeffs = np.polyfit(x_mid, v_mid, 1)
                        features["V_mid_slope"] = float(coeffs[0])
                    else:
                        features["V_mid_slope"] = 0.0
                else:
                    features["V_mid_slope"] = 0.0

        # ---- 电流特征（C-rate归一化）----
        if current_col in cycle_ts.columns:
            i = cycle_ts[current_col].dropna().values
            if len(i) > 0:
                # 归一化为 C-rate（电流/额定容量）
                c_rate = i / self.nominal_capacity
                features["C_rate_mean"] = float(np.mean(np.abs(c_rate)))
                features["C_rate_std"] = float(np.std(c_rate))
                features["C_rate_max"] = float(np.max(np.abs(c_rate)))

        # ---- 温度特征 ----
        if temperature_col in cycle_ts.columns:
            t = cycle_ts[temperature_col].dropna().values
            if len(t) > 0:
                features["T_mean"] = float(np.mean(t))
                features["T_max"] = float(np.max(t))
                features["T_std"] = float(np.std(t))
                features["T_rise"] = float(np.max(t) - np.min(t))

        # ---- SOC 特征 ----
        if soc_col in cycle_ts.columns:
            soc = cycle_ts[soc_col].dropna().values
            if len(soc) > 0:
                soc_max = float(np.max(soc))
                soc_min = float(np.min(soc))
                features["SOC_max"] = soc_max
                features["SOC_min"] = soc_min
                features["SOC_range"] = soc_max - soc_min  # 放电深度 DOD

        # ---- 充放电时长特征 ----
        if time_col and time_col in cycle_ts.columns and current_col in cycle_ts.columns:
            ts = cycle_ts[time_col]
            curr = cycle_ts[current_col]
            if pd.api.types.is_datetime64_any_dtype(ts):
                ts_sec = (ts - ts.iloc[0]).dt.total_seconds().values
                charging_mask = curr.values > 0
                discharging_mask = curr.values < 0
                # 充电时长（秒）
                if charging_mask.sum() > 1:
                    t_chg = ts_sec[charging_mask]
                    features["charge_duration"] = float(t_chg[-1] - t_chg[0]) / 3600.0
                else:
                    features["charge_duration"] = 0.0
                # 放电时长（秒）
                if discharging_mask.sum() > 1:
                    t_dis = ts_sec[discharging_mask]
                    features["discharge_duration"] = float(t_dis[-1] - t_dis[0]) / 3600.0
                else:
                    features["discharge_duration"] = 0.0

        # ---- SOH 特征 ----
        if soh_col in cycle_ts.columns:
            soh_vals = cycle_ts[soh_col].dropna().values
            if len(soh_vals) > 0:
                features["SOH"] = float(soh_vals[-1])  # 取最后值

        return features

    def extract_features_from_cycle_summary(
        self,
        df: pd.DataFrame,
        soh_window: int = 10,
    ) -> pd.DataFrame:
        """
        从循环级摘要 DataFrame 中提取/计算衍生特征

        参数:
            df: 循环级摘要 DataFrame（每行一个循环）
            soh_window: 计算 dSOH_rate 的滑动窗口大小

        返回:
            增加了衍生特征的 DataFrame
        """
        df = df.copy()

        # ---- SOH 衍生特征 ----
        if "SOH" in df.columns:
            # dSOH：与上一循环的差
            df["dSOH"] = df["SOH"].diff().fillna(0.0)

            # dSOH_rate：滑动窗口内的平均衰退速率（每循环）
            df["dSOH_rate"] = (
                df["SOH"]
                .rolling(window=soh_window, min_periods=2)
                .apply(lambda x: (x.iloc[-1] - x.iloc[0]) / (len(x) - 1) if len(x) > 1 else 0.0)
            )
            df["dSOH_rate"] = df["dSOH_rate"].fillna(0.0)

        # ---- 电压衍生特征 ----
        if "V_mean" in df.columns:
            df["V_trend"] = df["V_mean"].diff().fillna(0.0)

        # ---- 温度衍生特征 ----
        if "T_mean" in df.columns:
            df["T_trend"] = df["T_mean"].diff().fillna(0.0)

        logger.debug(f"特征提取完成，共 {len(df)} 行，{len(df.columns)} 个特征")
        return df

    def extract_features_batch(
        self,
        cycles_dict: Dict[int, pd.DataFrame],
        soh_window: int = 10,
        **extract_kwargs,
    ) -> pd.DataFrame:
        """
        批量从多个循环的时序数据中提取特征

        参数:
            cycles_dict: {循环编号: 时序 DataFrame}
            soh_window: SOH 滑动窗口大小
            **extract_kwargs: 传递给 extract_features_from_cycle 的参数

        返回:
            循环级特征 DataFrame
        """
        records = []
        for cycle_id in sorted(cycles_dict.keys()):
            cycle_ts = cycles_dict[cycle_id]
            feat = self.extract_features_from_cycle(
                cycle_ts, cycle_id, **extract_kwargs
            )
            records.append(feat)

        if not records:
            return pd.DataFrame()

        df = pd.DataFrame(records).sort_values("cycle_number").reset_index(drop=True)
        df = self.extract_features_from_cycle_summary(df, soh_window=soh_window)
        return df

    def fit_scaler(self, df: pd.DataFrame, exclude_cols: Optional[List[str]] = None) -> "BatteryFeatureEngineer":
        """
        在特征 DataFrame 上拟合归一化器（StandardScaler）

        参数:
            df: 特征 DataFrame
            exclude_cols: 不参与归一化的列（如 cycle_number、SOH）

        返回:
            self
        """
        if exclude_cols is None:
            exclude_cols = ["cycle_number", "SOH", "dSOH", "dSOH_rate"]

        self.feature_columns = [c for c in df.columns if c not in exclude_cols]
        feature_data = df[self.feature_columns].fillna(0.0)
        self.scaler.fit(feature_data)
        self._is_fitted = True
        logger.info(f"归一化器拟合完成，特征列: {self.feature_columns}")
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        对特征 DataFrame 进行归一化变换

        参数:
            df: 特征 DataFrame

        返回:
            归一化后的 DataFrame（仅特征列被归一化）
        """
        if not self._is_fitted:
            raise RuntimeError("请先调用 fit_scaler() 拟合归一化器")

        df_out = df.copy()
        feature_data = df_out[self.feature_columns].fillna(0.0)
        df_out[self.feature_columns] = self.scaler.transform(feature_data)
        return df_out

    def fit_transform(
        self,
        df: pd.DataFrame,
        exclude_cols: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """
        拟合并变换

        参数:
            df: 特征 DataFrame
            exclude_cols: 不参与归一化的列

        返回:
            归一化后的 DataFrame
        """
        self.fit_scaler(df, exclude_cols=exclude_cols)
        return self.transform(df)

    def create_sliding_window_features(
        self,
        df: pd.DataFrame,
        window_size: int = 10,
        target_col: str = "SOH",
        feature_cols: Optional[List[str]] = None,
    ) -> tuple:
        """
        使用滑动窗口构造时序样本（用于 LSTM 训练）

        参数:
            df: 特征 DataFrame（已按循环排序）
            window_size: 窗口大小
            target_col: 目标列（如 SOH 或 RUL）
            feature_cols: 使用的特征列（默认使用所有数值列）

        返回:
            (X, y)：X 形状 (n_samples, window_size, n_features)，y 形状 (n_samples,)
        """
        if feature_cols is None:
            feature_cols = [
                c for c in df.select_dtypes(include=[np.number]).columns
                if c not in ["cycle_number", target_col]
            ]

        data = df[feature_cols].fillna(0.0).values
        targets = df[target_col].fillna(0.0).values

        X, y = [], []
        for i in range(window_size, len(data)):
            X.append(data[i - window_size : i])
            y.append(targets[i])

        if not X:
            return np.array([]).reshape(0, window_size, len(feature_cols)), np.array([])

        return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)
