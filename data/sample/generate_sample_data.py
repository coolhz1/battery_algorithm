"""
模拟280Ah LFP方形铝壳储能电池数据生成脚本
生成约500个循环的电压、电流、温度、SOC、SOH数据（循环级摘要）

运行方式：
    python generate_sample_data.py
"""

import os
import numpy as np
import pandas as pd

# ============================================================
# 参数设置
# ============================================================
NOMINAL_CAPACITY = 280.0    # 额定容量 (Ah)
N_CYCLES = 500              # 总循环数
INITIAL_SOH = 1.0           # 初始 SOH
EOL_THRESHOLD = 0.80        # EOL 阈值
SEED = 42

# 典型 280Ah LFP 每循环衰退率
DEGRADATION_RATE_MEAN = 0.00015   # 主要衰退（线性部分）
DEGRADATION_RATE_ACC = 2e-9       # 加速衰退（二次项）
NOISE_LEVEL = 0.0015


def generate_soh_curve(
    n_cycles: int,
    initial_soh: float,
    rate: float,
    acc: float,
    noise: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """生成 SOH 衰退曲线（线性 + 轻微加速 + 噪声）"""
    cycles = np.arange(1, n_cycles + 1)
    soh = initial_soh - rate * cycles - acc * cycles**2
    soh += rng.normal(0, noise, n_cycles)
    soh = np.clip(soh, EOL_THRESHOLD - 0.05, 1.02)
    return soh


def generate_cycle_summary(seed: int = SEED) -> pd.DataFrame:
    """
    生成循环级摘要数据（每行代表一个充放电循环）
    包含：cycle_number, SOH, SOC, V_mean, V_std, V_min, V_max,
          I_mean, T_mean, T_max, C_rate_mean, SOC_range

    返回:
        循环级 DataFrame
    """
    rng = np.random.default_rng(seed)
    cycles = np.arange(1, N_CYCLES + 1)

    # SOH 衰退曲线
    soh = generate_soh_curve(N_CYCLES, INITIAL_SOH, DEGRADATION_RATE_MEAN,
                              DEGRADATION_RATE_ACC, NOISE_LEVEL, rng)

    # 电压特征（LFP 典型电压平台 3.2~3.4V）
    v_mean = 3.28 + 0.04 * (soh - INITIAL_SOH) + rng.normal(0, 0.008, N_CYCLES)
    v_std  = 0.12 + 0.01 * (1 - soh) + rng.normal(0, 0.005, N_CYCLES)
    v_min  = v_mean - v_std * 2.5
    v_max  = v_mean + v_std * 1.5

    # 电流特征
    i_mean   = -rng.uniform(100, 160, N_CYCLES)   # 负值表示放电
    c_rate   = np.abs(i_mean) / NOMINAL_CAPACITY   # C-rate（约 0.35~0.57C）

    # 温度特征
    # 温度随 SOH 下降略微升高（内阻增大导致产热增加）
    t_ambient = 25.0 + 5.0 * np.sin(2 * np.pi * cycles / 365)  # 季节性变化
    t_rise    = 8.0 * (1 - soh) / (1 - EOL_THRESHOLD) + rng.normal(0, 1.0, N_CYCLES)
    t_mean    = t_ambient + t_rise + rng.normal(0, 0.8, N_CYCLES)
    t_max     = t_mean + rng.uniform(4, 10, N_CYCLES)

    # SOC 特征
    soc_range = 0.80 + 0.05 * soh + rng.normal(0, 0.02, N_CYCLES)  # DOD
    soc_range = np.clip(soc_range, 0.5, 1.0)
    soc_mean  = 0.5 + rng.normal(0, 0.03, N_CYCLES)

    # 充放电时长（小时）
    charge_duration    = soc_range * NOMINAL_CAPACITY * soh / (np.abs(i_mean) * 0.95)
    discharge_duration = soc_range * NOMINAL_CAPACITY * soh / np.abs(i_mean)

    df = pd.DataFrame(
        {
            "cycle_number":       cycles,
            "SOH":                np.round(soh, 5),
            "SOC":                np.round(soc_mean, 4),
            "V_mean":             np.round(v_mean, 4),
            "V_std":              np.round(np.abs(v_std), 4),
            "V_min":              np.round(v_min, 4),
            "V_max":              np.round(v_max, 4),
            "I_mean":             np.round(i_mean, 2),
            "C_rate_mean":        np.round(c_rate, 4),
            "T_mean":             np.round(t_mean, 2),
            "T_max":              np.round(t_max, 2),
            "SOC_range":          np.round(soc_range, 4),
            "charge_duration":    np.round(charge_duration, 3),
            "discharge_duration": np.round(discharge_duration, 3),
        }
    )

    return df


def generate_timeseries_sample(cycle_number: int, soh: float, seed: int = 0) -> pd.DataFrame:
    """
    生成单个循环的时序数据（模拟充放电过程）

    参数:
        cycle_number: 循环编号
        soh: 当前 SOH
        seed: 随机种子

    返回:
        时序 DataFrame
    """
    rng = np.random.default_rng(seed)
    n_points = 200  # 每个循环的数据点数

    # 充电阶段（前半段）：CC-CV
    t_charge = np.linspace(0, 3600, n_points // 2)  # 秒
    v_charge = 3.2 + 0.4 * (t_charge / 3600) + rng.normal(0, 0.01, n_points // 2)
    i_charge = np.where(
        t_charge < 3000, 140.0, 140.0 * np.exp(-(t_charge - 3000) / 300)
    ) + rng.normal(0, 2, n_points // 2)
    soc_charge = 0.2 + 0.8 * (t_charge / 3600)
    t_temp_charge = 26 + 4 * (t_charge / 3600) + rng.normal(0, 0.3, n_points // 2)

    # 放电阶段（后半段）
    t_discharge = np.linspace(3600, 7200, n_points // 2)
    v_discharge = 3.6 - 0.5 * ((t_discharge - 3600) / 3600) * soh + rng.normal(0, 0.01, n_points // 2)
    i_discharge = -140.0 + rng.normal(0, 2, n_points // 2)
    soc_discharge = 1.0 - ((t_discharge - 3600) / 3600)
    t_temp_discharge = 28 + 2 * ((t_discharge - 3600) / 3600) + rng.normal(0, 0.3, n_points // 2)

    timestamps = np.concatenate([t_charge, t_discharge])
    voltages = np.concatenate([v_charge, v_discharge])
    currents = np.concatenate([i_charge, i_discharge])
    soc_vals = np.concatenate([soc_charge, soc_discharge])
    temperatures = np.concatenate([t_temp_charge, t_temp_discharge])

    soh_vals = np.full(n_points, soh)

    df = pd.DataFrame(
        {
            "cycle_number": cycle_number,
            "time_seconds": np.round(timestamps, 1),
            "voltage": np.round(voltages, 4),
            "current": np.round(currents, 2),
            "SOC": np.round(np.clip(soc_vals, 0, 1), 4),
            "temperature": np.round(temperatures, 2),
            "SOH": np.round(soh_vals, 5),
        }
    )

    return df


def main():
    """生成并保存样本数据"""
    # 确定输出路径
    output_dir = os.path.dirname(os.path.abspath(__file__))

    print("=" * 60)
    print("  模拟 280Ah LFP 储能电池数据生成器")
    print("=" * 60)

    # 生成循环级摘要
    print(f"\n[1/2] 生成 {N_CYCLES} 个循环的摘要数据...")
    df_summary = generate_cycle_summary()

    final_soh = df_summary["SOH"].iloc[-1]
    print(f"      初始 SOH: {df_summary['SOH'].iloc[0]:.4f}")
    print(f"      最终 SOH: {final_soh:.4f}")
    print(f"      SOH 衰退: {(1 - final_soh):.4f}")
    print(f"      数据行数: {len(df_summary)}")

    summary_path = os.path.join(output_dir, "sample_cycle_summary.csv")
    df_summary.to_csv(summary_path, index=False, encoding="utf-8")
    print(f"      已保存至: {summary_path}")

    # 生成部分循环的时序数据（选取第1、100、200、300、400、500循环）
    print("\n[2/2] 生成部分循环的时序数据（第1/100/200/300/400/500循环）...")
    timeseries_dfs = []
    selected_cycles = [1, 100, 200, 300, 400, min(500, N_CYCLES)]

    for c in selected_cycles:
        soh_val = float(df_summary[df_summary["cycle_number"] == c]["SOH"].values[0])
        ts_df = generate_timeseries_sample(c, soh_val, seed=c)
        timeseries_dfs.append(ts_df)
        print(f"      循环 {c:3d}: SOH = {soh_val:.4f}")

    df_timeseries = pd.concat(timeseries_dfs, ignore_index=True)
    ts_path = os.path.join(output_dir, "sample_timeseries.csv")
    df_timeseries.to_csv(ts_path, index=False, encoding="utf-8")
    print(f"      已保存至: {ts_path}")

    print("\n" + "=" * 60)
    print("  数据生成完成！")
    print(f"  循环摘要数据: {summary_path}")
    print(f"  时序数据:     {ts_path}")
    print("=" * 60)

    return df_summary, df_timeseries


if __name__ == "__main__":
    main()
