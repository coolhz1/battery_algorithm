"""
实时监控与异常检测示例
演示如何使用 BatteryHealthMonitor 和 AnomalyDetector 进行实时健康监控

运行方式：
    cd battery_algorithm
    python examples/example_realtime_monitor.py
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")

from src.data.data_loader import BatteryDataLoader
from src.monitor.health_monitor import BatteryHealthMonitor
from src.monitor.anomaly_detection import AnomalyDetector
from src.utils.visualization import BatteryVisualizer


def simulate_realtime_stream(n_cycles: int = 300, seed: int = 42):
    """
    模拟实时数据流
    
    返回:
        模拟的循环级 DataFrame
    """
    rng = np.random.default_rng(seed)
    cycles = np.arange(1, n_cycles + 1)

    # SOH 衰退（含一段异常加速衰退：循环 150~180）
    soh = np.ones(n_cycles)
    for i in range(n_cycles):
        c = cycles[i]
        if c < 150:
            # 正常衰退
            soh[i] = 1.0 - 0.00015 * c + rng.normal(0, 0.002)
        elif c < 180:
            # 异常加速衰退（模拟过热或过放）
            soh[i] = soh[i - 1] - 0.006 + rng.normal(0, 0.002) if i > 0 else 0.978
        else:
            # 恢复正常衰退
            soh[i] = soh[i - 1] - 0.00015 + rng.normal(0, 0.002) if i > 0 else 0.95
    soh = np.clip(soh, 0.78, 1.0)

    # 温度（循环 200~230 有温度异常）
    t_mean = 25.0 + 3.0 * (1 - soh) * 20 + rng.normal(0, 1.0, n_cycles)
    t_max = t_mean + rng.uniform(3, 8, n_cycles)
    t_max[200:230] += rng.uniform(20, 30, 30)  # 温度异常

    # 电压
    v_mean = 3.28 + 0.04 * (soh - 1.0) + rng.normal(0, 0.008, n_cycles)

    # 电流
    c_rate = 0.5 + rng.normal(0, 0.05, n_cycles)

    df = pd.DataFrame({
        "cycle_number": cycles,
        "SOH": np.round(soh, 5),
        "T_mean": np.round(t_mean, 2),
        "T_max": np.round(t_max, 2),
        "V_mean": np.round(v_mean, 4),
        "C_rate_mean": np.round(np.abs(c_rate), 4),
    })
    return df


def demo_realtime_monitoring():
    """演示实时健康监控"""
    print("=" * 60)
    print("实时健康监控演示（300 循环）")
    print("=" * 60)

    # 生成模拟数据流
    df = simulate_realtime_stream(n_cycles=300)

    # 初始化健康监控器
    monitor = BatteryHealthMonitor(
        nominal_capacity=280.0,
        eol_threshold=0.80,
        history_window=300,
    )

    print("\n逐循环更新健康监控器...")
    report_cycles = [50, 100, 150, 200, 250, 300]

    for _, row in df.iterrows():
        cycle = int(row["cycle_number"])
        summary = monitor.update(
            cycle=cycle,
            soh=row["SOH"],
            temperature=row["T_max"],
            voltage=row["V_mean"],
        )

        if cycle in report_cycles:
            health_report = monitor.get_health_report()
            print(f"\n--- 循环 {cycle} 健康报告 ---")
            print(f"  健康等级: {health_report['health_grade']}")
            print(f"  SOH: {health_report['current_soh']:.4f}")
            print(f"  预估 RUL: {health_report['estimated_rul']:.1f} 循环" if health_report['estimated_rul'] else "  预估 RUL: 无法估计")
            print(f"  月衰退率: {health_report['monthly_degradation_pct']:.3f} %/月" if health_report['monthly_degradation_pct'] else "  月衰退率: 数据不足")
            if health_report["warnings"]:
                for w in health_report["warnings"]:
                    print(f"  ⚠ {w}")

    return monitor, df


def demo_anomaly_detection(df: pd.DataFrame):
    """演示异常检测"""
    print("\n" + "=" * 60)
    print("异常检测演示")
    print("=" * 60)

    detector = AnomalyDetector(
        zscore_threshold=3.0,
        window_size=10,
        soh_rapid_degradation_threshold=0.004,
        temperature_anomaly_threshold=45.0,
    )

    # 全量检测
    anomalies = detector.detect_all(df)

    print(f"\n共发现 {len(anomalies)} 个异常事件")
    print("\n异常类型统计:")
    summary = detector.summarize()
    for atype, count in summary.items():
        print(f"  {atype:35s}: {count} 次")

    # 严重异常
    critical = detector.get_critical_anomalies()
    if critical:
        print(f"\n严重异常 ({len(critical)} 个):")
        for event in critical[:5]:
            print(f"  循环 {event.cycle:4d}: [{event.severity}] {event.description}")
    else:
        print("\n未发现严重异常")

    # 导出报告
    report_df = detector.get_anomaly_report()
    if not report_df.empty:
        report_path = "/tmp/anomaly_report.csv"
        report_df.to_csv(report_path, index=False, encoding="utf-8")
        print(f"\n异常报告已保存至: {report_path}")


def demo_visualization(monitor: BatteryHealthMonitor, df: pd.DataFrame):
    """演示可视化输出"""
    print("\n" + "=" * 60)
    print("健康监控可视化")
    print("=" * 60)

    visualizer = BatteryVisualizer(figsize=(14, 10))

    # 健康仪表盘
    fig = visualizer.plot_health_dashboard(
        df,
        title="280Ah LFP 储能电池健康监控仪表盘",
    )
    dashboard_path = "/tmp/health_dashboard.png"
    fig.savefig(dashboard_path, dpi=100, bbox_inches="tight")
    print(f"健康仪表盘已保存至: {dashboard_path}")

    # SOH 趋势
    cycles, soh_vals = monitor.get_soh_series()
    fig2 = visualizer.plot_soh_degradation(
        cycles, soh_vals,
        eol_threshold=0.80,
        title="实时 SOH 监控曲线",
    )
    soh_path = "/tmp/realtime_soh.png"
    fig2.savefig(soh_path, dpi=100, bbox_inches="tight")
    print(f"SOH 趋势图已保存至: {soh_path}")


if __name__ == "__main__":
    # 实时监控
    monitor, df = demo_realtime_monitoring()

    # 异常检测
    demo_anomaly_detection(df)

    # 可视化
    demo_visualization(monitor, df)

    print("\n演示完成！所有图表已保存至 /tmp/")
