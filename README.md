# battery_algorithm

# 大容量磷酸铁锂储能电池 RUL 预测系统

[![Python](https://img.shields.io/badge/Python-3.8+-blue)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-1.9+-red)](https://pytorch.org)
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

## 项目简介

本项目为公司场站级大容量磷酸铁锂（LiFePO4）储能电池（240Ah/280Ah/320Ah 方形铝壳电池）构建了一套完整的 **RUL（剩余使用寿命）预测系统**，解决了以下核心挑战：

- **数据不足**：历史数据仅约一个月，远未覆盖完整电池生命周期
- **无 RUL 标签**：从 SOH 历史数据中自动构造 RUL 标签
- **大容量电池无公开数据集**：公开数据集都是 1~2Ah 小容量实验室电池，通过迁移学习弥补差距
- **实际工程可用性**：三阶段自动切换策略，从"数据极少"到"数据充足"全程适应

---

## 技术方案：三阶段递进

| 阶段 | 数据量 | 方法 | 置信度 |
|------|--------|------|--------|
| **阶段 1** | < 30 循环 | 行业先验 + 有限数据线性外推 | ~30~60% |
| **阶段 2** | 30~100 循环 | 多模型曲线拟合（线性/平方根/指数/幂律）+ AIC 加权集成 | ~50~80% |
| **阶段 3** | 100+ 循环 | 贝叶斯更新（蒙特卡洛）+ 曲线拟合集成 + 可选 LSTM | ~70~95% |

### 核心理念

1. **归一化特征**：将电流转换为 C-rate，使 1.1Ah 和 280Ah 电池特征可比，支持迁移学习
2. **先验知识**：内置 LFP 280Ah 储能电池行业先验（典型寿命 3000~6000 循环）
3. **不确定性量化**：所有 RUL 预测均带有 90% 置信区间
4. **实时更新**：支持增量添加循环数据，模型随时间自动优化

---

## 安装指南

### 环境要求
- Python >= 3.8
- PyTorch >= 1.9（可选，仅 LSTM 模块需要）

### 安装步骤

```bash
# 克隆仓库
git clone https://github.com/coolhz1/battery_algorithm.git
cd battery_algorithm

# 安装依赖
pip install -r requirements.txt

# 安装为开发包（可选）
pip install -e .
```

---

## 快速开始

### 1. 基础 RUL 估计

```python
import sys
sys.path.insert(0, ".")

from src.rul_estimator import IndustrialBatteryRUL

# 初始化估计器（280Ah LFP 电池）
estimator = IndustrialBatteryRUL(
    nominal_capacity=280.0,
    battery_type="lfp_280ah",
    eol_threshold=0.80,
)

# 逐循环添加数据
for cycle in range(1, 101):
    soh = 1.0 - 0.00015 * cycle  # 实际 SOH 数据
    estimator.add_cycle_data(cycle=cycle, soh=soh)

# 估计 RUL
result = estimator.estimate_rul()
print(f"预测 RUL: {result['rul']:.1f} 循环")
print(f"90% 置信区间: [{result['rul_lower']:.1f}, {result['rul_upper']:.1f}]")
print(f"当前阶段: 阶段 {result['stage']}")
print(f"估计方法: {result['method']}")
```

### 2. 从 CSV 文件加载数据

```python
from src.data.data_loader import BatteryDataLoader

loader = BatteryDataLoader(nominal_capacity=280.0)
df = loader.load_csv("data/sample/sample_cycle_summary.csv")
soh = loader.get_soh_series(df)

estimator.add_cycle_dataframe(df)
result = estimator.estimate_rul()
```

### 3. 实时健康监控

```python
from src.monitor.health_monitor import BatteryHealthMonitor
from src.monitor.anomaly_detection import AnomalyDetector

monitor = BatteryHealthMonitor(nominal_capacity=280.0)

# 每个循环结束后更新
summary = monitor.update(
    cycle=100,
    soh=0.985,
    temperature=32.5,
    voltage=3.28,
)
report = monitor.get_health_report()
print(f"健康等级: {report['health_grade']}")
print(f"预估 RUL: {report['estimated_rul']:.0f} 循环")
```

### 4. 运行示例脚本

```bash
# 基础 RUL 估计（三阶段演示）
python examples/example_basic_rul.py

# 迁移学习演示
python examples/example_transfer_learning.py

# 实时监控与异常检测
python examples/example_realtime_monitor.py

# 生成模拟数据
python data/sample/generate_sample_data.py
```

---

## 数据格式说明

### 循环级摘要数据（推荐）

每行代表一个充放电循环，CSV 格式：

| 列名 | 类型 | 说明 |
|------|------|------|
| `cycle_number` | int | 循环编号（从 1 开始） |
| `SOH` | float | 健康状态（0~1，如 0.98 表示 98%） |
| `SOC` | float | 荷电状态（0~1） |
| `V_mean` | float | 循环内平均电压（V） |
| `V_std` | float | 电压标准差（V） |
| `T_mean` | float | 平均温度（°C） |
| `T_max` | float | 最高温度（°C） |
| `C_rate_mean` | float | 平均 C-rate（电流/额定容量） |
| `SOC_range` | float | SOC 变化范围（≈ DOD） |

### 时序数据

每行代表一个时间点，CSV 格式（含 `cycle_number` 列区分循环）：

| 列名 | 类型 | 说明 |
|------|------|------|
| `cycle_number` | int | 所属循环编号 |
| `voltage` | float | 实时电压（V） |
| `current` | float | 实时电流（A，放电为负） |
| `temperature` | float | 温度（°C） |
| `SOC` | float | SOC（0~1） |
| `SOH` | float | SOH（0~1） |

---

## 项目结构

```
battery_algorithm/
├── README.md                          # 项目文档（中文）
├── requirements.txt                   # Python 依赖
├── setup.py                           # 包安装配置
├── config/
│   └── default_config.yaml            # 默认配置文件
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   ├── data_loader.py             # 数据加载（CSV/JSON/数据库）
│   │   ├── feature_engineering.py     # 特征工程（循环级特征提取）
│   │   └── rul_label_constructor.py   # RUL 标签构造（从 SOH 反推 RUL）
│   ├── models/
│   │   ├── __init__.py
│   │   ├── curve_fitting.py           # 多模型曲线拟合 + AIC 加权集成
│   │   ├── bayesian_estimator.py      # 贝叶斯 RUL 估计（蒙特卡洛）
│   │   ├── lstm_model.py              # LSTM 深度学习模型（PyTorch）
│   │   └── transfer_learning.py       # 迁移学习（公开数据预训练 + 微调）
│   ├── monitor/
│   │   ├── __init__.py
│   │   ├── health_monitor.py          # 实时健康指标监控
│   │   └── anomaly_detection.py       # 异常检测（Z-score、滑动窗口）
│   ├── rul_estimator.py               # 统一 RUL 估计器（三阶段自动切换）
│   └── utils/
│       ├── __init__.py
│       ├── metrics.py                 # 评估指标（MAE、RMSE、MAPE）
│       └── visualization.py           # 可视化工具（matplotlib + 中文）
├── notebooks/
│   └── quick_start.ipynb              # 快速入门 Jupyter Notebook
├── examples/
│   ├── example_basic_rul.py           # 基础 RUL 估计示例
│   ├── example_transfer_learning.py   # 迁移学习示例
│   └── example_realtime_monitor.py    # 实时监控示例
├── tests/
│   ├── __init__.py
│   ├── test_feature_engineering.py
│   ├── test_curve_fitting.py
│   ├── test_rul_estimator.py
│   └── test_health_monitor.py
└── data/
    └── sample/
        └── generate_sample_data.py    # 生成模拟280Ah LFP电池数据
```

---

## 公开数据集推荐

以下公开数据集可用于迁移学习预训练（均为小容量 LFP 电池）：

1. **MIT/Stanford LFP 数据集（推荐）**
   - 地址：[https://data.matr.io/1/](https://data.matr.io/1/)
   - 说明：124 块 LFP 电池，不同充电策略，含完整生命周期数据
   - 论文：Severson et al., *Nature Energy*, 2019

2. **CALCE 电池数据集**
   - 地址：[https://calce.umd.edu/battery-data](https://calce.umd.edu/battery-data)
   - 说明：多种化学体系，包含 LFP、NMC 等

3. **NASA PCoE 数据集**
   - 地址：[https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/)
   - 说明：锂离子电池加速老化数据

---

## 参考文献

1. **Severson et al.** "Data-driven prediction of battery cycle life before capacity degradation." *Nature Energy*, 2019. [arXiv:1903.13132](https://arxiv.org/abs/1903.13132)

2. **Zhang et al.** "Long Short-Term Memory Recurrent Neural Network for Remaining Useful Life Prediction of Lithium-Ion Batteries." *IEEE Transactions on Vehicular Technology*, 2018.

3. **Saha & Goebel.** "Comparison of prognostic algorithms for estimating remaining useful life of batteries." *Transactions of the Institute of Measurement and Control*, 2009.

4. **Chen et al.** "Attention-Based Deep Learning for RUL Prediction." *IEEE Transactions on Industrial Electronics*, 2021.

5. **Wang et al.** "Cycle-life model for graphite-LiFePO4 cells." *Journal of Power Sources*, 2011.

6. **An et al.** "Prognostics 101: A tutorial for particle filter-based prognostics algorithm using Matlab." *Reliability Engineering & System Safety*, 2013.

7. **IEC 62660-1:2018** — Secondary lithium-ion cells for the propulsion of electric road vehicles.

---

## 运行测试

```bash
# 运行所有测试
python -m pytest tests/ -v

# 运行特定测试
python -m pytest tests/test_rul_estimator.py -v
python -m pytest tests/test_curve_fitting.py -v
```

---

## 许可证

本项目使用 MIT 许可证，详见 [LICENSE](LICENSE) 文件。
