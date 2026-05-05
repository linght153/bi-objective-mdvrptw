# Bi-Objective MDVRPTW Solver

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

基于 **NSGA-II** 的双目标多车场带时间窗车辆路径问题（MDVRPTW）求解器，同时优化 **总行驶距离** 和 **时间窗惩罚**。

## 问题定义

在多车场、带时间窗的车辆路径问题中，需要为每个客户分配服务车辆和路径，使得：

- **目标 1**：最小化总行驶距离（欧氏距离）
- **目标 2**：最小化时间窗惩罚（早到 `α × 等待时间` + 晚到 `β × 延迟时间`）

两个目标相互冲突 — 最短路径往往无法兼顾所有客户的时间窗，NSGA-II 用于搜索 Pareto 最优解集。

## 特性

- **NSGA-II 多目标优化**：快速非支配排序 + 拥挤度距离选择
- **全局归一化拥挤度**：解决目标函数 10 倍量级差异（距离~2000 vs 惩罚~20000）导致的选择偏差
- **动态 Pareto 截断**：当第一前沿超过种群 50% 时自动截断，恢复选择压力
- **6 种初始解策略**：最近邻、贪心插入、时间窗优先、随机/均衡车场分配
- **局部搜索**：2-opt、Or-opt、Relocate、Swap 四种算子周期性应用
- **自适应参数调度**：余弦退火 + 停滞检测动态调整交叉/变异率
- **去重机制**：基于哈希表的 O(1) 解去重
- **6+ 种可视化**：Pareto 前沿图、路径图、收敛曲线、超体积跟踪、实验对比等
- **评估指标**：IGD、IGD+、Spacing、Spread、Hypervolume
- **Cordeau benchmark**：内置 pr01~pr20 共 20 个标准测试实例

## 快速开始

### 安装

```bash
git clone https://github.com/linght153/bi-objective-mdvrptw.git
cd bi-objective-mdvrptw

# 安装依赖
pip install -e .

# 或仅安装依赖（不以开发模式安装）
pip install -r requirements.txt
```

### 命令行使用

```bash
# 运行默认实例（pr01）
python main.py

# 指定实例
python main.py data/pr05

# 自定义 NSGA-II 参数
python main.py data/pr01 --pop-size 200 --max-gen 300

# 生成可视化
python main.py data/pr01 --viz

# 仅初始解分析（不运行进化）
python main.py data/pr01 --no-optimize

# 关闭局部搜索
python main.py data/pr01 --no-local-search

# 自适应参数策略
python main.py data/pr01 --adaptive-strategy cosine
```

### 快速演示

```bash
python demo.py
```

加载 pr01 实例，使用 4 种策略生成初始解，分析 Pareto 前沿并生成可视化图表。

### Python API

```python
from model import Instance, Objectives, Solution
from algorithm import InitialSolutionGenerator, NSGA2Solver

# 加载实例
instance = Instance("data/pr01")
objectives = Objectives(alpha=1.0, beta=3.0)

# 生成初始解
generator = InitialSolutionGenerator(instance, objectives)
initial_solutions = generator.generate_all(num_per_strategy=5)

# 运行 NSGA-II
solver = NSGA2Solver(
    instance=instance,
    objectives=objectives,
    pop_size=100,
    max_generations=200,
    crossover_prob=0.9,
    mutation_prob=0.1,
)
pareto_front = solver.evolve()

# 输出结果
for sol in pareto_front:
    print(f"距离={sol.total_distance:.2f}, 惩罚={sol.total_tw_penalty:.2f}")
```

### 基准测试

```bash
# 单实例多轮运行
python -m utils.benchmark data/pr01 --runs 10

# 批量测试
python -m utils.batch_test
```

## 算法原理

### 整体流程

```
实例加载 → 6种策略生成初始解 → NSGA-II 进化优化 → Pareto 前沿提取 → 可视化
                                    ↑
                          每代: 非支配排序 → 拥挤度计算 → 选择 → 交叉/变异 → 环境选择
                          周期: 局部搜索（2-opt, Or-opt, Relocate, Swap）
```

### 解的编码与解码

采用 **客户序列 + 车场分配** 双层编码：

- `customer_sequence`：客户的排列顺序
- `depot_assignment`：每个客户对应的车场编号

解码时先按车场分组，再按序列顺序依次装入路径，容量超限时新建路径。

### NSGA-II 核心创新

#### 1. 全局归一化拥挤度

传统 NSGA-II 的拥挤度在各前沿内部分别计算，当目标函数量级差异大时（距离~2000 vs 惩罚~20000），拥挤度被距离主导。本实现使用 **全种群范围** 归一化，使两个目标对拥挤度的贡献均衡。

#### 2. 动态 Pareto 截断

当进化后期第一前沿超过种群 50% 时，标准 NSGA-II 的选择压力急剧下降。通过截断策略（crowding / diversity / hybrid）将多余个体移入第二前沿，维持选择压力。

#### 3. 自适应参数调度

三种策略可选：
- `linear`：线性插值
- `cosine`：余弦退火 — 平滑过渡高交叉/低变异 → 低交叉/高变异
- `adaptive`：余弦基础 + 停滞检测 — 连续 5 代无改进时提升变异率至 0.5

### 局部搜索算子

| 算子 | 类型 | 说明 |
|------|------|------|
| 2-opt | 路径内 | 反转路径片段，消除交叉 |
| Or-opt | 路径内 | 移动 1/2/3 个连续客户到更优位置 |
| Relocate | 跨路径 | 将客户从一条路径移到另一条 |
| Swap | 路径内/跨路径 | 交换两个客户的位置 |

## 项目结构

```
bi-objective-mdvrptw/
├── model/                          # 核心数据模型
│   ├── instance.py                 # 实例加载（Cordeau 格式解析）
│   ├── solution.py                 # 解的编码/解码/评估
│   └── objectives.py               # 双目标计算（距离 + 时间窗惩罚）
├── algorithm/                      # 算法实现
│   ├── nsga2_solver.py             # NSGA-II 主求解器
│   ├── nsga2_core.py               # 非支配排序、拥挤度、选择
│   ├── genetic_operators.py        # OX 交叉、变异算子
│   ├── initial_solution.py         # 6 种初始解生成策略
│   ├── local_search.py             # 2-opt / Or-opt / Relocate / Swap
│   └── adaptive_params.py          # 自适应交叉/变异率调度
├── utils/                          # 工具函数
│   ├── distance.py                 # 距离计算
│   ├── time_window.py              # 时间窗检查与惩罚
│   ├── instances.py                # 实例管理
│   ├── deduplication.py            # 解去重
│   ├── solution_io.py              # JSON 序列化/反序列化
│   ├── metrics.py                  # IGD / Spacing / Spread / HV
│   ├── benchmark.py                # 多轮基准测试
│   └── batch_test.py               # 批量测试与消融实验
├── visualization/                  # 可视化
│   ├── plot_pareto.py              # Pareto 前沿图、收敛曲线
│   ├── plot_routes.py              # 路径绘制
│   ├── plot_experiment.py          # 实验对比图
│   ├── generate_viz.py             # 一键生成所有图表
│   └── font_config.py              # 中文字体配置
├── data/                           # Cordeau benchmark 实例
│   ├── README.md                   # 数据格式说明
│   └── pr01 ~ pr20                 # 20 个标准测试实例
├── main.py                         # 主入口
├── demo.py                         # 快速演示脚本
├── requirements.txt                # Python 依赖
├── pyproject.toml                  # 项目配置
└── LICENSE                         # MIT 许可证
```

## 数据格式

使用 Cordeau MDVRPTW 标准格式，详见 [data/README.md](data/README.md)。

```
6 2 48 4          # 类型=6(MDVRPTW) 每车场2车 48客户 4车场
500 200           # 车场0: 最大时长500 最大载重200
500 200           # 车场1
500 200           # 车场2
500 200           # 车场3
  1  -29.730  64.136  2 12 1 4 1 2 4 8 399 525   # 客户1: x y 服务时间 需求 ... 时间窗[399,525]
  2  -30.664   5.463  7  8 1 4 1 2 4 8 121 299   # 客户2
  ...
```

## 内置实例

Cordeau benchmark 包含 20 个 MDVRPTW 实例（pr01~pr20），涵盖不同规模和车场数量。

## 命令行参数

### main.py

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `instance` | 实例文件路径 | 交互选择 |
| `--pop-size` | 种群大小 | 100 |
| `--max-gen` | 最大迭代代数 | 200 |
| `--cx-prob` | 交叉概率 | 0.9 |
| `--mut-prob` | 变异概率 | 0.1 |
| `--no-local-search` | 关闭局部搜索 | 开启 |
| `--ls-freq` | 局部搜索频率（每 N 代） | 10 |
| `--ls-ratio` | 局部搜索应用比例 | 0.2 |
| `--no-adaptive` | 关闭自适应参数 | 开启 |
| `--adaptive-strategy` | 自适应策略 | cosine |
| `--truncation` | Pareto 截断策略 | hybrid |
| `--viz` | 生成可视化 | 否 |
| `--no-optimize` | 仅初始解分析 | 否 |

### demo.py

无参数，直接运行 pr01 实例的演示。

## 评估指标

| 指标 | 说明 |
|------|------|
| IGD | 反向世代距离 — 解集到参考前沿的平均距离 |
| IGD+ | 改进版 IGD，考虑支配方向 |
| Spacing | 解集分布均匀性 |
| Spread | 解集范围覆盖度和均匀性 |
| Hypervolume | 解集与参考点围成的超体积（2D 精确计算） |

## 运行测试

```bash
# 基准测试（单实例 10 轮）
python -m utils.benchmark data/pr01 --runs 10

# 批量测试（所有实例）
python -m utils.batch_test
```

## 可视化

```bash
# 一键生成所有图表
python -m visualization.generate_viz data/pr01 --solutions results/solutions/*.txt

# 生成 Pareto 前沿图、路径图、对比图
python -m visualization.generate_viz data/pr01 --output-dir results/figures
```

支持的图表类型：
- Pareto 前沿散点图（含理想点、最优距离/惩罚标注）
- 路径绑制图（按车场着色，多解对比）
- 收敛曲线（距离、惩罚、超体积）
- 双轴收敛图（距离+惩罚同时展示）
- 自适应参数变化曲线
- 消融实验对比图（IGD/Spacing/HV 柱状图 + 雷达图）

## License

MIT
