# Porto Taxi Trajectory Mining

基于 Porto Taxi Trajectory 数据集的出租车轨迹数据挖掘项目。项目围绕真实 GPS 轨迹完成 4 个任务：相似轨迹检索、异常轨迹检测、目的地预测和行程时长预测，覆盖数据清洗、轨迹特征工程、无监督检测、监督学习预测、基线对比和地图可视化。

## Tech Stack

Python, pandas, NumPy, SciPy, scikit-learn, LightGBM, Matplotlib, Folium

## 项目亮点

- 面向约 170 万条 Porto 出租车轨迹设计实验流程，默认抽样 6-8 万条轨迹完成可复现实验。
- 解析 15 秒间隔采样的经纬度序列，将原始轨迹转化为空间、时间和速度特征。
- 设计统一预处理模块，提取轨迹长度、直线距离、平均速度、起终点、小时、星期等共享特征。
- 使用 KD-Tree + Hausdorff 距离实现毫秒级相似轨迹检索。
- 构造 4 类轨迹异常并对比 Isolation Forest、LOF、Z-score 规则方法。
- 使用 LightGBM 完成目的地和行程时长预测，并与朴素/历史/线性基线对比。
- 输出 PNG 指标图、CSV 结果表和 Folium 交互式地图案例，便于复现实验和写报告。

## 数据集

数据来自 Kaggle: [Taxi Trajectory Prediction](https://www.kaggle.com/datasets/crailtap/taxi-trajectory)。

原始 `train.csv` 约 1.7 GB，因体积和版权原因不放入仓库。运行前请将数据放到：

```text
data/train.csv
```

核心字段包括：

- `TRIP_ID`: 行程 ID
- `TIMESTAMP`: 出发时间戳
- `MISSING_DATA`: 缺失轨迹标记
- `POLYLINE`: 轨迹点序列，格式为 `[[lng, lat], ...]`

## 方法概览

| 任务 | 文件 | 方法 | 关键指标 |
|---|---|---|---|
| 相似轨迹检索 | `task1_retrieval.py` | KD-Tree 粗召回 + Hausdorff 精排 | Top-1 Hausdorff 中位数 172.6 m，Self-retrieval 100%，单查询 5.13 ms |
| 异常轨迹检测 | `task2_anomaly.py` | 异常注入 + 7 个轨迹特征 + Isolation Forest/LOF/Z-score 对比 | Isolation Forest F1 = 0.833，AUROC = 0.979 |
| 目的地预测 | `task3_destination.py` | 前缀轨迹特征 + LightGBM 预测终点偏移 | 相对 last-point 基线 MAE 提升 26.3% 到 34.8% |
| 行程时长预测 | `task4_duration.py` | 随机前缀 + 15 个特征 + LightGBM 总时长回归 | MAE = 165.5 s，相对历史均值基线提升 45.7% |

## 复现说明

仓库保留了已生成的 `results/` 和 `figures/`，因此即使没有下载原始 1.7 GB 数据，也可以直接查看实验指标和可视化结果。若需要重新运行实验，请先下载 Kaggle 原始数据并放入 `data/train.csv`。

## 技术路线

### 1. 数据预处理

`data_utils.py` 负责 4 个任务共享的数据处理：

- 读取并抽样原始 CSV；
- 解析 `POLYLINE` 字符串为 NumPy 坐标数组；
- 过滤缺失、过短、超出 Porto 边界和超长轨迹；
- 计算 Haversine 距离、轨迹长度、直线距离、时长、平均速度；
- 提取小时、星期、周末、月份等时间特征。

### 2. 相似轨迹检索

直接对所有轨迹做精确距离计算成本较高，因此使用两阶段检索：

1. 用起点、终点、轨迹长度、时长构建低维向量，通过 KD-Tree 召回 200 条候选；
2. 将候选和查询轨迹按弧长重采样到固定点数；
3. 使用对称 Hausdorff 距离精排，返回 Top-K 相似轨迹。

### 3. 异常检测

项目注入 4 类可解释异常：

- `point_jump`: GPS 瞬时漂移；
- `high_speed`: 不合理高速；
- `detour`: 明显绕行；
- `end_offset`: 终点偏移。

异常检测特征包括最大速度、95 分位速度、最大跳跃距离、弯曲度、速度标准差、方向显著变化次数和每点平均距离。最终 Isolation Forest 在综合 F1 和 AUROC 上表现最好。

### 4. 目的地和时长预测

目的地预测将完整轨迹切成 20%、40%、60%、80% 前缀，模型预测终点相对当前位置的经纬度偏移，避免直接预测绝对坐标带来的尺度不稳定。

时长预测使用随机前缀比例模拟真实中途查询场景，并按时间切分训练集/测试集。历史同时段平均时长只在训练集上统计，测试时复用，避免信息泄漏。

## 结果可视化

仓库保留了已经生成的实验结果：

- `results/*.json`: 指标汇总；
- `results/*.csv`: Top-K、案例和误差分析结果；
- `figures/*.png`: 指标图、误差分布、特征重要性；
- `figures/*.html`: Folium 轨迹地图案例。

示例图：

![Task 2 method comparison](figures/task2_method_comparison.png)

![Task 4 prediction vs truth](figures/task4_pred_vs_true.png)

## 运行方式

安装依赖：

```bash
pip install -r requirements.txt
```

运行 4 个任务：

```bash
python task1_retrieval.py --csv data/train.csv --n_sample 80000 --n_query 80
python task2_anomaly.py --csv data/train.csv --n_sample 60000
python task3_destination.py --csv data/train.csv --n_sample 60000
python task4_duration.py --csv data/train.csv --n_sample 60000
```

运行后会更新：

- `results/task*_summary.json`: 核心指标；
- `results/*.csv`: 检索结果、案例日志和误差分箱；
- `figures/*.png`: 指标图和误差分析图；
- `figures/*.html`: Folium 交互式地图案例。

运行基础验证：

```bash
python -m unittest tests.test_scripts_compile -v
```

## 项目结构

```text
porto_taxi/
├── data/                       # 本地放置 train.csv，不提交
├── docs/
│   └── interview_guide.md      # 面试讲解和常见问答
├── figures/                    # 地图和指标图
├── results/                    # 指标 JSON 与结果 CSV
├── tests/
│   └── test_scripts_compile.py # 脚本编译 smoke test
├── data_utils.py               # 共享预处理和轨迹特征工具
├── task1_retrieval.py          # 相似轨迹检索
├── task2_anomaly.py            # 异常轨迹检测
├── task3_destination.py        # 目的地预测
├── task4_duration.py           # 行程时长预测
└── requirements.txt
```

## 简历描述

Porto Taxi 轨迹数据挖掘项目：基于 170 万条 GPS 轨迹设计数据清洗、轨迹特征工程、相似检索、异常检测、目的地预测和时长预测 pipeline。使用 KD-Tree + Hausdorff 实现 5.13 ms 单查询相似轨迹检索；使用 Isolation Forest 检测注入异常，F1 达 0.833、AUROC 达 0.979；使用 LightGBM 预测目的地和行程时长，时长预测 MAE 165.5 秒，相对历史均值基线提升 45.7%。

## 后续改进

- 使用 BallTree/HNSW/FAISS 等索引优化更大规模轨迹检索。
- 为异常检测增加真实人工标注或道路网络约束。
- 加入路网匹配、天气、节假日和实时交通特征。
- 将 4 个脚本整理成 CLI 包或 Streamlit/Gradio 可视化应用。
