# TimesNet

本目录包含 TimesNet 的训练代码和六套数据的正式预测结果。模型分别在 A 股、美股和加密货币的日频及高频数据上训练；测试集预测提供给统一的 Q5、Q10 回测。

## 目录与文件

- `model/data.py`：读取行情，构建历史窗口、预测标签和信号时间。
- `model/model.py`：TimesNet 预测模型。
- `model/run.py`：训练六套模型，选择验证集最佳轮次并导出预测。
- `model/evaluate.py`：计算误差、IC、RankIC 等指标。
- `model/requirements.txt`：模型运行依赖。
- `results/`：已完成实验的权重、预测、指标和训练记录。

## 数据与预测任务

模型读取仓库 [`data/`](../../data/README.md) 下六套已划分的行情：

| 数据集名称 | 行情目录 | 预测跨度 |
| --- | --- | --- |
| `cn_daily` | `data/日频/A股/` | 1、5 根 K 线 |
| `us_daily` | `data/日频/美股/` | 1、5 根 K 线 |
| `crypto_daily` | `data/日频/加密货币/` | 1、5 根 K 线 |
| `cn_hourly` | `data/高频/A股/` | 1、4 根 K 线 |
| `us_hourly` | `data/高频/美股/` | 1、4 根 K 线 |
| `crypto_4h` | `data/高频/加密货币/` | 1、4 根 K 线 |

输入为每个标的最近 64 步开盘价对数收益。A 股日频采用 `adj_open`，其余五套数据采用 `open`。模型预测未来逐步收益，并将相应持有区间内的预测值相加，得到逐标的预测分数 `score`。

股票日频在信号后的下一根 K 线开盘入场；加密货币日频及高频的常规预测任务在信号后的第二根 K 线开盘入场。高频数据另生成 `trade` 任务：在交易时段结束前形成信号，于下一时段首根 K 线开盘入场，并在再下一时段首根 K 线开盘退出。回测使用测试集中的 `trade` 预测。

## 模型与训练

本项目的 TimesNet 实现通过 FFT 寻找主要周期，将时间序列重排为周期块，再以多尺度二维卷积提取特征并聚合预测。六套数据分别训练，结构和优化参数按数据集配置，具体取值见 `model/run.py` 和 `results/final_parameters.json`。

训练以有效未来收益的均方误差为目标，使用 AdamW 和随机种子 42。每轮在验证集计算短期预测指标，按 RankIC 选择最佳轮次，并以 MAE 判定并列情况。测试集用于最终评估。

## 从仓库根目录运行

在模型环境中安装依赖，然后从仓库根目录执行：

```bash
python -m pip install -r models/TimesNet/model/requirements.txt

python models/TimesNet/model/run.py \
  --data-root data \
  --output runs/models/timesnet \
  --device cpu \
  --threads 4 \
  --epochs 60 \
  --patience 15 \
  --batch-size 256 \
  --inference-batch-size 512
```

具备相应 PyTorch GPU 环境时，可将 `--device cpu` 改为 `--device cuda`。使用 `--datasets cn_daily us_daily` 可运行指定数据集。上述命令将新结果写入 `runs/models/timesnet/`。

## 正式结果

`results/all_metrics.csv` 汇总六套数据的预测指标；`results/final_parameters.json` 记录各数据集采用的参数。每个数据集的结果目录包含：

| 文件 | 内容 |
| --- | --- |
| `best_weights.pt` | 验证集选出的模型权重 |
| `training.json` | 最佳轮次、模型配置和逐轮训练记录 |
| `samples.parquet` | 样本、标签及信号和交易时间 |
| `predictions_train.parquet` | 训练集逐标的预测 |
| `predictions_valid.parquet` | 验证集逐标的预测 |
| `predictions_test.parquet` | 测试集逐标的预测及正式回测输入 |
| `metrics.csv` | 本数据集的预测指标 |
| `coverage.csv` | 各数据切分和预测任务的样本数 |
