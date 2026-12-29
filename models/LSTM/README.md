# LSTM

本目录包含 LSTM 的运行入口和六套数据的正式预测结果。模型分别在 A 股、美股和加密货币的日频及高频数据上训练；测试集预测用于统一的 Q5、Q10 回测。

## 目录与文件

- `run.py`：调用 iTransformer 目录中的共享训练入口，并选择 LSTM 模型。
- `requirements.txt`：引用 iTransformer 的共享训练依赖。
- `results/`：已完成实验的权重、预测、指标和训练记录。

LSTM 的模型定义、数据读取、样本核对及评估实现在 `models/iTransformer/` 中。样本准备使用 `models/iTransformer/prepare_samples.py`。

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

每个标的使用最近 64 步开盘价对数收益。A 股日频采用 `adj_open`，其余五套数据采用 `open`。模型预测未来逐步收益，并按相应的入场和退出位置汇总为逐标的预测分数 `score`。

## 模型与训练

本项目使用单层 LSTM，隐藏维度为 64。每套数据分别训练一组模型权重；同一套数据中的标的共享该模型，每批处理 4 个日期的窗口。

输入和未来收益按训练期收益标准差统一缩放。训练使用有效未来收益的均方误差和 AdamW，PyTorch 随机种子为 42；最多训练 15 轮，早停耐心值为 4 轮。每轮计算验证集短期预测指标，按 RankIC 选择最佳轮次，并以 MAE 判定并列情况。测试集用于最终评估。

## 从仓库根目录运行

在 Python 3.11 模型环境中安装依赖，然后从仓库根目录依次生成共享样本并训练：

```bash
python -m pip install -r models/LSTM/requirements.txt

python -B -X utf8 models/iTransformer/prepare_samples.py

python -B -X utf8 models/LSTM/run.py \
  --project-root . \
  --output runs/models/lstm
```

样本准备与训练命令均支持 `--datasets cn_daily us_daily`，可选择同一组数据集运行。上述训练命令将新结果写入 `runs/models/lstm/`。

## 正式结果

`results/all_metrics.csv` 汇总六套数据的预测指标；`results/alignment_audit.json` 记录该次运行对行情、样本时间和收益标签的核对。每个数据集的正式结果目录包含：

| 文件 | 内容 |
| --- | --- |
| `best_weights.pt` | 验证集选出的模型权重 |
| `training.json` | 模型配置、最佳轮次和训练记录 |
| `training_history.csv` | 逐轮训练及验证指标 |
| `predictions_train.parquet` | 训练集逐标的预测 |
| `predictions_valid.parquet` | 验证集逐标的预测 |
| `predictions_test.parquet` | 测试集逐标的预测及正式回测输入 |
| `metrics.csv` | 本数据集的预测指标 |
| `coverage.csv` | 各数据切分和预测任务的样本数 |
