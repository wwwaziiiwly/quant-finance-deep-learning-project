# iTransformer

本目录包含 iTransformer 的训练代码和六套数据的正式预测结果。模型分别在 A 股、美股和加密货币的日频及高频数据上训练；测试集预测用于统一的 Q5、Q10 回测。

## 目录与文件

- `data.py`：读取行情，构建历史窗口、预测标签和信号时间。
- `prepare_samples.py`：生成六套数据的样本清单。
- `team_data.py`：核对行情、样本、标签及交易时间，并准备训练输入。
- `run.py`：训练模型、选择验证集最佳轮次并导出预测；LSTM 也使用此训练入口。
- `catalog.json`：记录正式行情文件的校验值。
- `requirements.txt`：模型运行依赖。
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

每个标的使用最近 64 步开盘价对数收益。A 股日频采用 `adj_open`，其余五套数据采用 `open`。模型预测未来逐步收益，再按入场和退出位置汇总为逐标的预测分数 `score`。

`prepare_samples.py` 将样本清单写入 `.cache/samples/`。训练时，`team_data.py` 根据行情核对样本时间、未来收益标签和历史窗口。

## 模型与训练

本项目的 iTransformer 将每个标的的 64 步收益窗口映射为一个 token，再送入单层 Transformer 编码器；多个标的共享同一组模型参数。编码维度为 96，注意力头数为 4。六套数据分别训练。

输入和未来收益按训练期收益标准差统一缩放。训练使用有效未来收益的均方误差和 AdamW，PyTorch 随机种子为 42；最多训练 15 轮，早停耐心值为 4 轮。每轮计算验证集短期预测指标，按 RankIC 选择最佳轮次，并以 MAE 判定并列情况。测试集用于最终评估。

## 从仓库根目录运行

在模型环境中安装依赖，然后从仓库根目录依次生成样本并训练：

```bash
python -m pip install -r models/iTransformer/requirements.txt

python -B -X utf8 models/iTransformer/prepare_samples.py

python -B -X utf8 models/iTransformer/run.py \
  --project-root . \
  --output runs/models/itransformer
```

使用 `--datasets cn_daily us_daily` 可运行指定数据集。上述训练命令将新结果写入 `runs/models/itransformer/`。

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
