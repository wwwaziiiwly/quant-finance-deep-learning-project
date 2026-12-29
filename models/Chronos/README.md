# Chronos

本目录包含 Chronos-T5-Small 在六套行情上的零样本预测（ZS）和微调预测（FT），以及用于统一回测的正式测试集预测文件。

## 目录与文件

- `Chronos_代码/run.py`：核对数据、构建样本，完成 FT 训练及 ZS、FT 预测。
- `Chronos_代码/data.py`：读取六套行情，构建历史窗口、预测目标和交易时间。
- `Chronos_代码/evaluate.py`：计算预测指标和 Chronos 单模型组合预览。
- `Chronos_代码/report.py`：汇总预测指标、样本覆盖和数据划分审计。
- `Chronos_代码/status.py`：查看运行进度；`run_gpu.sh` 提供 Linux GPU 运行入口。
- `Chronos_代码/data_snapshot.json`：记录 18 个正式行情文件的校验值和数据概况。
- `Chronos_test_predictions/`：六套数据的 ZS、FT 正式测试预测。
- `Chronos_拟合结果/`：已完成实验的预测指标及覆盖、划分审计表。

## 数据与预测任务

模型读取仓库 `data/` 下 A 股、美股、加密货币的日频和高频 Train、Valid、Test 文件。日频预测跨度为 1、5 根 K 线，高频为 1、4 根 K 线；各数据集另生成用于回测的 `trade` 预测。

每个标的使用最近 64 步开盘价对数收益。A 股日频使用 `adj_open`，其余数据使用 `open`。样本记录标的、信号时间、入场时间、退出时间、真实收益和预测分数。

## ZS 与 FT

ZS 使用原始 Chronos-T5-Small 权重直接预测。FT 在训练集上微调两轮，以验证集短期 RankIC 选择权重，并以 MAE 判定并列情况。两种模式均生成 32 条预测轨迹，再汇总为逐标的预测分数。测试集用于最终评估和统一回测。

## 从仓库根目录运行

使用 Python 3.10–3.12 配置环境，并准备代码校验值对应的 Chronos-T5-Small 原始权重。以下示例使用 CPU：

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.6.0"
python -m pip install -r models/Chronos/Chronos_代码/requirements.txt "chronos-forecasting==1.5.3"

python models/Chronos/Chronos_代码/run.py \
  --data data \
  --output runs/models/chronos \
  --prepare-only

python models/Chronos/Chronos_代码/run.py \
  --data data \
  --weights weights/chronos-t5-small \
  --output runs/models/chronos \
  --device cpu

python models/Chronos/Chronos_代码/report.py \
  --results runs/models/chronos
```

`--datasets` 可选择数据集。原始权重目录包含 `config.json`、`generation_config.json` 和 `model.safetensors`。新运行的训练记录、检查点、各段预测及汇总文件写入 `runs/models/chronos/`。

## 正式结果

`Chronos_test_predictions/<dataset>/` 中分别保存 `predictions_ZS_test.parquet` 和 `predictions_FT_test.parquet`，共 12 份文件，供统一 Q5、Q10 回测读取。

`Chronos_拟合结果/metrics.csv` 汇总 Train、Valid、Test 的预测指标；`coverage_all.csv` 记录样本和标签覆盖；`split_audit_all.csv` 记录时间划分与历史窗口的核对结果。
