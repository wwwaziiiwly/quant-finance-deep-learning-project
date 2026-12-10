# iTransformer 与 LSTM

扩容版每个数据集分别训练一个 96 维单标的 iTransformer 和一个单层 64 隐藏维 LSTM。两个模型使用同一份 64 步历史对数收益和同一份样本清单。收益缩放由训练集拟合，训练损失为有效未来步的 MSE，验证阶段按短期 Rank IC 选择权重，MAE 用于打破并列。

按根目录 README 配置 Python 3.11 和 CPU 版 PyTorch，再从仓库根目录执行：

```bash
python -B -X utf8 data/prepare_samples.py
python -B -X utf8 models/iTransformer/run.py --model itransformer
python -B -X utf8 models/iTransformer/run.py --model lstm
```

两个输出目录为 `models/iTransformer/reproduced/` 和 `models/LSTM/reproduced/`。可在预处理和训练命令后加 `--datasets cn_daily us_daily` 运行指定数据集。

- `all_metrics.csv` 汇总 MAE、MSE、IC、Rank IC 及各切分、各跨度的覆盖率。
- 各市场目录下的 `predictions_{train,valid,test}.parquet` 保存信号、入场、退出时间、收益标签和分数。公共记录键为 `instrument, split, signal_time, entry_time, exit_time, horizon`，数据集名来自目录。
- `interface/` 中的 CSV 使用 UTC 信号时间，字段为 `datetime,instrument,score`。交易口径采用 `trade`，入场与退出时点见相应预测 Parquet。
- `alignment_audit.json` 记录样本指纹和标签复算误差。各市场的 `training.json`、`training_history.csv`、`best_weights.pt` 记录训练配置和权重。

扩容结果随仓库提供，包含两种模型各六个数据集的三段预测、指标、训练日志和权重。扩容前的 iTransformer 结果位于 `models/iTransformer/results/`。 [iTransformer 扩容结果](expanded-results/) · [LSTM 扩容结果](../LSTM/expanded-results/) · [仓库运行说明](../../README.md)
