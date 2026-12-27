# TimesNet六数据集实验

代码位于 `models/TimesNet/model/`，正式预测位于 `models/TimesNet/results/`。直接读取仓库 `data/日频/` 和 `data/高频/` 中的18个Parquet，不下载或重新切分行情。

## 从仓库根目录运行

先在独立模型环境安装依赖，再执行训练。新结果写入 `runs/models/timesnet/`，不覆盖正式预测。

```bash
python -m pip install -r models/TimesNet/model/requirements.txt
python models/TimesNet/model/run.py --data-root data --output runs/models/timesnet --device cpu --threads 4 --epochs 60 --patience 15 --batch-size 256 --inference-batch-size 512
python models/TimesNet/model/report.py --results runs/models/timesnet --output runs/models/timesnet/TimesNet_结果报告.html
```

可加 `--datasets cn_daily us_daily` 只运行指定数据。六个名称为 `cn_daily`、`us_daily`、`crypto_daily`、`cn_hourly`、`us_hourly`、`crypto_4h`。建议显式传入 `--data-root data`，避免使用本机其他同名数据目录。

若已按同版本行情准备Chronos样本，可加 `--reference-results runs/models/chronos`，在训练前核对 `samples.parquet`。核对重点是样本键、标签与数据版本；四个模型的数据读取模块实现不必逐字节相同。

## 输入与输出

日频至少需要 `instrument`、`session_date`、`bar_open_utc`、`bar_close_utc`、`open`、`volume`；A股日频另需 `adj_open`。日内至少需要 `datetime`、`instrument`、`open`、`volume`。股票日内时间按当地市场解释，币市按UTC解释。

每套数据输出样本清单、覆盖统计、权重、训练记录、三段预测、评估指标与接口CSV；输出根目录包含 `all_metrics.csv` 和 `final_parameters.json`。HTML由单独的报告命令生成。

## 实验设置

保留按数据集配置的训练参数，以验证集短期RankIC优先、MAE并列选择最佳轮次，测试集不参与选参。输入为单变量开盘价对数收益。数据、切分、标签或入场时点变更后，旧预测不可与新实验混用。

本实现包含FFT周期发现、二维周期重排、多尺度卷积和自适应周期聚合，是课程项目的轻量实现。详细参数见 [实验协议](EXPERIMENT_PROTOCOL.md)，回测接口见 [统一预测接口](../../../docs/预测接口.md)。
