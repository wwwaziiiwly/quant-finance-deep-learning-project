# iTransformer 和 LSTM 的输入数据

脚本从仓库的 `data/日频/` 与 `data/高频/` 读取 A 股、美股和加密货币三个市场的 `train.parquet`、`valid.parquet`、`test.parquet`。加载时使用本目录的 `catalog.json` 验证输入文件的 SHA-256。

| 数据集 | 标的数 | 频率 | 建模价格 |
| --- | ---: | --- | --- |
| `cn_daily` | 200 | 日频 | 复权开盘价 `adj_open` |
| `us_daily` | 200 | 日频 | 开盘价 `open` |
| `crypto_daily` | 200 | 日频 | 开盘价 `open` |
| `cn_hourly` | 100 | 1 小时 | 开盘价 `open` |
| `us_hourly` | 100 | 1 小时 | 开盘价 `open` |
| `crypto_4h` | 100 | 4 小时 | 开盘价 `open` |

日频采用 2020–2023 年训练、2024 年验证、2025 年测试。高频采用 2022 年训练、2023 年上半年验证、2023 年下半年至 2024 年底测试。

从仓库根目录运行 `python -B -X utf8 models/iTransformer/prepare_samples.py`，将 UTC 时点、64 步历史窗口和收益标签写入本目录的 `.cache/samples/`。日频预测跨度为 1、5 个交易日，高频为 1、4 根 bar，并生成各自的 `trade` 标签。未来收益标签在样本所属集合内结束。
