# 实验数据

行情来自团队交付的 `data.zip`。仓库在 `日频/` 和 `高频/` 下按 `A股`、`美股`、`加密货币` 存放，每个目录包含 `train.parquet`、`valid.parquet`、`test.parquet`。读取时按 `catalog.json` 校验文件的 SHA-256。

| 数据集 | 标的数 | 行情频率 | 建模价格 |
| --- | ---: | --- | --- |
| `cn_daily` | 200 | 日频 | 复权开盘价 `adj_open` |
| `us_daily` | 200 | 日频 | 开盘价 `open` |
| `crypto_daily` | 200 | 日频 | 开盘价 `open` |
| `cn_hourly` | 100 | 1 小时 | 开盘价 `open` |
| `us_hourly` | 100 | 1 小时 | 开盘价 `open` |
| `crypto_4h` | 100 | 4 小时 | 开盘价 `open` |

日频采用 2020–2023 年训练、2024 年验证和 2025 年测试。高频采用 2022 年训练、2023 年上半年验证、2023 年下半年至 2024 年底测试。

从仓库根目录运行 `python -B -X utf8 data/prepare_samples.py`。脚本统一 UTC 时点，生成 64 步对数收益窗口和各分割内的预测标签。日频预测 1、5 个交易日，高频预测 1、4 根 bar，并保留各自的 `trade` 标签。共同样本写入 `samples/<dataset>/samples.parquet`。
