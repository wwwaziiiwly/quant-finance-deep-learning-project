# 数据目录与来源

- `raw/A股日频_20只_2020-2025/`、`raw/美股日频_20只_2020-2025/`、`raw/加密货币日频_10对_2020-2025/`：独立日频附件的完整内容，含下载脚本、原始响应、字段及质量元数据。
- `raw/高频/`：高频附件的 `a_share`、`us_stock`、`crypto` 数据、切分元数据与标的清单。该附件本身已经划分 train/valid/test，没有提供切分前的源文件。
- `raw/项目原始数据/`：期末项目压缩包内原始数据目录的完整内容。
- `processed/daily/{cn,us,crypto}.csv` 与 `processed/intraday/{cn,us,crypto}/{train,valid,test}.parquet`：项目包内已有的 12 个统一实验输入文件，本次未重新清洗或划分。
- `catalog.json`：以上 12 个输入的原始大小与 SHA-256，键名相对于 `processed/`。
- `data.py`：三个模型共享的数据、窗口和标签逻辑。

原始日频数据的来源、字段及质量说明以各目录中的 `README.txt`、`schema.json`、`manifest.json` 和 `quality_report.json` 为准。高频切分及字段说明见 `split_metadata.json`。日频为 20 只 A 股、20 只美股、10 对加密货币；高频每类为 10 个标的。

日频沿用 2020–2023 年训练、2024 年验证、2025 年测试；高频沿用附件按 2024 年 1–8 月、9–10 月、11–12 月划分的文件。时间、开盘价、信号和持有期仍由原 `data.py` 处理。

## 原项目数据协议

# 团队共享实验数据

本目录是三种模型统一实验输入与公共样本处理模块；原始附件另存于 raw/。

## 目录

```text
data/
├── raw/
├── processed/
│   ├── daily/{cn,us,crypto}.csv
│   └── intraday/{cn,us,crypto}/{train,valid,test}.parquet
├── data.py
└── catalog.json
```

## 数据口径

| 数据集 | 标的数 | 建模价格 | 切分 |
|---|---:|---|---|
| `cn_daily` | 20 | 前复权开盘价 | 2020–2023 / 2024 / 2025 |
| `us_daily` | 20 | 开盘价 | 2020–2023 / 2024 / 2025 |
| `crypto_daily` | 10 | USDT 现货开盘价 | 2020–2023 / 2024 / 2025 |
| `cn_hourly` | 10 | 60 分钟开盘价 | 源文件 train / valid / test |
| `us_hourly` | 10 | 60 分钟开盘价 | 源文件 train / valid / test |
| `crypto_4h` | 10 | 4 小时开盘价 | 源文件 train / valid / test |

`data.py` 统一生成 64 步对数收益历史窗口、短期和较长期预测标签、交易标签、信号/入场/退出时点及高波动状态。模型可以使用不同架构和训练方式，但不得绕过该模块自行定义样本、标签或数据切分。
