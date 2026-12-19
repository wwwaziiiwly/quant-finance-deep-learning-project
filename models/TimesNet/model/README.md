# TimesNet 六数据集实验

TimesNet 在 A 股、美股和加密货币的日频、高频数据上训练、验证并生成测试集预测。行情文件已整理并切分；代码直接读取 Parquet，不下载原始数据或重新划分。

## 文件与数据布局

代码文件位于 TimesNet 文件夹；数据读取和标签模块 `data.py` 与 `run.py` 放在一起。若数据当前位于 `~/data/`，Parquet 文件保持在该目录中，与 `日频/`、`高频/` 并列：

```text
项目根目录/
├── data/
│   ├── 日频/{A股,美股,加密货币}/{train,valid,test}.parquet
│   └── 高频/{A股,美股,加密货币}/{train,valid,test}.parquet
└── TimesNet/                 # 或 models/TimesNet/
    ├── run.py
    ├── data.py
    ├── model.py
    ├── evaluate.py
    ├── report.py
    └── requirements.txt
```

`run.py` 从本模型文件夹导入 `data.py`，并自动发现常见的项目 `data/` 或 `~/data/` Parquet 目录；也可通过 `--data-root` 指定 Parquet 根目录。三个模型的 `data.py` 必须逐字节相同；运行时建议给 Chronos 结果传入 `--reference-results`，程序会在训练前核对生成的样本清单。即使代码文件相同，也要确认使用同一版本的数据文件。

每日文件至少需要 `instrument`、`session_date`、`bar_open_utc`、`bar_close_utc`、`open`、`volume`；A 股日频还需要 `adj_open`。日内文件至少需要 `datetime`、`instrument`、`open`、`volume`。股票日内时间戳按当地市场时间解释，币安时间戳按 UTC 解释。

## 环境与运行

在 TimesNet 文件夹安装依赖并运行完整六套数据：

```bash
cd "/Users/wwwazi/Desktop/量化金融与深度学习期末项目/TimesNet"
python -m pip install -r requirements.txt

/opt/anaconda3/bin/python run.py \
  --output results \
  --device cpu \
  --threads 4 \
  --epochs 60 \
  --patience 15 \
  --batch-size 256 \
  --inference-batch-size 512

/opt/anaconda3/bin/python report.py \
  --results results \
  --output TimesNet_结果报告.html
```

默认路径自动发现失败时，补充 `--data-root "../data"`（若 TimesNet 在 `models/TimesNet`，通常用 `--data-root "../../data"`）。可用 `--datasets cn_daily us_daily` 只运行指定数据，但正式报告要求六套结果齐全。六个数据集名称：`cn_daily`、`us_daily`、`crypto_daily`、`cn_hourly`、`us_hourly`、`crypto_4h`。

如果已有基于**当前同一数据版本**生成的 Chronos 样本，可在训练命令中增加 `--reference-results "/path/to/Chronos/results"`。程序会在每个数据集训练前核对 `samples.parquet`；旧数据版本的参考结果会触发错误。首次生成共同样本时可不传该参数，但后续跨模型比较前必须确认三种模型生成的样本清单一致。

## 训练配置与版本注意

`run.py` 保留了此前按数据集设置的 TimesNet 参数，并以验证集短期 RankIC 优先、MAE 并列选择最佳轮次；测试集不参与选参。数据资产数量或验证集发生变化后，这些参数应视为已有配置，需重新检查验证表现；如重新调参，只能使用训练集和验证集。

每套数据输出样本清单、覆盖统计、权重、训练记录、train/valid/test 预测、评估指标和回测接口 CSV。根目录输出 `all_metrics.csv` 与 `final_parameters.json`，HTML 报告单独生成。

数据文件、切分、标签、入场时点或共享 `data.py` 变更后，旧预测和旧回测不能与新版本混用；三个模型需使用同一数据版本和共享标签代码后再比较。当前 TimesNet 输入为单变量开盘价收益，不使用其他 OHLCV 字段。若增加特征，需作为单独实验，并确保三个模型的输入特征口径一致。

本实现保留 TimesNet 的 FFT 周期发现、二维周期重排、多尺度卷积与自适应周期聚合，是课程项目的轻量实现，不是官方仓库逐行复现。
