# iTransformer 六数据集 Benchmark

将本目录放在小组项目根目录，与 `data/`、`TimesNet/` 和 `Chronos/` 并列。交付模型为 96 维单标的 iTransformer。六个市场与频率分别从头训练，使用与 TimesNet、Chronos 相同的公共样本。随附完整 Train、Valid、Test 预测。

## 数据和模型

| 数据集 | 市场和频率 | 建模价 | 预测跨度 |
|---|---|---|---|
| `cn_daily` | A 股日频 | `adj_open` | 1、5、trade |
| `us_daily` | 美股日频 | `open` | 1、5、trade |
| `crypto_daily` | 加密货币日频 | `open` | 1、5、trade |
| `cn_hourly` | A 股 60 分钟 | `open` | 1、4、trade |
| `us_hourly` | 美股 60 分钟 | `open` | 1、4、trade |
| `crypto_4h` | 加密货币 4 小时 | `open` | 1、4、trade |

日频使用 2020–2023 年训练、2024 年验证、2025 年测试。日内沿用源 Parquet 的三个切分，UTC 时点以公共样本为准。所有模型都使用公共清单的 `label = ln(退出开盘价 / 入场开盘价)`。信号后的持有区间由 `entry_time`、`exit_time` 及 `left`、`right` 决定。

此模型采用 [iTransformer](https://github.com/thuml/iTransformer) 思路的 PyTorch 实现。每次预测只使用目标标的的 64 步开盘价对数收益。批次中的每个标的窗口进入 Encoder 时都是独立的单 token 样本。每个数据集训练一个模型，由该数据集的全部标的共享权重。

模型使用 96 维隐藏层、160 维前馈层、1 层 Encoder 和 4 个注意力头。六组模型的参数量为 75,622–75,913。A 股和美股日频版本均为 75,622 个参数，接近同组 TimesNet 的 76,631 个参数。

训练对齐公共样本每个窗口的未来对数收益路径，损失为有效步上的 MSE。收益缩放只用训练集拟合。预测路径在公共持有区间内求和，形成每个跨度的对数收益分数。模型选择采用验证集的短期（`horizon=1`）Rank IC，MAE 用于打破并列。每组从头训练，沿用 96 维多标的版的日期批次和随机种子 42。

## 文件与合并方式

- `run.py` 负责训练、验证选模和评估。`team_data.py` 校验共享行情的指纹、公共样本和逐行复算标签。`requirements.txt` 列出运行依赖。
- `results/<数据集>/samples.parquet` 采用 TimesNet 的公共样本文件，`coverage.csv` 给出各切分和预测跨度的行数。
- 各组的 `predictions_train.parquet`、`predictions_valid.parquet` 和 `predictions_test.parquet` 采用 TimesNet 的列结构。跨模型合并使用 `dataset, instrument, split, signal_time, entry_time, exit_time, horizon`。数据集名来自目录。由于原 Parquet 文件的时间精度编码有微秒和纳秒两种，合并前统一将三个时间列转换为 `datetime64[ns, UTC]`，再在共同有效的标签和分数上计算指标。
- 交易侧优先使用 Parquet 的 `horizon == "trade"` 行。保留公共清单的 UTC `entry_time` 和 `exit_time`，在回测框架里核对这两个时点，避免对已经映射的时点再手工顺延。
- `interface/valid_h1.csv`、`test_h1.csv`、`*_h5.csv`（日频）、`*_h4.csv`（日内）和 `*_trade.csv` 为 `datetime,instrument,score`。这里 `datetime` 是 UTC 信号时点，`score` 是区间对数收益预测。
- 每组的 `metrics.csv` 采用 TimesNet 的指标列结构，`results/all_metrics.csv` 汇总各切分及各跨度的 MAE、MSE、IC 和 Rank IC，测试另列 normal/high 场景。
- `results/timesnet_test_comparison.csv` 汇总 A 股和美股日频的同样本测试对照。`results/input_comparison.csv` 汇总 96 维多标的版与单标的版的验证和测试结果，`delta_` 列为单标的版减去多标的版。
- `results/alignment_audit.json` 记录公共样本指纹、行数和标签复算误差。各组的 `best_weights.pt`、`training.json` 和 `training_history.csv` 保存模型及复现信息。

在共同测试样本上，5 步 Rank IC 在 A 股日频为 0.0288，TimesNet 为 -0.0302。美股日频为 0.0443，TimesNet 为 0.0014。1 步 MAE 在两个市场均为 TimesNet 较低。完整三模型评测需要组内其他模型的全量预测，交易成本和组合指标使用小组统一回测。

## 复现命令

使用 Python 3.11 和 CPU 版 PyTorch。从小组项目根目录运行以下命令。实际验证过的依赖版本记录在 `results/alignment_audit.json` 中。

```powershell
python -m pip install -r iTransformer/requirements.txt
python -B -X utf8 iTransformer/run.py --output iTransformer/rerun
```

可加 `--datasets cn_daily us_daily` 只跑指定数据集。模型目录放在其他位置时，用 `--project-root` 指向包含 `data/`、`Chronos/` 和 `TimesNet/` 的小组项目目录。也可以通过 `--team-zip "D:/data/量化金融与深度学习期末项目.zip"` 直接读取同一项目压缩包。命令将复现结果写入 `iTransformer/rerun/`。
