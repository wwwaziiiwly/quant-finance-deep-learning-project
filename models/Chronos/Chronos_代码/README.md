# Chronos 数据实验运行指南

本项目使用行情数据快照 `700e27ab6fd7015b4ce86ef7b58f77f51f8d3ab2`。六套数据分别按各自的 `train.parquet`、`valid.parquet`、`test.parquet` 划分。程序校验 18 个数据文件的 SHA-256、行数、会话覆盖和标的数，并检查每个样本的信号、入场和退出均处于同一分段。

## 1. 确认本次实验口径

| 频率  | Train       | Valid        | Test                |
| --- | ----------- | ------------ | ------------------- |
| 日频  | 2020–2023 年 | 2024 年       | 2025 年              |
| 高频  | 2022 年      | 2023 年 1–6 月 | 2023 年 7 月至 2024 年底 |

以下行情行数、短期测试预测行数和交易信号期均由实际文件计算。短期预测行以标的 × 信号时点计数。交易信号期按不同信号时点计数。

| 数据集       | 标的 Train / Valid / Test | 行情行数 Train / Valid / Test   | 短期测试预测行 | 测试交易信号期 |
| --------- | -----------------------:| ---------------------------:| -------:| -------:|
| A 股日频     | 200 / 200 / 200         | 189,311 / 48,390 / 48,288   | 47,330  | 241     |
| 美股日频      | 200 / 200 / 200         | 200,928 / 50,400 / 50,000   | 49,600  | 248     |
| 币安现货日频    | 200 / 200 / 182         | 184,694 / 70,814 / 62,726   | 62,234  | 362     |
| A 股 60 分钟 | 100 / 100 / 100         | 96,720 / 47,200 / 146,400   | 146,100 | 364     |
| 美股 60 分钟  | 100 / 100 / 100         | 175,400 / 86,800 / 263,100  | 262,800 | 376     |
| 币安现货 4 小时 | 100 / 100 / 100         | 219,000 / 108,600 / 330,000 | 329,700 | 548     |

每个数据集分别运行 ZS 与 FT。实验使用 Chronos-T5-Small 原始权重，输入为 64 步开盘对数收益，生成 32 条预测轨迹。随机种子为 42，训练 2 轮，AdamW 学习率为 `1e-4`，训练批量为 64，推理批量为 20。股票日频的预测跨度为 1、5 个交易日，币安现货日频为 1、5 个 UTC 自然日，日内为 1、4 根 bar。`trade` 标签采用原有的单会话持有间隔。评估继续使用 MAE、MSE、横截面 RankIC 和训练期波动阈值。

- **Train** 的上下文与目标进入梯度更新，训练目标长度只由训练样本决定。
- **Valid** 的短期 RankIC 决定保留哪一轮，RankIC 完全相同时比较 MAE。验证和测试开头可以使用较早分段中当时已经发生的行情作为历史上下文。
- **Test** 在 FT 检查点冻结后执行预测。信号、入场和退出归属逐条核对，跨段目标不进入样本。缺价不会逆向填充，缺少实际出入场价时仍保存当天可以生成的预测分数，指标只统计可观测真实收益的行。

币安 4 小时按 UTC 开盘日归段，2025 年 1 月 1 日 00:00 UTC 结束的最后一根 bar 归 2024 年 12 月 31 日。美股按纽约交易时段还原日内 bar，处理夏令时和半日市。A 股日频继续使用前复权开盘价，其余五套使用源文件开盘价。

## 2. 准备项目文件

下列命令从GitHub仓库根目录执行。代码位于 `models/Chronos/Chronos_代码/`，数据已在仓库 `data/`；新结果写入 `runs/models/chronos/`。读取已提交预测进行回测时，不需要重新训练或准备基础权重。

- **行情数据。** 使用仓库已提供的 `data/`，保持原有层级。日频数据位于 `data/日频/`，高频数据位于 `data/高频/`。每个频率目录下有 `A股`、`美股` 和 `加密货币` 三个子目录，各含三个分段文件。
- **模型权重。** 另行准备原实验所用的 Chronos-T5-Small 原始权重，放到 `weights/chronos-t5-small/`。该目录应直接包含 `config.json`、`generation_config.json` 和 `model.safetensors`。权重已经存放在其他位置时，可在运行命令中修改 `--weights` 路径。

## 3. 安装依赖

在 Linux 终端中使用 Python 3.10–3.12。Windows 用户可在 WSL 的 Linux 终端中执行同样的命令。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.6.0"
python -m pip install -r models/Chronos/Chronos_代码/requirements.txt "chronos-forecasting==1.5.3"
python -c "import chronos, torch, transformers, pandas, pyarrow; print('Dependencies OK')"
```

## 4. 预检行情数据

如果行情数据已放在 `./data`，直接执行：

```bash
python -u models/Chronos/Chronos_代码/run.py --data "./data" --output "runs/models/chronos" --prepare-only
python models/Chronos/Chronos_代码/status.py --results "runs/models/chronos"
```

仓库已经包含正式切分行情，无需运行原压缩包中的下载脚本。

`--prepare-only` 读取六套数据，生成样本清单和分段审计。预检完成后，状态页的六套数据应均显示 `prep=ready`。每种模型设置对应 **5,720,407 条预测目标**，包括短期、较长期和 `trade` 目标。同一标的和时点可以对应多个目标。有效指标只统计具有可观测真实收益的条目。若出现 SHA-256 不匹配，请核对数据版本和分段文件。

## 5. 运行预测并生成报告

```bash
python -u models/Chronos/Chronos_代码/run.py --data "./data" --weights "./weights/chronos-t5-small" --output "runs/models/chronos" --device cpu
python models/Chronos/Chronos_代码/report.py --results "runs/models/chronos"
```

第一条命令逐套完成两轮 FT、冻结检查点后的预测及使用原始权重的 ZS 预测。第一条命令完成后，再执行第二条生成汇总报告。

可另开终端进入项目目录，使用 `python models/Chronos/Chronos_代码/status.py --results "runs/models/chronos"` 查看准备状态、已保存的 FT 轮次以及已完成的预测分段。运行日志中的 `epoch` 对应微调和验证选模，`FT test/valid/train` 和 `ZS test/valid/train` 对应分段预测。

如果运行中断，使用相同的环境、数据、权重和输出目录重新执行预测命令。程序会复用已保存的 FT 检查点和完整预测分段。尚未保存 FT 检查点的数据集会重跑微调，尚未写完的预测分段会从该分段开头重算。

## 6. 查看输出文件

打开 `runs/models/chronos/run_complete.json` 确认报告生成完成。六套数据全部运行时，应显示 `datasets_complete = 6`、`prediction_files = 36`、`prediction_rows = 11440814`、`cross_split_targets = 0`。

| 文件 | 用途 |
| --- | --- |
| `Chronos_正式结果.html` | 用浏览器打开，查看测试集预测指标、样本覆盖和分段审计。 |
| `metrics.csv` | 包含 Train、Valid、Test 的 MAE、MSE、RankIC 和样本数。FT 的 Train 是样本内结果。 |
| `split_audit_all.csv`、`coverage_all.csv` | 核对窗口数、各段时间边界、跨段目标数和可观测标签数。 |
| `protocol.json`、`run_complete.json` | 查看数据版本、划分协议和全量运行的完成记录。 |
| `<dataset>/training.json`、`<dataset>/checkpoint/` | 查看微调轮次、两轮验证指标和训练窗口数，或读取冻结后的 FT 权重。 |
| `<dataset>/predictions_{FT,ZS}_{train,valid,test}.parquet` | 逐样本预测，包含样本键、真实标签和模型分数。每套数据 6 份，合计 36 份。 |
| `<dataset>/trade_inputs_{FT,ZS}_test.parquet`、`<dataset>/test_quotes.parquet` | 用于对齐交易样本和核对开盘价。 |
| `<dataset>/nav_{FT,ZS}.csv`、`backtest_preview_metrics.csv` | 查看 Chronos 单模型开盘价模拟的净值和汇总指标。 |

若训练和预测已完成，可再次执行 `python models/Chronos/Chronos_代码/report.py --results "runs/models/chronos"` 重建汇总报告。

## 7. 对齐团队回测样本

两位队友各用相同的 18 个行情文件和同一份样本清单生成测试预测。`team_panel.py` 按数据集、标的、信号、入场和退出键生成共同交易面板，并核对入场和退出开盘价。以下为 FT 的示例，请将目录和文件名替换成实际预测文件的位置。

```bash
python models/Chronos/Chronos_代码/team_panel.py --chronos "runs/models/chronos" --output "./common_Qlib_FT" --mode FT --peer "模型一" "./peer1_results" "predictions_test.parquet" --peer "模型二" "./peer2_results" "predictions_test.parquet"
```

生成面板后，沿用团队约定的 Q5/Q10、成交成本和容量设置。
