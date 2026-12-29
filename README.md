# 量化金融与深度学习期末项目

本项目比较四类时序预测模型在不同金融市场中的表现，并将预测信号接入统一的 Qlib 回测流程。研究覆盖 A 股、美股和加密货币的日频及高频行情，构建五分组（Q5）和十分组（Q10）投资组合实验。

项目按以下顺序进行：

```text
六套行情数据及 Train / Valid / Test 划分
    ↓
构建历史窗口与预测目标
    ↓
训练或运行 TimesNet、iTransformer、LSTM、Chronos
    ↓
导出五种方法的测试集预测
    ↓
在共同标的和共同交易时点上形成 Q5 / Q10 分组
    ↓
使用统一的成本、仓位和成交量规则运行 Qlib 回测
    ↓
保存预测指标、账户记录及实验报告所需的分析表
```

Chronos 分别以零样本预测（ZS）和微调预测（FT）参与比较，因此回测共有五组预测信号。仓库提供正式数据、正式测试集预测和回测结果。复现已提交的 Q5/Q10 实验时，可以直接使用这些预测文件，无须重新训练模型。

## 仓库结构与阅读顺序

| 目录 | 内容 | 详细说明 |
| --- | --- | --- |
| `data/` | 六套已划分的行情数据 | [数据 README](data/README.md) |
| `models/TimesNet/` | TimesNet 训练代码、预测及指标 | [TimesNet README](models/TimesNet/README.md) |
| `models/iTransformer/` | iTransformer 训练代码、共享样本准备及预测 | [iTransformer README](models/iTransformer/README.md) |
| `models/LSTM/` | LSTM 运行入口及预测，与 iTransformer 共用部分数据和训练代码 | [LSTM README](models/LSTM/README.md) |
| `models/Chronos/` | Chronos-ZS、Chronos-FT 的运行代码和预测 | [Chronos README](models/Chronos/README.md) |
| `backtest/` | 预测对齐、分组、Qlib 账户、分析表及正式结果 | [回测 README](backtest/README.md) |

建议先阅读本文件了解完整流程，再进入相应模块 README 查看模型参数、文件格式和运行细节。下文命令均从**仓库根目录**执行。

## 一、数据与实验划分

项目使用 18 个 Parquet 文件，构成六套数据集。每套数据均提供 `train`、`valid`、`test` 三个时间分段。

| 数据集标识 | 市场与频率 | Train | Valid | Test |
| --- | --- | --- | --- | --- |
| `cn_daily` | A 股日频 | 2020—2023 | 2024 | 2025 |
| `us_daily` | 美股日频 | 2020—2023 | 2024 | 2025 |
| `crypto_daily` | 加密货币日频 | 2020—2023 | 2024 | 2025 |
| `cn_hourly` | A 股 60 分钟 | 2022 | 2023 年上半年 | 2023 年下半年—2024 年底 |
| `us_hourly` | 美股 60 分钟 | 2022 | 2023 年上半年 | 2023 年下半年—2024 年底 |
| `crypto_4h` | 加密货币 4 小时 | 2022 | 2023 年上半年 | 2023 年下半年—2024 年底 |

`train` 用于模型训练，`valid` 用于选择权重和参数，`test` 用于最终预测评估及回测。正式数据文件位于 `data/日频/` 和 `data/高频/`，随仓库提供。实验复现从这些已划分的文件开始，无须另行下载私有数据。

A 股日频使用复权开盘价 `adj_open` 构建模型输入，其余数据集使用 `open`。模型以每个标的最近 64 根 K 线的开盘价对数收益为历史窗口。日频预测任务包含未来 1、5 根 K 线，高频任务包含未来 1、4 根 K 线。用于组合回测的预测另以 `trade` 标识。数据来源、字段、各分段行数与标的数见[数据 README](data/README.md)。

## 二、模型与预测文件

| 方法 | 在本项目中的作用 | 运行说明 |
| --- | --- | --- |
| TimesNet | 从收益窗口提取周期和多尺度时序特征 | [查看说明](models/TimesNet/README.md) |
| iTransformer | 使用 Transformer 编码收益窗口 | [查看说明](models/iTransformer/README.md) |
| LSTM | 提供循环神经网络基线 | [查看说明](models/LSTM/README.md) |
| Chronos-ZS | 使用原始 Chronos-T5-Small 权重直接预测 | [查看说明](models/Chronos/README.md) |
| Chronos-FT | 在训练集上微调 Chronos，并用验证集选择权重 | [查看说明](models/Chronos/README.md) |

各模型分别在六套数据上生成预测。TimesNet、iTransformer 和 LSTM 的正式测试集文件位于各自的 `results/<dataset>/predictions_test.parquet`。Chronos 的零样本与微调测试集文件位于 `models/Chronos/Chronos_test_predictions/<dataset>/`。合计有 **6 套数据 × 5 种方法 = 30 份**正式测试集预测。

回测使用预测中的标的、信号时间、入场时间、退出时间及 `score`，只读取 Test 分段的 `trade` 预测，并在五种方法共同覆盖的交易键上比较模型。正式输入路径集中记录在 [`backtest/qlib_backtest_config.json`](backtest/qlib_backtest_config.json)，文件内容指纹记录在 [`backtest/frozen_inputs.json`](backtest/frozen_inputs.json)。

## 三、统一回测设计

对每套数据、每种方法，回测按同期预测分数排序，分别形成 Q1—Q5 或 Q1—Q10。最高组对应分数最高的一组标的。目标组采用等权配置；同一期共同样本中的全部标的组成等权基准账户。每个交易时点要求至少有 100 个共同标的。

Q5 与 Q10 使用相同的正式预测、行情和执行规则。账户初始资金为 1,000 万本币，目标仓位为 98%，保留 2% 现金缓冲。正式账户对前一已知 K 线和执行 K 线的成交量均施加 10% 上限，并按各市场设置交易成本与交易单位。项目还为最高组及基准运行成本和容量对照。高频行情用于生成信号，正式 `trade` 任务按交易日开盘至下一交易日开盘的非重叠区间执行。

这些规则由 `backtest/` 中的配置和代码实现。参数及账户输出结构见[回测 README](backtest/README.md)。

## 四、复现已提交的 Q5/Q10 实验

### 1. 获取仓库并创建回测环境

建议使用 Python 3.12。以下示例适用于 macOS 或 Linux。

```bash
git clone https://github.com/wwwaziiiwly/quant-finance-deep-learning-project.git
cd quant-finance-deep-learning-project

python3.12 -m venv .venv-backtest
source .venv-backtest/bin/activate
python -m pip install -r backtest/requirements.txt
```

回测环境的依赖清单位于 `backtest/requirements.txt`，包含 Qlib、NumPy、pandas、PyArrow 和 Matplotlib。模型训练使用各自的依赖清单，建议分别创建环境。

### 2. 核对正式输入并预检

以下命令先核对正式输入的文件指纹，再构建共同预测样本、分组和行情预检数据。这一步不运行完整 Qlib 账户。

```bash
python backtest/run_q5_backtest.py --check-inputs-only
python backtest/run_q5_backtest.py --preflight-only
python backtest/run_q10_backtest.py --preflight-only
```

如果文件缺失或内容与正式输入清单不一致，程序会停止并报告相应路径。预检通过后，再运行完整回测。

### 3. 运行 Q5、Q10 与配对比较

```bash
python backtest/run_q5_backtest.py --output runs/q5
python backtest/run_q10_backtest.py --output runs/q10

python backtest/analyze_q5_q10_comparison.py \
  --q5-results runs/q5 \
  --q10-results runs/q10 \
  --output runs/comparison
```

请为新实验指定空的输出目录。完整运行会生成各模型、数据集和分组的账户记录，并生成相应汇总表。正式提交的结果保存在 `backtest/outputs/`，上述命令将新运行结果写入 `runs/`。

## 五、从模型训练开始复现

若需重新生成预测，应先使用仓库中的 `data/` 文件，按模型分别准备环境和运行训练入口。各模型的完整参数及输出说明以对应模块 README 为准。

TimesNet：

```bash
python -m pip install -r models/TimesNet/model/requirements.txt

python models/TimesNet/model/run.py \
  --data-root data \
  --output runs/models/timesnet \
  --device cpu \
  --threads 4 \
  --epochs 60 \
  --patience 15 \
  --batch-size 256 \
  --inference-batch-size 512
```

iTransformer 和 LSTM 共用样本准备步骤。两者分别使用各自的运行入口。安装依赖时请先阅读本节末尾的模型环境说明。

```bash
python models/iTransformer/prepare_samples.py

python models/iTransformer/run.py \
  --project-root . \
  --output runs/models/itransformer

python models/LSTM/run.py \
  --project-root . \
  --output runs/models/lstm
```

Chronos 运行需要与代码校验值一致的原始 Chronos-T5-Small 权重。先按 [Chronos README](models/Chronos/README.md) 安装环境并准备权重，再检查数据准备步骤，最后执行零样本和微调实验。

```bash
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

模型重训结果写入各自的 `runs/models/` 目录。当前正式 Q5/Q10 回测指向仓库中已提交的 30 份测试集预测。若要比较**新训练产生的预测**，需要先核对预测字段、时间划分与交易时点，再建立对应的输入配置和结果目录。

**模型环境说明：**当前 `models/iTransformer/requirements.txt` 固定了 `torch==2.15.0`，LSTM 的依赖清单也引用该文件。该版本尚未在本次 README 整理中完成安装核验，因此 iTransformer/LSTM 的重训环境仍需核对依赖版本。已提交预测的回测使用独立的 `backtest/requirements.txt`。

## 六、提交产物

- 模型预测指标和预测文件保存在各模型的结果目录，具体文件说明见各模型 README。
- 正式 Q5 结果位于 [`backtest/outputs/五分组/`](backtest/outputs/五分组/)，正式 Q10 结果位于 [`backtest/outputs/十分组/`](backtest/outputs/十分组/)。
- 两种分组方式的配对比较表位于 [`backtest/outputs/Q5_Q10综合比较/`](backtest/outputs/Q5_Q10综合比较/)。
- 每组结果中的 `qlib_results/` 保存账户级记录，包含指标、逐期收益、持仓、成交和运行审计信息。

实验结论、图表解释及不同模型的表现讨论见项目报告。本 README 提供项目全貌、代码入口和复现顺序。
