# 量化金融与深度学习期末项目

比较 TimesNet、iTransformer、LSTM、Chronos 零样本（ZS）和微调（FT）五种预测，在 A 股、美股、加密货币的日频与小时／4小时输入上构建 Q5、Q10 组合。回测读取已提交的 Test 预测，不重新训练模型。

## 正式结果

| 内容 | 报告与表格 | 完整账户记录 |
| --- | --- | --- |
| 五分组 Q5 | [金融指标与 HTML](backtest/outputs/五分组/) | [Qlib 账户](backtest/outputs/五分组/qlib_results/) |
| 十分组 Q10 | [金融指标与 HTML](backtest/outputs/十分组/) | [Qlib 账户](backtest/outputs/十分组/qlib_results/) |
| Q5 与 Q10 比较 | [配对指标与 HTML](backtest/outputs/Q5_Q10综合比较/) | 复用上面两组账户 |

正式结果使用统一的 **98%目标仓位、2%现金缓冲、1000万本币初始资金、10%双成交量上限**。每期共同预测横截面至少100个标的；日频 Q5 约33—40只、Q10约17—20只，高频输入 Q5为20只、Q10为10只。容量限制可能使实际持仓保留组外旧标的。

[结果索引与历史版本](docs/结果索引.md)说明各目录的用途。2026-12-23 的 Excel 与 ZIP 是99.5%仓位的历史快照，不能替代本版结果，也不能与98%仓位的 Q10 直接比较。

## 从仓库根目录复现

建议使用 Python 3.12。回测不需要 GPU、Chronos 原始权重或 LFS 归档压缩包。

```bash
git lfs install
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/wwwaziiiwly/quant-finance-deep-learning-project.git
cd quant-finance-deep-learning-project
python3.12 -m venv .venv-backtest
source .venv-backtest/bin/activate
python -m pip install -r requirements.txt
python scripts/check_repository.py
python backtest/run_q5_backtest.py --preflight-only
python backtest/run_q10_backtest.py --preflight-only
```

Windows创建环境可使用 `py -3.12 -m venv .venv-backtest`，PowerShell 使用 `.venv-backtest\Scripts\Activate.ps1` 激活环境；跳过 LFS 下载可先设置 `$env:GIT_LFS_SKIP_SMUDGE="1"`，再执行克隆命令。已下载仓库时从创建环境开始即可。

正式结果已经提交。重新运行时另选空目录，保留提交中的结果：

```bash
python backtest/run_q5_backtest.py --output runs/q5
python backtest/run_q10_backtest.py --output runs/q10
python backtest/analyze_q5_q10_comparison.py --q5-results runs/q5 --q10-results runs/q10 --output runs/comparison
```

只重新生成报告，不重跑账户：

```bash
python backtest/analyze_group_results.py --results backtest/outputs/五分组/qlib_results --output runs/q5_report --groups 5
python backtest/analyze_group_results.py --results backtest/outputs/十分组/qlib_results --output runs/q10_report --groups 10
python backtest/analyze_q5_q10_comparison.py --output runs/comparison_report
```

更多参数及输出说明见 [backtest/README.md](backtest/README.md)。所有命令均从仓库根目录执行；显式传入的相对路径按终端当前目录解释，默认输入由脚本位置确定。

## 数据、模型与环境

- 正式行情位于 [`data/日频/`](data/日频/) 与 [`data/高频/`](data/高频/)；六套数据共18份 Train/Valid/Test Parquet，获取与口径见下文。
- [预测接口](docs/预测接口.md)：五种预测的正式路径、字段与输入版本。
- [环境说明](docs/环境说明.md)：回测环境与各模型训练环境的依赖清单。模型训练使用独立环境，避免不同 NumPy／PyTorch 版本相互覆盖。
- 模型运行说明：[Chronos](models/Chronos/Chronos_代码/README.md)、[TimesNet](models/TimesNet/model/README.md)、[iTransformer](models/iTransformer/README.md)、[LSTM](models/LSTM/README.md)。
- [代码检查记录](docs/代码检查记录.md)：本次路径、模块与复现检查范围。

## 数据获取、切分与来源

克隆仓库即可取得用于训练、预测和回测的18份正式 Parquet；无需另行下载数据商原始响应。每个市场目录只有 `train.parquet`、`valid.parquet`、`test.parquet`。这三个文件名确定数据切分；模型及回测使用仓库内的这些文件，不重新划分。

| 数据集 | Train | Valid | Test | 标的数（Train / Valid / Test） |
| --- | --- | --- | --- | ---: |
| A股日频 | 2020–2023 | 2024 | 2025 | 200 / 200 / 200 |
| 美股日频 | 2020–2023 | 2024 | 2025 | 200 / 200 / 200 |
| 加密货币日频 | 2020–2023 | 2024 | 2025 | 200 / 200 / 182 |
| A股60分钟 | 2022 | 2023年1–6月 | 2023年7月–2024年12月 | 100 / 100 / 100 |
| 美股60分钟 | 2022 | 2023年1–6月 | 2023年7月–2024年12月 | 100 / 100 / 100 |
| 加密货币4小时 | 2022 | 2023年1–6月 | 2023年7月–2024年12月 | 100 / 100 / 100 |

日频文件记录 `instrument`、`session_date`、UTC 开收盘时点及量价字段；高频文件记录 `datetime`、`instrument`、OHLC、`volume`、`amount` 等字段。日频 A 股建模价格使用 `adj_open`，其他数据集使用 `open`；具体样本和交易标签由模型读取模块定义。高频是输入 K 线间隔，回测按非重叠的日级交易持有期执行。

数据来源与处理口径：A股日频主要来自 BaoStock，部分缺失行情由腾讯财经补充；美股日频使用 Nasdaq 发布的行情，部分异常值经过独立来源核验；加密货币为 Binance USDT 现货。高频数据的采集来源分别为 BaoStock、Alpaca 历史行情与 Binance 行情。原始响应、下载脚本和采集过程材料不包含在当前精简目录中，因此仅凭本仓库不能从数据商逐字节重建原始行情。不同来源的复权口径、美股拆股和分红处理、币种及历史成分股可得性偏差，均是解释模型与回测结果时的限制；不要将已提交行情表述为无偏的历史可交易全集。

18份正式数据的 SHA-256 记录在 [冻结输入清单](backtest/frozen_inputs.json)；从仓库根目录运行 `python scripts/check_repository.py` 可连同预测和回测产物一起校验。本次整理只移除非正式输入材料，不改动18份 Parquet 的内容或路径。

## 执行边界

最高分组按信号分数排序后等权配置；基准为同一期全部共同标的等权账户，成本和容量规则一致。小时／4小时指输入频率，交易使用日级非重叠开盘到开盘持有期。夏普的无风险利率取0。

成交量限制是 K 线级近似，未模拟完整盘口、冲击成本、A股涨跌停及历史税费变化。期末仅按原执行规则尝试平仓，不能成交的仓位保留估值；账面收益不等于全部已实现收益。模型准确率与组合收益均不构成实盘表现保证。
