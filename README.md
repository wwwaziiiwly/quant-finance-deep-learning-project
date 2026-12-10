# 量化金融与深度学习期末项目

仓库包含六个扩容日频与高频数据集、模型训练入口、历史模型结果和 Qlib 回测。扩容实验的预处理和运行命令见下方。

```text
.
├── README.md
├── requirements.txt
├── .gitignore
├── .gitattributes
├── data/
│   ├── 日频/                  # 三个市场各一套 train、valid、test Parquet
│   ├── 高频/                  # 三个市场各一套 train、valid、test Parquet
│   ├── data.py               # 共享读取、标签和样本逻辑
│   ├── prepare_samples.py     # 生成训练所需的共同样本清单
│   ├── catalog.json          # 输入文件的 SHA-256
│   └── README.md
├── models/
│   ├── Chronos/              # 代码、formal-results-gpu/、检查点、日志
│   ├── TimesNet/             # 代码及 results/
│   ├── iTransformer/         # 两个模型的训练入口及历史 iTransformer 结果
│   └── LSTM/                 # LSTM 训练运行时生成
├── backtest/
│   ├── run_q5_backtest.py          # 固定五分组的便捷入口
│   ├── run_qlib_group_backtest.py  # 正式 Qlib 五分组/十分组入口
│   ├── run_group_backtest.py       # 共同样本与辅助分组分析
│   ├── qlib_strategies.py
│   ├── qlib_backtest_config.json
│   ├── QLIB回测运行说明.md
│   ├── Qlib回测协作流程说明.md
│   └── outputs/                  # 回测运行后生成结果
├── report/
│   ├── 模型结果分析/          # 附件中的两份 HTML 报告副本
│   ├── 回测结果分析/          # 五分组指标工作簿、HTML报告与完整包
│   ├── 最终报告/              # 待补充
│   └── PPT/                  # 待补充
└── 分工说明.md                # 待填写实际成员与分工
```

## 下载

Chronos 的六个 `model.safetensors` 文件使用 Git LFS。安装 Git LFS 后克隆并取回权重：

```bash
git lfs install
git clone https://github.com/wwwaziiiwly/quant-finance-deep-learning-project.git
cd quant-finance-deep-learning-project
git lfs pull
```

## 复现扩容版 iTransformer 与 LSTM

从仓库根目录运行。数据随仓库提供，脚本从自身位置定位 `data/日频/` 和 `data/高频/`。这两组 CPU 实验使用 Python 3.11，依赖见 [模型 requirements.txt](models/iTransformer/requirements.txt)。

```bash
conda create -n quant-finance python=3.11 pip -y
conda activate quant-finance
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r models/iTransformer/requirements.txt
python -B -X utf8 data/prepare_samples.py
python -B -X utf8 models/iTransformer/run.py --model itransformer
python -B -X utf8 models/iTransformer/run.py --model lstm
```

模型读取相同的六份共同样本清单。默认输出写入 `models/iTransformer/reproduced/` 和 `models/LSTM/reproduced/`，每份目录包含 `all_metrics.csv`、预测 Parquet、接口 CSV、训练日志及最佳权重。预处理和训练均支持 `--datasets cn_hourly` 等子集选择。标的数、数据区间和时点约定见 [数据说明](data/README.md)。

仓库中的扩容结果包含训练、验证、测试预测 Parquet、训练日志、最佳权重和指标。可用汇总表核对复现结果。 [iTransformer 指标](models/iTransformer/expanded-results/all_metrics.csv) · [LSTM 指标](models/LSTM/expanded-results/all_metrics.csv)

## 其他模型入口

TimesNet 与 Chronos 的入口使用同一数据加载模块。TimesNet 从仓库根目录运行：

```bash
python -m pip install -r models/TimesNet/requirements.txt
python models/TimesNet/run.py --output models/TimesNet/rerun --device cpu
```

Chronos 的训练还需要其 README 所列的 `chronos` 源码模块和基础预训练权重。历史结果位于 `models/Chronos/formal-results-gpu/`。

## 文件整理与待补充内容

已补充 `backtest/` 中的统一 Qlib 回测代码、配置说明和协作说明。使用已安装 pyqlib 0.9.7 的 Python 环境，按 [回测运行说明](backtest/QLIB回测运行说明.md) 分别运行五分组和十分组。脚本默认从自身位置定位仓库根目录，并读取 `models/` 下的三模型预测。

Q5 已完整执行并生成金融指标与审计文件，执行入口为 `backtest/run_q5_backtest.py`。主结果采用同成本基准及成交量约束；全额成交分组仅作参考。逐期结果位于 `backtest/outputs/五分组_qlib/`，指标工作簿、HTML报告和完整结果包位于 `report/回测结果分析/五分组/`。Q10、课程最终报告、PPT 和实际成员分工仍待补充。

## 五分组回测成果

- [金融指标工作簿](report/回测结果分析/五分组/五分组金融指标对比.xlsx)：10个工作表，包含年化收益、夏普、回撤、成本、持仓和统计检验。
- [分析报告（HTML）](report/回测结果分析/五分组/五分组回测分析报告.html)。
- [完整结果包](report/回测结果分析/五分组/Q5完整回测结果包.zip)：含代码、报表、审计与完整运行记录。
- [逐期回测数据](backtest/outputs/五分组_qlib/)；[18个Q5组合的完整指标CSV](backtest/outputs/五分组_qlib/Q5金融指标完整对比.csv)。

已执行并一键复现216个Qlib账户：144个全额成交分组/成本参考账户，加72个成交量受限Q5/基准/成本账户。主表采用成交量约束；全额成交结果仅作参考。

18个Q5组合中8个获得正净收益，5个跑赢同成本等权基准，0个通过18项BH-FDR校正；6个加密货币组合期末仍有受限持仓，损益尚未全部实现。现有证据不能证明稳定实盘交易价值。高频输入测试仅覆盖约两个月，年化数值不能视为全年已实现业绩。

使用已安装依赖的Python3.12环境，从仓库根目录运行：

```bash
python -m pip install -r backtest/requirements.txt
python backtest/run_q5_backtest.py
```

运行会生成CSV、图表和HTML报告，不会重新训练模型。Q10若要与本结果比较，需要统一交易、费用、等权、现金缓冲和容量设定。
