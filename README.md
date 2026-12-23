# 量化金融与深度学习期末项目

## 最新数据与五分组回测（2026-12-23）

当前比较五种独立预测：Chronos ZS、Chronos FT、TimesNet、iTransformer、LSTM，另设同成本同容量的等权EW基线。原始预测输入固定于`cf59472`，没有重新训练或融合模型。

六数据集的每个共同预测横截面均至少100个标的。日频实际193—200、200、164—182个；三套高频输入均100个。日频Q5目标33—40只，高频输入Q5目标20只。

- [更新版金融指标工作簿](report/回测结果分析/五分组_扩容_20261223/五分组金融指标对比_更新版.xlsx)
- [更新版分析报告HTML及完整包](report/回测结果分析/五分组_扩容_20261223/)
- [228账户逐期数据及核验](backtest/outputs/五分组_扩容_20261223/)
- [新版五分组代码](backtest/expanded_q5/)
- [18份行情输入说明](data/README.md)
- [扩容原始数据来源包](data/raw/日频扩容_20261209/)

已经实际执行228个Qlib账户并独立对账。30个Q5模型组合中14个净收益为正、0个跑赢匹配EW、0个通过5%BH-FDR正向检验；14个期末仍有受限持仓。当前结果未证明额外的交易价值，账面残值不等于全部已实现收益。

```bash
python -m pip install -r backtest/expanded_q5/requirements.txt
python backtest/run_q5_backtest.py --check-inputs-only
python backtest/run_q5_backtest.py --output backtest/outputs/五分组_扩容_新运行 --workers 2
```

复现使用空输出目录，执行全部账户并生成CSV、PNG与HTML；工作簿是本次单独核验的冻结快照。代码通过输入指纹允许后续结果发布提交，并防止悄悄换用其他行情或预测。

完整ZIP和原始来源ZIP使用Git LFS。仅重放已有预测无需下载模型大权重，可用Git LFS按需获取归档。旧三模型TopK入口及旧216账户结果保留为历史实验，不能混作当前五种预测的结果。

## 历史整理记录（2026-12-06）

按提供的 Word 目录方案整理的三模型、六数据集实验仓库。原始数据、模型权重、预测和指标来自本次提供的六个压缩包；整理过程未重新训练模型或改写实验结果。回测代码随后由 `回测.zip` 补充，已适配本仓库目录。

```text
.
├── README.md
├── requirements.txt
├── .gitignore
├── .gitattributes
├── data/
│   ├── raw/                  # 四类附件数据及项目包内的原始数据
│   ├── processed/            # 已有统一实验输入：daily/、intraday/
│   ├── data.py               # 共享读取、标签和样本逻辑
│   ├── catalog.json          # 12 个实验输入文件的原始 SHA-256
│   └── README.md
├── models/
│   ├── Chronos/              # 代码、formal-results-gpu/、检查点、日志
│   ├── TimesNet/             # 代码及 results/
│   └── iTransformer/         # 代码及 results/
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

## 依赖与入口

`requirements.txt` 汇总三个模型附件中的依赖列表。Chronos 还需要其原 README 中说明的 `chronos` 源码模块与基础预训练权重；本次附件没有提供该源码或基础权重。已上传的检查点是实验微调后的冻结结果。

目录移动后，已调整共享数据路径和 iTransformer 的项目根目录解析。模型结构、样本定义、训练逻辑与已有预测没有改动。新结果建议写入独立目录，保留原实验输出：

```bash
python -m pip install -r requirements.txt
cd models/TimesNet
python run.py --output rerun --device cpu
```

在仓库根目录运行 iTransformer：

```bash
python models/iTransformer/run.py --project-root . --output models/iTransformer/rerun
```

Chronos 已有结果位于 `models/Chronos/formal-results-gpu/`。原模型 README 保留历史实验说明，涉及旧目录的命令需按本仓库目录执行。

## 文件整理与待补充内容

六个压缩包均已解压归类，修复了部分 ZIP 内中文文件名编码。忽略 macOS 元数据与 Python 缓存。包内重复的原始数据保留在 `data/raw/项目原始数据/`，便于追溯；独立数据附件的下载脚本、来源响应、质量报告与元数据均保留。

`data/上传文件清单.json` 记录附件到仓库的路径映射与原始 SHA-256。其中六个 Python 文件只做了目录适配，清单另列整理后的指纹。该清单用于追溯上传，不代表重新验证全部金融实验结论。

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
