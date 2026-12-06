# 量化金融与深度学习期末项目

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
│   ├── run_qlib_group_backtest.py  # 正式 Qlib 五分组/十分组入口
│   ├── run_group_backtest.py       # 共同样本与辅助分组分析
│   ├── qlib_strategies.py
│   ├── qlib_backtest_config.json
│   ├── QLIB回测运行说明.md
│   ├── Qlib回测协作流程说明.md
│   └── outputs/                  # 回测运行后生成结果
├── report/
│   ├── 模型结果分析/          # 附件中的两份 HTML 报告副本
│   ├── 回测结果分析/          # 待补充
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

本次仅完成代码接入与路径检查；统一 Q5/Q10 正式回测产出、最终报告、PPT 和实际成员分工仍待补充。
