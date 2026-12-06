# Chronos 六数据集 Benchmark

Chronos 使用项目根目录的共享数据模块 `../data/data.py`。该模块是六个市场—频率数据集的唯一数据、时间切分、标签和窗口来源；Chronos、TimesNet 与 iTransformer 均据此对齐样本。

日频统一按 2020–2023 / 2024 / 2025 切分，日内统一按 2024 年 1–8 / 9–10 / 11–12 月切分。各模型使用相同的有效样本键比较。

## 文件

| 文件 | 用途 |
|---|---|
| `../data/data.py` | 团队共享的市场日历、收益率、时间切分、标签与窗口 |
| `run.py` | Chronos 微调、验证选轮次、零样本与微调推理 |
| `evaluate.py` | MAE、MSE、横截面 RankIC、开盘价组合模拟 |
| `report.py` | 从保存的结果生成独立 HTML 报告 |
| `results/` | 六套样本清单、覆盖统计及可用的 Chronos 输出 |

## 复现

Python 3.12 已用于本次试跑。另行安装与你的 CPU 或 CUDA 匹配的 PyTorch，并安装 `requirements.txt` 中的包。令 `PYTHONPATH` 指向 `chronos-forecasting-main/src`，并将 Hugging Face `amazon/chronos-t5-small` 的权重文件放在同一权重目录。

从 `Chronos/` 目录运行：

```bash
python -m pip install -r requirements.txt
python run.py --prepare-only
python run.py --weights /path/to/weights --device cuda
python report.py --results results --output Chronos_正式结果.html
```

不需要 `--data` 参数；`run.py` 会固定读取项目根目录的 `data/`。`--datasets cn_daily` 可单独运行 A 股日频。默认顺序为 A 股日频、美股日频、币安日频、A 股小时、美股小时、币安 4 小时。

## 训练与评测

每套数据独立从原始权重初始化。历史窗口固定为 64 步，目标市场微调使用 AdamW、学习率 0.0001、两轮、64 窗口/批。以验证集短期 RankIC 选择检查点，MAE 用于并列选择；测试集不参与选模。每个预测窗口采样 32 条轨迹，先沿轨迹累计持有期对数收益，再取中位数。固定种子为 42。

正式运行导出训练、验证、测试的逐样本预测。共享样本键包含数据集、标的、信号时点及预测跨度；交易入场与退出时点直接使用样本清单，不重复顺延。

现有 `results/`、`formal-results-gpu/` 和 HTML 报告是已完成实验的冻结输出；本次共享数据入口调整不修改它们，也不要求重新运行。课程要求的统一 Qlib 回测将在三个模型最终预测冻结后另行接入。
