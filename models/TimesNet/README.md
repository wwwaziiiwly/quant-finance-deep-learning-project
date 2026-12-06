# TimesNet 六数据集 Benchmark

本项目完成 TimesNet 在 A 股、美股、加密货币的日频与日内六套数据上的训练、验证、完整测试期预测、基础指标与高波动压力检验。

## 目录

| 文件 | 用途 |
|---|---|
| `../data/data.py` | 团队共享的数据、切分、窗口、标签和市场状态逻辑 |
| `model.py` | TimesNet 的 FFT 周期发现、二维周期块和多尺度卷积实现 |
| `run.py` | 六套数据训练、验证选模、预测导出、指标与对齐审计 |
| `evaluate.py` | MAE、MSE、IC、RankIC、稳定性和压力期指标 |
| `report.py` | 生成独立 HTML 正式报告 |
| `EXPERIMENT_PROTOCOL.md` | 团队共享实验协议与评测口径 |
| `results/` | 样本清单、权重、预测、指标、运行记录和正式报告 |

## 已冻结的公平比较口径

- 使用项目根目录 `data/` 中冻结的 64 步历史收益输入、六套数据、时间切分和样本键。
- 复用相同开盘价、对数收益、短期/较长期标签、信号、入场与退出时间。
- 验证集按短期 RankIC 优先、MAE 并列判定选择检查点。
- 测试集只在模型与评测规则冻结后运行。
- 运行前审计 `samples.parquet`：键、顺序和分类必须精确匹配，浮点标签只容许 1e-12 以内的运行环境舍入差异，并在评测前使用冻结的公共标签；超出容差立即终止。

## 本机复现

本机可用的依赖环境是 `/opt/anaconda3/bin/python`。训练直接读取项目根目录的共享数据目录。

```bash
cd TimesNet

/opt/anaconda3/bin/python run.py \
  --reference-results ../Chronos/results \
  --output results \
  --device cpu

/opt/anaconda3/bin/python report.py \
  --results results \
  --output TimesNet_结果报告.html
```

## 输出

每套数据目录包含：

- `samples.parquet` 与 `coverage.csv`；
- `best_weights.pt` 与 `training.json`；
- `predictions_train.parquet`、`predictions_valid.parquet`、`predictions_test.parquet`；
- `metrics.csv`，包含全体与 normal/high 波动分组结果；
- `interface/` 下的验证集、测试集 CSV，供团队统一合并。

项目根目录还会生成 `results/alignment_audit.json`、`results/all_metrics.csv` 和 HTML 报告。

## 当前边界

正式 Qlib 回测与跨模型显著性比较不在单模型阶段单独完成；它们应在三种模型全部导出预测后，使用共同样本和完全一致的交易规则统一运行。

## 实现说明

TimesNet 代码是面向本课程统一输入的轻量复现，并非复制官方仓库。核心结构保留 FFT 周期发现、二维周期重排、多尺度卷积和自适应周期聚合。报告中应明确披露这一点。
