# Q5 与 Q10 Qlib 回测

本目录将 TimesNet、iTransformer、LSTM、Chronos-ZS 和 Chronos-FT 的正式测试预测接入 Qlib，在六套行情上运行五分组、十分组及配对比较。

## 输入与代码

预测文件和数据集路径记录在 `qlib_backtest_config.json`；`frozen_inputs.json` 记录正式行情、预测及数据读取模块的文件指纹。

| 模块 | 作用 |
| --- | --- |
| `project_paths.py`、`prediction_panel.py` | 定位正式输入，建立五模型共同样本和排名分组 |
| `refreshed_inputs.py`、`market_settings.py` | 构建 Qlib 行情，设置资金、成本和交易单位 |
| `qlib_equal_weight.py`、`strict_exchange.py` | 形成等权目标，执行成交量、现金和交易单位规则 |
| `run_group_complete.py`、`run_group_backtest.py` | 执行账户并保存指标、收益、持仓、成交与运行记录 |
| `run_q5_backtest.py`、`run_q10_backtest.py` | 五分组和十分组入口 |
| `analyze_group_results.py`、`report_detail.py` | 生成单组指标与分析表 |
| `analyze_q5_q10_comparison.py` | 生成两种分组的配对比较表 |

输入文件映射由 `qlib_backtest_config.json` 提供；实际交易成本由 `market_settings.py` 设置。

## 实验设置

六套数据覆盖 A 股、美股和加密货币的日频与小时／4 小时行情。每种模型使用 Test 分段的 `trade` 预测；同一期在五模型共同覆盖的标的上按预测分数排序，分别形成 Q1–Q5 或 Q1–Q10。每组采用等权目标，共同样本内的全体标的组成 EW 基准。

初始资金为 1,000 万本币，目标仓位为 98%，现金缓冲为 2%。正式分组和 EW 账户采用前一已知 K 线与执行 K 线成交量的 10% 双上限；最高组及 EW 另运行容量对照。最高组及 EW 还运行零成本、正常成本和双倍成本情景。

基础成本为：A 股买入 5 bps、卖出 10 bps、每笔最低 5 元；美股买卖各 5 bps；加密货币买卖各 10 bps。A 股按 100 原始股交易单位执行，美股按整股执行，加密货币支持小数持仓。

日频测试覆盖 2025 年；高频输入的测试覆盖 2023 年下半年至 2024 年末，组合按交易日开盘执行。结果记录收益、年化收益、夏普、回撤、换手、成交、实际持仓和期末账户价值。

## 从仓库根目录运行

```bash
python -m pip install -r backtest/requirements.txt
python backtest/run_q5_backtest.py --check-inputs-only

python backtest/run_q5_backtest.py --preflight-only
python backtest/run_q10_backtest.py --preflight-only

python backtest/run_q5_backtest.py --output runs/q5
python backtest/run_q10_backtest.py --output runs/q10

python backtest/analyze_q5_q10_comparison.py \
  --q5-results runs/q5 \
  --q10-results runs/q10 \
  --output runs/comparison
```

`--check-inputs-only` 用于核对正式输入文件。新运行的账户和分析结果写入指定的 `runs/` 目录。

## 正式结果

- `outputs/五分组/`：Q5 分组指标、模型排名、金融指标、成本及容量分析表，以及完整账户记录。
- `outputs/十分组/`：Q10 对应的指标、分析表及完整账户记录。
- `outputs/Q5_Q10综合比较/`：配对核心指标、逐期相对表现、分组包含关系、执行与集中度、成本和容量取舍表。

五分组和十分组目录中的 `qlib_results/` 保存正式账户；`无容量约束对照/` 保存匹配的容量情景账户。各数据集目录包含账户指标、逐期收益、Qlib 报告、持仓、成交、行情及输入和运行记录。
