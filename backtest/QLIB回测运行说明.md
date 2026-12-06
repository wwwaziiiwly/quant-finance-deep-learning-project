# Qlib 五分组 / 十分组统一回测

## 已实际验证的 Q5 完整入口

在已安装 `backtest/requirements.txt` 依赖的 Python 3.12 环境中，从仓库根目录运行：

```bash
python backtest/run_q5_backtest.py
```

本入口现执行 216 个 Qlib 账户：完整 Q1–Q5 全额成交参考、同成本等权基准、Q5 的零/基础/双倍成本，以及带 10% 前期已知量和本期实际量双重上限的可成交性检验。容量约束结果为主表，全额成交仅作为参考。目标组内等权，现金缓冲为 0.5%，记录每笔真实模拟成交、部分成交和期末残留持仓。

默认输出 `backtest/outputs/五分组_qlib/`。入口最后自动生成金融指标 CSV、净值图和 HTML 报告；容量约束账户的原始记录另在 `容量约束测试/` 下。本次已实际执行并核对 18 份输入指纹、账户净值、成本和现金约束。期末受限持仓按市价计价，不视作已全部兑现利润。

下文保留的 `run_qlib_group_backtest.py` 是原通用 TopK 入口。Q5 主结果使用新的 `run_q5_complete.py` 和 `qlib_equal_weight.py`。若要与 Q10 比较，Q10 也需按相同等权、现金缓冲、基准成本和容量口径重跑。

## 这是什么

`run_qlib_group_backtest.py` 在 **pyqlib 0.9.7** 环境中运行，通过 Qlib 的 `SimulatorExecutor` 和 `TopkDropoutStrategy` 完成实际交易执行。三个模型的正式 Test `score` 作为信号输入，Qlib 负责账户、持仓、成交、买卖成本、换手率和组合报告。

老师教程中直接复用的框架组件为：

- `qlib.backtest.backtest` / `SimulatorExecutor`；
- `TopkDropoutStrategy` 的分数排序选股与交易订单生成；
- `report_normal_1day` 风格的 `return`、`cost`、`bench`、`turnover`、`positions` 输出；
- 单边开仓/平仓成本、初始资金、成交价、交易频率等配置。

教程的中证500、TopK=50、沪深300基准、日收盘成交规则不适用于本项目，因而没有照搬。当前改为统一 Test 样本、Q5/Q10 最高分组、导出文件定义的下一期入场开盘价，以及同一横截面等权基准。

## Q5/Q10 如何映射为 Qlib 策略

每个 `signal_time` 内，先按模型 `score` 升序划分 Q1 到 QN，最高分组为 QN。Qlib 中的实际多头策略只买入 QN：

| 数据集横截面 | Q5 持仓数 | Q10 持仓数 |
|---|---:|---:|
| A 股 / 美股日频（19–20 个标的） | 4 | 2 |
| 加密日频 / 高频（10 个标的） | 2 | 1 |

策略采用 `topk = QN 持仓数`、`n_drop = topk`，使持仓始终更新为当期最高分组；若标的连续位于最高组，Qlib 会保留其持仓，避免无必要的卖出后立即买回。若有完全相同的预测分数，按标的代码确定性打破并列，与 Q 分组代码一致。

## 固定交易口径

1. 只读取三模型共同拥有的 Test 行，且仅 `horizon = trade`。
2. 每个市场—频率数据集独立执行 Qlib 回测；不建立跨币种混合组合。
3. 成交价为统一数据模块构造标签使用的入场 / 退出开盘价；脚本逐条核验 `log(exit_price / entry_price) = label`。
4. 信号在 `signal_time` 已形成，Qlib 在下一个交易日开盘执行；持有到导出 `exit_time`。
5. 交易成本和最小交易单位按市场设置，并对三模型、Q5/Q10 完全相同：

   | 数据集 | 买入成本 | 卖出成本 | 最低成本 | 最小交易单位 |
   |---|---:|---:|---:|---:|
   | `cn_daily`、`cn_hourly` | 5 bps | 10 bps | 5 CNY | 100 股 |
   | `us_daily`、`us_hourly` | 5 bps | 5 bps | 0 | 1 股 |
   | `crypto_daily`、`crypto_4h` | 10 bps | 10 bps | 0 | 不限制（可分数持仓） |

   A 股买入端为 5 bps 佣金假设；卖出端额外计入 5 bps 印花税。美股的 5 bps 为佣金、价差与开盘滑点的综合摩擦假设；Binance 现货采用普通用户单边 10 bps 的费率近似。
6. 初始资金为 1,000 万，在每个独立市场中视为该市场计价货币的标准化名义资金；只比较比例型指标，不比较跨币种的绝对盈亏。
7. 不设置一刀切的 A 股涨跌停阈值：当前 A 股样本同时含主板和创业板标的，统一 9.5% 阈值反而不准确。未模拟逐笔市场冲击、成交量容量约束、停牌和分板块涨跌停，运行结果会在 `execution_settings.csv` 中明确披露。
8. 基准为三个模型共同样本内全部标的的无成本等权实际收益（`EW benchmark`），不是沪深300或中证500。策略收益已扣除交易成本，因此对策略而言是保守比较。

## 运行

使用已安装 pyqlib 0.9.7 的 Python 环境，从仓库根目录运行。脚本默认根据自身位置定位仓库根目录，读取 `models/Chronos/`、`models/TimesNet/`、`models/iTransformer/` 和 `data/data.py`，不依赖个人电脑的绝对路径。

十分组：

```bash
python backtest/run_qlib_group_backtest.py \
  --n-groups 10 \
  --output backtest/outputs/十分组_qlib
```

五分组：

```bash
python backtest/run_q5_backtest.py
```

`run_q5_backtest.py` 固定使用五分组，复用统一 Qlib 引擎，默认输出到仓库的 `backtest/outputs/五分组_qlib/`。也可继续使用通用入口的 `--n-groups 5`。

如果需要指定其他项目副本，可额外传入 `--project-root /path/to/quant-finance-deep-learning-project`。显式指定的输出路径相对于当前工作目录，也可以指定绝对路径。默认 Q5 输出始终位于所选仓库中。

## 输出文件

```text
backtest/outputs/十分组_qlib/
├── common_test_panel.parquet       # 三模型共同正式测试样本
├── input_audit.csv                 # 样本数、截面数、持有期检查
├── execution_settings.csv           # 六套数据的固定交易与成本设定
├── qlib_portfolio_metrics.csv      # 年化收益、波动、夏普、回撤、换手率等
├── reports/                        # 每个模型×数据集的 Qlib report_normal_1day CSV
├── positions/                      # Qlib 逐期持仓记录
├── figures/                        # Qlib QN 净值与 EW benchmark 图
└── qlib_provider/                  # 本项目行情转换得到的 Qlib 二进制报价数据
```

`report_normal_1day.csv` 是最重要的原始回测证据：`return` 为成本前组合收益，`cost` 为该期成本比例，`bench` 为等权基准收益，`turnover` 为换手率。`qlib_portfolio_metrics.csv` 中的净收益按 `return - cost` 计算，并依照真实测试起止日期年化，避免把高频和日频错误地使用同一固定年化倍数。
