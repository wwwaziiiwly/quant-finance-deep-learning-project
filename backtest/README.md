# Q5 / Q10统一Qlib回测

从仓库根目录运行。入口读取五种冻结预测，只选择分组数，不训练模型。输入路径集中在 `qlib_backtest_config.json`，所有默认路径均由脚本位置定位；显式传入的相对路径按当前终端目录解释。

## 运行顺序

```bash
python -m pip install -r requirements.txt
python scripts/check_repository.py
python backtest/run_q5_backtest.py --check-inputs-only
python backtest/run_q5_backtest.py --preflight-only
python backtest/run_q10_backtest.py --preflight-only
python backtest/run_q5_backtest.py --output runs/q5
python backtest/run_q10_backtest.py --output runs/q10
python backtest/analyze_q5_q10_comparison.py --q5-results runs/q5 --q10-results runs/q10 --output runs/comparison
```

- `--check-inputs-only`：校验18份行情、30份预测和1份数据读取模块的49个SHA-256，不导入Qlib。
- `--preflight-only`：再核对共同键、时点、分组及源价格标签，临时重建六套Qlib行情；不创建正式账户。
- 正式运行：先执行全部分组、EW、成本0/1/2倍，再执行最高组与EW的无比例上限对照，最后生成CSV、PNG、HTML。
- 省略 `--output` 时默认指向 `backtest/outputs/五分组` 或 `十分组`。这些目录已有正式结果，入口拒绝覆盖非空目录；复跑请使用上面的 `runs/` 路径。
- 移动整个仓库后默认路径仍有效；引用另一份完整仓库时可加 `--project-root /path/to/repository`。

## 只生成报告

```bash
python backtest/analyze_group_results.py --results backtest/outputs/五分组/qlib_results --output runs/q5_report --groups 5
python backtest/analyze_group_results.py --results backtest/outputs/十分组/qlib_results --output runs/q10_report --groups 10
python backtest/analyze_q5_q10_comparison.py --output runs/comparison_report
```

单组报告还读取 `qlib_results` 同级的 `无容量约束对照/`。综合报告默认读取两处已提交的正式结果，先核对样本、预测指纹、账户规则、EW净值及Q10目标是Q5目标子集，再输出30个配对结果。报告命令会更新指定目录中的同名报告，建议总是使用新目录。

## 模块

| 文件 | 职责 |
| --- | --- |
| `project_paths.py` | 仓库路径、配置及输入指纹 |
| `prediction_panel.py` | 五种预测共同面板与确定性排名分组 |
| `refreshed_inputs.py` | 从源行情重建报价、标签对账与Qlib provider |
| `market_settings.py` | 成本、交易单位与初始资金 |
| `qlib_equal_weight.py`、`strict_exchange.py` | Qlib目标权重、成交量与原始股数约束 |
| `run_group_complete.py` | 账户执行、逐期记录及现金/费用/净值审计 |
| `run_group_backtest.py` | 预检、运行顺序与报告调度 |
| `run_q5_backtest.py`、`run_q10_backtest.py` | 固定分组数的入口 |
| `analyze_group_results.py`、`report_detail.py` | 分组指标与图文报告 |
| `analyze_q5_q10_comparison.py` | 只比较已完成的Q5/Q10账户 |

## 固定口径

五种预测分别为TimesNet、iTransformer、LSTM、Chronos ZS/FT，只读取Test的trade分数。每期共同横截面至少100个标的；保留62条未来标签缺失但已有预测的信号。信号早于入场，持有期非重叠；小时／4小时是输入频率，不表示小时级调仓。

初始资金1000万本币，目标仓位98%，现金缓冲2%，无杠杆。全部分组及EW使用10%前一已知与当次真实K线成交量双上限；缺失/停牌为零成交量，只用过去最后报价估值。另运行最高组与EW的无比例上限对照，仍禁止零成交量成交。当次成交量只裁定成交数量，不参与信号排序或目标权重。

基础成本：A股买5bps、卖10bps、最低5元；美股双边5bps；币市双边10bps。A股买入按100原始股向下取整，美股整股，币市允许小数；A股日频用复权因子换算原始股数。成本是固定情景假设，不是逐日历史费率还原。

年化按实际测试时长，夏普无风险利率取0。`annualized_turnover`是Qlib买卖成交额相加的双向口径。最后一次仅按同一约束尝试平仓，残留仓位和估值比例继续披露。

开盘等权成交是近似假设；10%整根K线成交量不代表开盘盘口有相同容量。未模拟盘口价差、冲击及完整涨跌停。旧版99.5%仓位、标签删行或填充方式不同的报告，只能作为历史版本；正式索引见 [结果索引](../docs/结果索引.md)。
