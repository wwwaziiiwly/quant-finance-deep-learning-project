# 五分组与十分组统一 Qlib 回测

这份代码使用同一批六市场 Test 预测，分别按每个信号时点的预测分数划为五组或十组。`Q5`、`Q10` 为最高分组；同一期全部共同标的构成等权基准。两组使用同一个 `run_group_complete.py`、同一个输入面板与 Qlib 账户执行器，差别只有分组数。

## 固定口径

- 五种预测：TimesNet、iTransformer、LSTM、Chronos ZS、Chronos FT；只读取 `horizon=trade` 的测试集分数，不训练模型。
- 在预检时核对 `frozen_inputs.json` 中 18 份 Train/Valid/Test 数据、30 份预测及数据读取模块共 49 个 SHA-256，防止无意使用不同版本的输入。
- 对所有市场和模型取相同键的交集；保留标签缺失但当时已有分数的 62 行信号，不用未来标签是否存在来决定可选标的。
- 交易信号早于入场开盘；以每次输入所定义的非重叠 trade 持有期执行，小时／4 小时是输入频率，不表示小时级调仓。
- 每组目标等权，仓位 98%，留 2% 现金；资金为 1000 万本币，无杠杆，不允许负现金。
- 全部分组及基准默认执行 10% 前一已知／当次真实成交量双上限，缺失或停牌为零成交量；已有持仓用过去最后报价估值。另对最高组与基准运行不施加成交量比例上限的同成本对照，但执行时真实成交量为零的订单不成交。真实成交量只用于裁定执行数量，不用于开盘前选择标的或重配权重。
- 成本 0×／1×／2×，其中 1×：A 股买 5 bps、卖 10 bps、最低 5 元；A 股日频买入以 100 原始股为单位向下取整，卖出全部剩余持仓时允许零股；美股双边 5 bps，整股；币市双边 10 bps，允许小数持仓。
- 年化按实际测试时长，夏普的无风险收益率取 0；对比的等权基准也运行真实 Qlib 账户及相同成本和容量限制。

## 文件与运行

`prediction_panel.py`、`refreshed_inputs.py`、`market_settings.py`、`qlib_equal_weight.py`、`strict_exchange.py`、`run_group_complete.py` 是共用实现。`run_q5_backtest.py`、`run_q10_backtest.py` 仅选择分组数。`analyze_group_results.py` 生成两组相同口径的表和 HTML。

在项目根目录包含 `data/`、五模型预测及 Chronos 数据读取模块的前提下，使用已安装 `pyqlib 0.9.7` 的环境：

```bash
cd "项目根目录/回测"
/Users/wwwazi/.conda/envs/qlib_hw/bin/python run_q5_backtest.py --project-root "项目根目录" --preflight-only
/Users/wwwazi/.conda/envs/qlib_hw/bin/python run_q10_backtest.py --project-root "项目根目录" --preflight-only
/Users/wwwazi/.conda/envs/qlib_hw/bin/python run_q5_backtest.py --project-root "项目根目录"
/Users/wwwazi/.conda/envs/qlib_hw/bin/python run_q10_backtest.py --project-root "项目根目录"
```

输出默认为 `outputs/五分组/` 与 `outputs/十分组/`。运行入口拒绝覆盖非空目录，避免旧口径混入新结果。每组输出有 `qlib_results/`（全部分组、三种费用）、`无容量约束对照/`（最高组和基准）、金融指标及成本／容量敏感性 CSV、分组指标 CSV、共同样本／预测输入指纹 CSV、独立的 `figures/` 图片和内嵌图片的 HTML。

已有完整账户结果时，只重新生成表、图与 HTML，不重跑账户：

```bash
cd "项目根目录/回测"
python analyze_group_results.py --results outputs/五分组/qlib_results --output outputs/五分组 --groups 5
python analyze_group_results.py --results outputs/十分组/qlib_results --output outputs/十分组 --groups 10
python analyze_q5_q10_comparison.py
```

报告增加净值与回撤、模型热力图、分组收益、同成本基准、容量差异、实际持仓集中度与逐期相对表现；不提供自动交易结论列。请勿把旧版分析 HTML 的数值并入新结果。指标中的 `annualized_turnover` 使用 Qlib 买入加卖出成交额除以上期净值的双向口径；若采用“单边换手”定义，需另行计算和标注。

最后一条命令从 `outputs/五分组/` 与 `outputs/十分组/` 的现有完整账户结果生成 `outputs/Q5_Q10综合比较/`。它不运行模型或 Qlib 账户，先核对六份共同面板及预测指纹、正常/参考场景口径、EW 净值路径和 Q10 目标对 Q5 目标的逐时点包含关系。然后配对同一模型、市场、成本的 Q5 最高组与 Q10 最高组，输出收益风险差、逐期相对净值、目标与实际持仓、成本和容量的差中差以及自包含 HTML。不同市场的差异计数和中位数仅用于描述，不是可投资的合并收益；Q10 与 Q5 的实际持仓均可能因容量限制包含组外旧标的。

`--preflight-only` 会先核对 49 份文件指纹、五模型共同键与时点、Q5/Q10 每组是否齐全，并在临时目录对六套数据逐一重建行情，核验源价格标签和入场开盘 bar；不创建正式账户或覆盖结果。正式分析脚本会拒绝把修正前的无容量约束对照与新版结果混合。

旧 Q5 结果的 99.5% 仓位、旧 Q10 的未来标签删行及行情填充方式与这里不同。旧结果需单独保留为历史版本，不要直接混合做跨分组收益归因。容量上限借用当次真实 K 线量约束成交，是近似执行情景，不含盘口冲击或实际历史手续费变动。结果表保留期末残留持仓及其估值比例，避免把未平仓账面收益写成已兑现收益。显著性检验与逐日持仓集中度属于后续可选分析，并非主回测报告的必备指标。

执行限制：开盘价用于 Qlib 当期目标股数估算及成交，属于理想化的开盘成交假设；当期整根 K 线的真实成交量仅用于事后裁定成交数量，不参与预测排序或订单目标权重分配。10% K 线成交量上限不能证明开盘盘口具有相同容量。当前未模拟 A 股涨跌停板、盘口价差和冲击成本，手续费也是固定情景假设；这些边界应在报告结论中披露。
