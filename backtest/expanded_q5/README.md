# 扩容数据五分组回测

正式实现采用五种独立预测，另与同成本、同容量的EW基线比较。`run_all.py`执行六数据集228个Qlib账户并输出CSV、PNG和HTML；Excel为已核验的交付快照。

从仓库根目录运行：

```bash
python -m pip install -r backtest/expanded_q5/requirements.txt
python backtest/run_q5_backtest.py --check-inputs-only
python backtest/run_q5_backtest.py --output backtest/outputs/五分组_扩容_新运行 --workers 2
```

输出目录须为空。代码验证49份原始输入的SHA-256，允许后续文档或结果发布提交，但不允许悄悄更换行情、预测或价格读取逻辑。输入来自`cf59472`，不会重新训练模型。10%成交量双上限、费用、现金、原始手数与缺失报价处理均在Qlib账户中执行。

最新版结果见`../../report/回测结果分析/五分组_扩容_20261223/`，原始运行记录见`../outputs/五分组_扩容_20261223/`。旧TopK和三模型入口不属于本版比较口径。
