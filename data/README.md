# 当前模型与回测的数据入口

本项目当前采用日频200标的池和高频输入100标的池。权威输入为以下18份Parquet，文件名决定train/valid/test切分：

```text
data/
├── 日频/{A股,美股,加密货币}/{train,valid,test}.parquet
├── 高频/{A股,美股,加密货币}/{train,valid,test}.parquet
└── raw/日频扩容_20261209/   # 原始提供商响应、CSV与质量说明归档
```

日频：2020—2023训练，2024验证，2025测试。高频输入：2022训练，2023上半年验证，2023下半年至2024年底测试。模型沿用64步历史窗口。A股日频使用adj_open，其他数据使用open；UTC开收盘时间、成本和来源局限见模型说明及新版回测报告。

`models/iTransformer/catalog.json`验证18份数据；`backtest/expanded_q5/frozen_inputs.json`进一步验证30份Test预测和价格读取模块。新回测已核对同一共同样本，不改写上游数据或预测。

[原始日频来源包](raw/日频扩容_20261209/)；[新版五分组指标及核验](../backtest/outputs/五分组_扩容_20261223/)。旧版小样本说明留存于`README_历史20261206.md`，`raw/`其他目录和`processed/`历史实验不作为本版输入。
