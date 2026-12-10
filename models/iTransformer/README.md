# iTransformer

本模型使用 96 维单标的 iTransformer。每个数据集分别训练一个模型，每次预测使用一个标的的 64 步历史对数收益。训练最小化有效未来步的均方误差，按验证集的短期 Rank IC 选择权重，MAE 用于打破并列。

## 复现

从仓库根目录执行。以下命令使用 Python 3.11 和 CPU 版 PyTorch。

```bash
conda create -n quant-models python=3.11 pip -y
conda activate quant-models
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r models/iTransformer/requirements.txt
python -B -X utf8 models/iTransformer/prepare_samples.py
python -B -X utf8 models/iTransformer/run.py
```

预处理与训练命令均支持 `--datasets cn_daily us_daily`。生成的指标、三段预测、接口 CSV、训练日志和权重写入 `models/iTransformer/reproduced/`。预测 Parquet 记录标的、信号时间、入场和退出时间、收益标签与模型分数。接口 CSV 的字段为 `datetime,instrument,score`，时间使用 UTC。

- [输入数据与切分](DATA.md)
- [扩容实验指标](expanded-results/all_metrics.csv)与[各市场结果](expanded-results/)
