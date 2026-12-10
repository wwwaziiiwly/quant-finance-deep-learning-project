# LSTM

本模型使用单层、64 隐藏维的 LSTM。每个数据集分别训练一个模型，逐标的读取过去 64 步对数收益，每批处理 4 个日期。训练最小化有效未来步的均方误差，按验证集的短期 Rank IC 选择权重，MAE 用于打破并列。

## 复现

从仓库根目录执行。已为 iTransformer 配置同一环境时，可从样本准备开始。

```bash
conda create -n quant-models python=3.11 pip -y
conda activate quant-models
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r models/LSTM/requirements.txt
python -B -X utf8 models/iTransformer/prepare_samples.py
python -B -X utf8 models/LSTM/run.py
```

LSTM 读取与 iTransformer 相同的样本清单。预处理与训练命令均支持 `--datasets cn_daily us_daily`。生成的指标、三段预测、接口 CSV、训练日志和权重写入 `models/LSTM/reproduced/`。

- [输入数据与切分](../iTransformer/DATA.md)
- [扩容实验指标](expanded-results/all_metrics.csv)与[各市场结果](expanded-results/)
