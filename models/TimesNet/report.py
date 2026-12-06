"""Generate a standalone HTML report from full TimesNet benchmark results."""

from __future__ import annotations

import argparse
import base64
import html
import json
from io import BytesIO
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


NAMES = {
    "cn_daily": "A 股日频",
    "us_daily": "美股日频",
    "crypto_daily": "币安日频",
    "cn_hourly": "A 股 60 分钟",
    "us_hourly": "美股 60 分钟",
    "crypto_4h": "币安 4 小时",
}


def image(frame: pd.DataFrame, title: str, ylabel: str) -> str:
    axis = frame.plot.bar(figsize=(9.2, 3.6), rot=20, color=["#4676a9", "#e49245"])
    axis.set(title=title, xlabel="", ylabel=ylabel)
    axis.grid(axis="y", alpha=0.22)
    axis.set_axisbelow(True)
    axis.figure.tight_layout()
    buffer = BytesIO()
    axis.figure.savefig(buffer, format="png", dpi=145)
    plt.close(axis.figure)
    encoded = base64.b64encode(buffer.getvalue()).decode()
    return f'<img src="data:image/png;base64,{encoded}" alt="{html.escape(title)}">'


def render(results: Path, output: Path) -> None:
    audit = json.loads((results / "alignment_audit.json").read_text(encoding="utf-8"))
    metrics = pd.read_csv(results / "all_metrics.csv")
    training, coverage = [], []
    for name in NAMES:
        meta = json.loads((results / name / "training.json").read_text(encoding="utf-8"))
        training.append(
            {
                "数据集": NAMES[name],
                "最佳轮次": meta["selected_epoch"],
                "参数量": meta["parameters"],
                "训练秒数": meta["training_seconds"],
            }
        )
        part = pd.read_csv(results / name / "coverage.csv")
        part["数据集"] = NAMES[name]
        coverage.append(part)
    training = pd.DataFrame(training)
    coverage = pd.concat(coverage, ignore_index=True)

    test = metrics[
        metrics.split.eq("test")
        & metrics.regime.eq("all")
        & metrics.horizon.astype(str).ne("trade")
    ].copy()
    test["数据集"] = test.dataset.map(NAMES)
    test["跨度"] = test.horizon.astype(str).map(
        lambda value: "短期" if value == "1" else "较长期"
    )
    shown_columns = [
        "数据集",
        "跨度",
        "n",
        "coverage",
        "mae",
        "mse",
        "ic",
        "rank_ic",
        "rank_icir",
        "rank_ic_positive_rate",
    ]
    shown = test[shown_columns].copy()
    shown.columns = [
        "数据集",
        "跨度",
        "样本数",
        "覆盖率",
        "MAE",
        "MSE",
        "IC",
        "RankIC",
        "RankICIR",
        "RankIC 为正比例",
    ]

    rank_chart = image(
        test.pivot(index="数据集", columns="跨度", values="rank_ic").reindex(NAMES.values()),
        "TimesNet 测试集 RankIC",
        "平均 Spearman 相关系数",
    )
    error_chart = image(
        test.pivot(index="数据集", columns="跨度", values="mae").reindex(NAMES.values()),
        "TimesNet 测试集 MAE",
        "对数收益误差",
    )

    regime = metrics[
        metrics.split.eq("test")
        & metrics.regime.isin(["normal", "high"])
        & metrics.horizon.astype(str).eq("1")
    ].copy()
    regime["数据集"] = regime.dataset.map(NAMES)
    regime["市场状态"] = regime.regime.map({"normal": "正常波动", "high": "高波动"})
    regime_table = regime[
        ["数据集", "市场状态", "n", "mae", "ic", "rank_ic", "rank_ic_positive_rate"]
    ].copy()
    regime_table.columns = [
        "数据集",
        "市场状态",
        "样本数",
        "MAE",
        "IC",
        "RankIC",
        "RankIC 为正比例",
    ]

    aligned = sum(item.get("aligned") is True for item in audit)
    status = (
        f"六套数据的 TimesNet 正式训练、验证选模和完整测试期预测均已完成；"
        f"其中 {aligned}/6 套数据均通过公共样本审计：键、顺序和分类完全匹配，"
        "标签只容许不超过 1e-12 的运行环境舍入差异，并在评测前固定为公共标签。"
    )
    output.write_text(
        f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>TimesNet 六数据集 Benchmark 正式报告</title>
<style>
body{{font:16px/1.7 system-ui,sans-serif;color:#17263a;background:#fff;max-width:980px;margin:36px auto;padding:0 24px}}
h1,h2{{line-height:1.25}}h2{{margin-top:34px}}table{{border-collapse:collapse;width:100%;font-size:13px}}
th,td{{border-bottom:1px solid #dce4ec;padding:7px 8px;text-align:right}}th{{background:#eaf1f7}}
th:first-child,td:first-child{{text-align:left}}img{{display:block;width:100%;max-width:900px;margin:12px 0}}
.status{{background:#edf4fa;padding:14px 17px;border-left:4px solid #4775a2}}
code{{background:#f1f4f6;padding:1px 4px;border-radius:3px}}
</style>
<h1>TimesNet 六数据集 Benchmark 正式报告</h1>
<p class="status">{status}</p>
<h2>评测定位</h2>
<p>本实验将 TimesNet 作为任务监督式专用时序模型，采用团队共享的数据处理、开盘价口径、64 步历史窗口、时间切分、标签、信号时点、入场与退出映射以及高波动阈值。TimesNet 独立选择模型结构与训练方式，并且只能使用信号时点已经发生的历史收益。</p>
<h2>模型方法</h2>
<p>TimesNet 通过 FFT 自适应发现主周期，将一维收益序列重排为二维周期块，再用多尺度卷积同时建模周期内与周期间变化。每套数据独立训练，验证集以短期 RankIC 为第一选模指标、MAE 为并列判定指标；测试集不参与调参。</p>
{training.to_html(index=False, float_format=lambda value: f'{value:.4f}')}
<h2>完整测试集结果</h2>
<p>MAE/MSE 衡量收益数值误差；IC 和 RankIC 分别衡量同一信号时点的线性相关与排序相关。RankIC 为正比例反映模型在多少个有效截面上给出同方向排序。不同市场与预测跨度的收益尺度不同，因此不按 MAE 绝对值做跨市场总排名。</p>
{shown.to_html(index=False, float_format=lambda value: f'{value:.6f}', na_rep='—')}
{rank_chart}{error_chart}
<h2>高波动压力检验</h2>
<p>市场状态只使用信号时点已经可见的最近 20 步波动率。高波动阈值由训练期截面波动率的第 80 百分位确定，并冻结后应用于测试集，避免利用测试期信息定义压力状态。</p>
{regime_table.to_html(index=False, float_format=lambda value: f'{value:.6f}', na_rep='—')}
<h2>公平性与可复现性</h2>
<p>每套数据生成的 <code>samples.parquet</code> 都接受独立审计：键、顺序和分类必须精确匹配，对浮点标签只容许 1e-12 以内的运行环境舍入差异；评测最终使用冻结的公共标签。超出容差会在训练前终止。模型输出保留公共键 <code>dataset / instrument / signal_time / horizon</code>，可在多模型实验完成后直接合并。</p>
<h2>当前边界</h2>
<p>本报告只呈现 TimesNet 自身的完整预测与压力检验。跨模型统计检验、正式 Qlib 组合回测、交易费用、滑点、停牌和涨跌停约束将在三个模型预测全部完成后统一执行，避免各模型使用不同交易规则。</p>
</html>""",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    render(args.results, args.output)


if __name__ == "__main__":
    main()
