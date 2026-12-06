"""Render a standalone HTML report from saved forecasts and sample coverage."""
import argparse
import base64
from io import BytesIO
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

import sys

SHARED_DATA = Path(__file__).resolve().parents[2] / "data"
sys.path.insert(0, str(SHARED_DATA))
from data import DATASETS
from evaluate import scores

NAMES = dict(zip(DATASETS, ["A 股日频", "美股日频", "币安日频", "A 股 60 分钟", "美股 60 分钟", "币安 4 小时"]))


def chart(frame, title, ylabel):
    ax = frame.plot.bar(figsize=(9, 3.3), rot=20, color=["#4878a8", "#ef9151"])
    ax.set(title=title, ylabel=ylabel, xlabel="")
    ax.grid(axis="y", alpha=.24)
    ax.set_axisbelow(True)
    ax.figure.tight_layout()
    buffer = BytesIO()
    ax.figure.savefig(buffer, dpi=135, format="png")
    plt.close(ax.figure)
    return f'<img src="data:image/png;base64,{base64.b64encode(buffer.getvalue()).decode()}" alt="{title}">'


def render(root, output, pilot):
    cover, metrics, strategies, baseline = [], [], [], []
    for name, pretty in NAMES.items():
        folder = root / name
        coverage = pd.read_csv(folder / "coverage.csv").assign(dataset=name)
        cover.append(coverage)
        targets = pd.read_parquet(folder / "samples.parquet", columns=["split", "horizon", "label"])
        targets = targets[targets.split.eq("test") & targets.horizon.ne("trade")]
        for horizon, group in targets.groupby("horizon"):
            values = group.label.dropna()
            baseline.append((pretty, horizon, len(values), values.abs().mean(), values.pow(2).mean()))
        forecasts = folder / "pilot" if pilot else folder
        for file in sorted(forecasts.glob("predictions_*.parquet")):
            _, mode, split = file.stem.split("_")
            rows = pd.read_parquet(file)
            for horizon, group in rows.groupby("horizon"):
                metrics.append(dict(dataset=name, mode=mode, split=split, horizon=horizon,
                                    **scores(group)))
                if not pilot and split == "test" and "regime" in group:
                    for regime, part in group.groupby("regime"):
                        metrics.append(dict(dataset=name, mode=mode, split=regime, horizon=horizon,
                                            **scores(part)))
        if not pilot:
            for file in sorted(folder.glob("nav_*.csv")):
                daily = pd.read_csv(file)
                for portfolio, part in daily.groupby("portfolio"):
                    nav = part.nav
                    returns = nav.pct_change().dropna()
                    annual = 365 if name.startswith("crypto") else 252
                    std = returns.std()
                    strategies.append(dict(dataset=name, mode=file.stem.split("_")[-1],
                        portfolio=portfolio, days=len(nav), period_return=nav.iloc[-1]-1,
                        annual_return=nav.iloc[-1]**(annual/max(1, len(returns)))-1,
                        sharpe=returns.mean()/std*annual**.5 if std > 0 else float("nan"),
                        drawdown=(nav/nav.cummax()-1).min(), mean_turnover=part.turnover.mean()))
    coverage = pd.concat(cover, ignore_index=True)
    test = coverage[coverage.split.eq("test") & coverage.horizon.ne("trade")].copy()
    test["span"] = test.horizon.map(lambda h: "Short" if h == "1" else "Longer")
    figure = chart(test.pivot(index="dataset", columns="span", values="samples")
                   [["Short", "Longer"]], "Eligible test windows", "Asset × signal")
    counts = coverage[coverage.horizon.eq("1")].pivot(index="dataset", columns="split", values="samples")
    counts = counts.reindex(NAMES)[["train", "valid", "test"]].rename(index=NAMES)
    counts.columns = ["训练", "验证", "测试"]
    reference = pd.DataFrame(baseline, columns=["数据集", "跨度", "样本数", "MAE", "MSE"])
    metric = pd.DataFrame(metrics)
    table = "<p>尚无模型预测文件。</p>"
    outcome = ""
    if not metric.empty:
        metric.to_csv(output.with_name("pilot_metrics.csv" if pilot else "metrics.csv"), index=False)
        shown = metric[metric.split.eq("test") & metric.horizon.ne("trade")].copy()
        shown["dataset"] = shown.dataset.map(NAMES)
        shown = shown[["dataset", "horizon", "mode", "n", "mae", "mse", "rank_ic"]]
        shown.columns = ["数据集", "跨度", "模型设置", "样本数", "MAE", "MSE", "RankIC"]
        table = shown.to_html(index=False, float_format=lambda x: f"{x:.6f}", na_rep="—")
        pairs = metric[metric.split.eq("test") & metric.horizon.eq("1")].pivot(
            index="dataset", columns="mode", values="mae")
        if {"ZS", "FT"}.issubset(pairs.columns):
            pairs = pairs.dropna(subset=["ZS", "FT"])
            better = int((pairs.FT < pairs.ZS).sum())
            if len(pairs):
                outcome = f"<p>在已配对的 {len(pairs)} 套数据中，{better} 套的短期 MAE 在微调后下降。</p>"
                outcome += chart(pairs[["ZS", "FT"]], "Short-horizon test MAE", "Log-return MAE")
                rank = metric[metric.split.eq("test") & metric.horizon.eq("1")].pivot(
                    index="dataset", columns="mode", values="rank_ic").reindex(pairs.index)
                improved = int((rank.FT > rank.ZS).sum())
                outcome += f"<p>同一批短期截面中，{improved} 套的 RankIC 上升。误差与排序指标分别反映数值预测和横截面选股能力。</p>"
                outcome += chart(rank[["ZS", "FT"]], "Short-horizon test RankIC", "Spearman correlation")
                examples = pairs.index[(pairs.FT < pairs.ZS) & (rank.FT <= rank.ZS)]
                if len(examples):
                    case = examples[0]
                    outcome += (f"<p>{NAMES[case]}的短期 MAE 从 {pairs.at[case, 'ZS']:.5f} 降到 "
                                f"{pairs.at[case, 'FT']:.5f}，RankIC 从 {rank.at[case, 'ZS']:.3f} 变为 "
                                f"{rank.at[case, 'FT']:.3f}。这个截面显示了误差和排序可能给出不同判断。</p>")

    strategy = pd.DataFrame(strategies).to_html(index=False, float_format=lambda x: f"{x:.4f}") if strategies else "<p>当前没有可报告的正式组合净值。</p>"
    status = ("六套数据已完成预处理和时间切分。本报告的 Chronos 数值来自 CPU 试跑，每套数据只取各段最早的一个信号时点，"
              "每轮用训练段该截面的所有有效窗口更新。两轮后按验证短期 RankIC 选轮次。测试仍取原测试段，"
              "每窗口 32 条轨迹。单个截面能验证流程与口径，正式全窗口排名、压力检验与回测尚未完成。"
              if pilot else "本报告汇总输出目录里已完成的正式预测文件及模拟回测。")
    output.write_text(f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<title>Chronos 六数据集实验报告</title><style>
body{{font:16px/1.7 system-ui,sans-serif;color:#162438;background:white;max-width:920px;margin:40px auto;padding:0 22px}}
h1,h2{{line-height:1.25}}h2{{margin-top:32px}}table{{border-collapse:collapse;width:100%;font-size:14px}}
th,td{{border-bottom:1px solid #dce5ee;padding:6px 9px;text-align:right}}
th{{background:#ebf2f8}}th:first-child,td:first-child{{text-align:left}}
img{{display:block;width:100%;max-width:830px}}.status{{background:#edf3fa;padding:13px 16px;border-left:4px solid #4775a2}}
</style><h1>Chronos 六数据集实验报告</h1><p class="status">{status}</p>
<h2>数据划分与预处理</h2>
<p>日频统一用 2020–2023 年训练、2024 年验证、2025 年测试。日内保持仓库的三个分段，2024 年 1–8 月训练、9–10 月验证、11–12 月测试。按标的与时点去重，先按日期归段，再滚动构建 64 步开盘对数收益窗口。验证和测试允许读取此前已发生的历史。超出本段的退出时点剔除，停牌和缺价不做未来回填。</p>
<p>A 股日频用前复权开盘，保留停牌记录。美股日频按 Nasdaq 源报价和现有修订记录使用，原报价中未发现开盘到开盘绝对变化超过 35% 的记录，这一排查不能代替完整公司行动核验。币安日频按 UTC 自然日。A 股和美股小时数据按各自交易时段还原 bar 时间，美股考虑夏令时、半日市与截短 bar。币安 4 小时以 UTC 对齐，午夜结束的 bar 归前一会话。</p>
<p>下表是完整实验样本清单的短期窗口数量，每行按资产与信号时点计数。图中较长期需要更晚的退出价格，因此分段尾部可用窗口较少。</p>
{counts.to_html()}{figure}
<h2>完整测试样本的零收益参考</h2>
<p>在六套完整测试清单上，直接把预测值设为零，记录相应的误差规模。该表提供未来正式模型结果的共同参照。试跑误差只在单个截面计算，两表的样本范围不同。</p>
{reference.to_html(index=False, float_format=lambda x: f"{x:.6f}")}
<h2>Chronos 测试结果</h2>
<p>ZS 与 FT 使用相同权重起点、历史输入、标签、预测时间和采样规则。日频持有 1 或 5 个交易日，日内持有 1 或 4 根 bar。按拟定入场与退出区间逐条累计预测收益，再取轨迹中位数。A 股和美股日频示例中，T 日收盘出信号，T+1 开盘入场，一日持有目标取第二步收益。</p>
{table}{outcome}
<p>MAE 衡量预测值与实际收益的偏差，RankIC 衡量同一时点的资产排序。两者可以朝不同方向变化。试跑的 RankIC 来自单个截面，不能用于评估跨日期稳定性。两个跨度和六种市场频率不宜直接按 MAE 绝对值排名。</p>
<h2>交易结果与团队对照</h2>{strategy}
<p>公共样本清单保留信号、入场、退出和标签。团队应在相同键上合并 DLinear、PatchTST 和 Chronos 的结果，再比较误差、排序、不同市场与跨度、高波动时段和扣费后的表现。日内试跑与日频的样本池和时间跨度不同。要归因到频率，需要匹配资产、日期、信息截止点和实际持有期。</p>
<p>正式运行入口附带开盘价组合模拟，用于预览等权与前 20% 排序策略。课程要求的标准框架接入及逐市场成交核对仍需完成。队友模型结果未纳入本报告。固定资产池的选择口径，以及检查点预训练语料与历史行情的重叠范围尚未完整核查。</p>
</html>""", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    render(args.results, args.output, args.pilot)
