"""Cross-group Qlib comparison: diversified Q5 versus concentrated Q10.

This script consumes completed Q5 and Q10 output directories.  It does not call
Qlib or alter predictions, trades, positions, or individual group reports.
"""
from pathlib import Path
import argparse
import base64
import html
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


BACKTEST_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BACKTEST_DIR.parent
DATASETS = ["cn_daily", "us_daily", "crypto_daily", "cn_hourly", "us_hourly", "crypto_4h"]
MODELS = ["Chronos", "TimesNet", "iTransformer"]
NAMES = {
    "cn_daily": "A股日频", "us_daily": "美股日频", "crypto_daily": "加密货币日频",
    "cn_hourly": "A股小时输入", "us_hourly": "美股小时输入", "crypto_4h": "加密4小时输入",
}
COLORS = {"Chronos": "#336B87", "TimesNet": "#CB8052", "iTransformer": "#65866A"}

parser = argparse.ArgumentParser(description="Compare completed Qlib Q5 and Q10 results")
parser.add_argument("--q5-results", type=Path, default=BACKTEST_DIR / "outputs/五分组_qlib")
parser.add_argument("--q10-results", type=Path, default=BACKTEST_DIR / "outputs/十分组_qlib")
parser.add_argument("--output", type=Path, default=BACKTEST_DIR / "outputs/Q5_Q10综合比较")
args = parser.parse_args()
Q5 = args.q5_results.resolve()
Q10 = args.q10_results.resolve()
OUT = args.output.resolve()
OUT.mkdir(parents=True, exist_ok=True)
FIG = OUT / "figures"
FIG.mkdir(exist_ok=True)

plt.rcParams.update({
    "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.alpha": 0.20, "figure.facecolor": "white",
    "font.sans-serif": ["PingFang SC", "Arial Unicode MS", "DejaVu Sans"],
    "axes.unicode_minus": False,
})


def locate_capacity_metrics(folder: Path) -> Path:
    """Prefer the capacity-constrained raw Qlib metrics used by the formal main table."""
    candidates = [
        folder / "容量约束测试" / "portfolio_metrics_all.csv",
        folder / "portfolio_metrics_all.csv",
        folder / "qlib_portfolio_metrics.csv",
    ]
    for path in candidates:
        if path.is_file():
            frame = pd.read_csv(path, nrows=3)
            required = {"model", "dataset", "group", "cost_multiplier", "cumulative_return"}
            if required.issubset(frame.columns):
                return path
    raise FileNotFoundError(f"未在 {folder} 找到可用于比较的 portfolio_metrics_all.csv")


def load_group(folder: Path, group: int) -> tuple[pd.DataFrame, pd.DataFrame, Path]:
    path = locate_capacity_metrics(folder)
    raw = pd.read_csv(path)
    required = {"model", "dataset", "group", "cost_multiplier", "cumulative_return", "sharpe_rf0", "max_drawdown"}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"{path} 缺少字段：{sorted(missing)}")
    main = raw[(raw.model != "EW") & (raw.group == group) & (raw.cost_multiplier == 1)].copy()
    if len(main) != 18 or main[["model", "dataset"]].drop_duplicates().shape[0] != 18:
        raise ValueError(f"{path} 中未找到完整的 18 个 Q{group} 基础成本主组合，实际为 {len(main)} 个。")
    benchmark = raw[(raw.model == "EW") & (raw.cost_multiplier == 1)].copy()
    if benchmark.dataset.nunique() != 6:
        raise ValueError(f"{path} 中未找到 6 个同成本 EW 基准。")
    keep_bench = benchmark[["dataset", "cumulative_return", "sharpe_rf0", "max_drawdown"]].drop_duplicates("dataset")
    keep_bench = keep_bench.rename(columns={
        "cumulative_return": "benchmark_cumulative_return",
        "sharpe_rf0": "benchmark_sharpe", "max_drawdown": "benchmark_max_drawdown",
    })
    main = main.merge(keep_bench, on="dataset", validate="many_to_one")
    main["excess_cumulative_return_pp"] = (main.cumulative_return - main.benchmark_cumulative_return) * 100
    return main, raw, path


q5, q5_raw, q5_path = load_group(Q5, 5)
q10, q10_raw, q10_path = load_group(Q10, 10)

common_cols = [
    "model", "dataset", "cumulative_return", "sharpe_rf0", "max_drawdown",
    "average_turnover", "annualized_turnover", "average_holdings", "terminal_stock_count",
    "benchmark_cumulative_return", "excess_cumulative_return_pp",
]
optional_cols = ["partially_filled_orders", "total_cost_amount", "cost_as_initial_capital"]
for frame in (q5, q10):
    for col in optional_cols:
        if col not in frame:
            frame[col] = np.nan
    for col in common_cols:
        if col not in frame:
            frame[col] = np.nan

q5 = q5[common_cols + optional_cols].copy().add_suffix("_q5")
q5 = q5.rename(columns={"model_q5": "model", "dataset_q5": "dataset"})
q10 = q10[common_cols + optional_cols].copy().add_suffix("_q10")
q10 = q10.rename(columns={"model_q10": "model", "dataset_q10": "dataset"})
comparison = q5.merge(q10, on=["model", "dataset"], validate="one_to_one")
comparison["dataset_cn"] = comparison.dataset.map(NAMES)
comparison["return_delta_q10_minus_q5_pp"] = (comparison.cumulative_return_q10 - comparison.cumulative_return_q5) * 100
comparison["sharpe_delta_q10_minus_q5"] = comparison.sharpe_rf0_q10 - comparison.sharpe_rf0_q5
comparison["drawdown_delta_q10_minus_q5_pp"] = (comparison.max_drawdown_q10 - comparison.max_drawdown_q5) * 100
comparison["turnover_delta_q10_minus_q5"] = comparison.average_turnover_q10 - comparison.average_turnover_q5
comparison["holdings_delta_q10_minus_q5"] = comparison.average_holdings_q10 - comparison.average_holdings_q5
comparison["excess_delta_q10_minus_q5_pp"] = comparison.excess_cumulative_return_pp_q10 - comparison.excess_cumulative_return_pp_q5
comparison["group_choice"] = np.where(
    comparison.return_delta_q10_minus_q5_pp > 0, "Q10累计收益更高",
    np.where(comparison.return_delta_q10_minus_q5_pp < 0, "Q5累计收益更高", "两者相同"),
)
comparison.to_csv(OUT / "Q5_Q10核心对比.csv", index=False, encoding="utf-8-sig")

# Aggregate only identical model-dataset pair comparisons.  It never pools different-market currencies.
aggregate = comparison.groupby("model", sort=False).agg(
    pairs=("dataset", "count"),
    q10_return_better=("return_delta_q10_minus_q5_pp", lambda x: int((x > 0).sum())),
    q5_return_better=("return_delta_q10_minus_q5_pp", lambda x: int((x < 0).sum())),
    mean_return_delta_pp=("return_delta_q10_minus_q5_pp", "mean"),
    median_return_delta_pp=("return_delta_q10_minus_q5_pp", "median"),
    mean_sharpe_delta=("sharpe_delta_q10_minus_q5", "mean"),
    mean_drawdown_delta_pp=("drawdown_delta_q10_minus_q5_pp", "mean"),
    mean_turnover_delta=("turnover_delta_q10_minus_q5", "mean"),
    mean_holdings_delta=("holdings_delta_q10_minus_q5", "mean"),
    q5_terminal_open=("terminal_stock_count_q5", lambda x: int((x > 0).sum())),
    q10_terminal_open=("terminal_stock_count_q10", lambda x: int((x > 0).sum())),
).reset_index()
aggregate.to_csv(OUT / "Q5_Q10模型汇总.csv", index=False, encoding="utf-8-sig")

# Sensitivity comparison: cost increase from baseline to double cost for the same group, model and dataset.
def cost_pressure(raw: pd.DataFrame, group: int, tag: str) -> pd.DataFrame:
    part = raw[(raw.model != "EW") & (raw.group == group) & raw.cost_multiplier.isin([1, 2])]
    pivot = part.pivot_table(index=["model", "dataset"], columns="cost_multiplier", values="cumulative_return", aggfunc="first")
    if {1, 2}.issubset(pivot.columns):
        out = pivot[[1, 2]].reset_index()
        out.columns = ["model", "dataset", f"base_return_{tag}", f"double_cost_return_{tag}"]
        out[f"double_minus_base_pp_{tag}"] = (out[f"double_cost_return_{tag}"] - out[f"base_return_{tag}"]) * 100
        return out
    return pd.DataFrame(columns=["model", "dataset", f"base_return_{tag}", f"double_cost_return_{tag}", f"double_minus_base_pp_{tag}"])

cost = cost_pressure(q5_raw, 5, "q5").merge(cost_pressure(q10_raw, 10, "q10"), on=["model", "dataset"], how="outer")
if not cost.empty:
    cost["dataset_cn"] = cost.dataset.map(NAMES)
    cost["q10_minus_q5_cost_damage_pp"] = cost.double_minus_base_pp_q10 - cost.double_minus_base_pp_q5
    cost.to_csv(OUT / "Q5_Q10成本取舍.csv", index=False, encoding="utf-8-sig")

# Q10/Q5 comparison figures: differences rather than repeating individual reports.
fig, axes = plt.subplots(1, 3, figsize=(16, 5), layout="constrained")
for ax, value, title, unit, center in [
    (axes[0], "return_delta_q10_minus_q5_pp", "Q10 − Q5 累计收益", "pp", 0),
    (axes[1], "sharpe_delta_q10_minus_q5", "Q10 − Q5 夏普", "", 0),
    (axes[2], "drawdown_delta_q10_minus_q5_pp", "Q10 − Q5 最大回撤", "pp", 0),
]:
    matrix = comparison.pivot(index="dataset_cn", columns="model", values=value).reindex(
        [NAMES[d] for d in DATASETS])[MODELS]
    scale = max(abs(matrix.to_numpy(dtype=float)).max(), 1e-9)
    image = ax.imshow(matrix, cmap="RdYlGn", vmin=-scale, vmax=scale, aspect="auto")
    ax.set_title(title); ax.set_yticks(range(len(matrix.index)), matrix.index)
    ax.set_xticks(range(len(MODELS)), MODELS, rotation=18)
    for row in range(matrix.shape[0]):
        for col in range(matrix.shape[1]):
            val = matrix.iloc[row, col]
            ax.text(col, row, f"{val:+.1f}{unit}", ha="center", va="center", fontsize=8)
    fig.colorbar(image, ax=ax, fraction=.046, pad=.04)
fig.savefig(FIG / "Q5_Q10核心差异热力图.png", dpi=170)
plt.close(fig)

fig, ax = plt.subplots(figsize=(8.5, 6), layout="constrained")
for model in MODELS:
    part = comparison.query("model==@model")
    ax.scatter(part.holdings_delta_q10_minus_q5, part.return_delta_q10_minus_q5_pp,
               color=COLORS[model], label=model, s=65, alpha=.85)
    for row in part.itertuples():
        ax.annotate(NAMES[row.dataset], (row.holdings_delta_q10_minus_q5, row.return_delta_q10_minus_q5_pp),
                    xytext=(4, 3), textcoords="offset points", fontsize=7)
ax.axhline(0, color="#555", linewidth=.8); ax.axvline(0, color="#555", linewidth=.8)
ax.set_xlabel("Q10 − Q5 average actual holdings")
ax.set_ylabel("Q10 − Q5 cumulative return (pp)")
ax.set_title("Concentration–return trade-off: Q10 relative to Q5")
ax.legend(ncol=3, fontsize=9, loc="upper center", bbox_to_anchor=(.5, 1.12))
fig.savefig(FIG / "Q5_Q10集中度收益取舍.png", dpi=170, bbox_inches="tight")
plt.close(fig)

fig, axes = plt.subplots(2, 3, figsize=(15, 8), layout="constrained")
for ax, dataset in zip(axes.ravel(), DATASETS):
    part = comparison.query("dataset==@dataset").set_index("model").reindex(MODELS)
    x = np.arange(len(MODELS)); width = .36
    ax.bar(x - width / 2, part.average_turnover_q5, width, color="#9AAAB5", label="Q5")
    ax.bar(x + width / 2, part.average_turnover_q10, width, color=[COLORS[m] for m in MODELS], label="Q10")
    ax.set_xticks(x, MODELS, rotation=15); ax.set_title(NAMES[dataset]); ax.set_ylabel("Average turnover")
axes[0, 0].legend(ncol=2, fontsize=9, loc="upper center", bbox_to_anchor=(1.55, 1.28))
fig.savefig(FIG / "Q5_Q10换手对比.png", dpi=170, bbox_inches="tight")
plt.close(fig)

if not cost.empty and {"double_minus_base_pp_q5", "double_minus_base_pp_q10"}.issubset(cost.columns):
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), layout="constrained")
    for ax, dataset in zip(axes.ravel(), DATASETS):
        part = cost.query("dataset==@dataset").set_index("model").reindex(MODELS)
        x = np.arange(len(MODELS)); width = .36
        ax.bar(x - width / 2, part.double_minus_base_pp_q5, width, color="#9AAAB5", label="Q5")
        ax.bar(x + width / 2, part.double_minus_base_pp_q10, width, color=[COLORS[m] for m in MODELS], label="Q10")
        ax.axhline(0, color="#555", linewidth=.7); ax.set_xticks(x, MODELS, rotation=15)
        ax.set_title(NAMES[dataset]); ax.set_ylabel("Double-cost − base return (pp)")
    axes[0, 0].legend(ncol=2, fontsize=9, loc="upper center", bbox_to_anchor=(1.55, 1.28))
    fig.savefig(FIG / "Q5_Q10成本敏感性取舍.png", dpi=170, bbox_inches="tight")
    plt.close(fig)


def table(frame, columns, labels, formatters=None):
    view = frame[columns].copy()
    view.columns = labels
    for name, formatter in (formatters or {}).items():
        view[name] = view[name].map(formatter)
    return view.to_html(index=False, escape=True, border=0, classes="metrics")


def integer_or_dash(value):
    return "—" if pd.isna(value) else str(int(value))


main_body = table(
    comparison,
    ["dataset_cn", "model", "cumulative_return_q5", "cumulative_return_q10", "return_delta_q10_minus_q5_pp",
     "sharpe_rf0_q5", "sharpe_rf0_q10", "max_drawdown_q5", "max_drawdown_q10", "group_choice"],
    ["数据集", "模型", "Q5累计收益", "Q10累计收益", "Q10−Q5收益差", "Q5夏普", "Q10夏普", "Q5最大回撤", "Q10最大回撤", "收益较高组"],
    {"Q5累计收益": lambda x: f"{x:.2%}", "Q10累计收益": lambda x: f"{x:.2%}",
     "Q10−Q5收益差": lambda x: f"{x:+.2f}pp", "Q5夏普": lambda x: f"{x:.3f}",
     "Q10夏普": lambda x: f"{x:.3f}", "Q5最大回撤": lambda x: f"{x:.2%}", "Q10最大回撤": lambda x: f"{x:.2%}"},
)
execution_body = table(
    comparison,
    ["dataset_cn", "model", "average_holdings_q5", "average_holdings_q10", "average_turnover_q5", "average_turnover_q10",
     "partially_filled_orders_q5", "partially_filled_orders_q10", "terminal_stock_count_q5", "terminal_stock_count_q10"],
    ["数据集", "模型", "Q5平均持仓数", "Q10平均持仓数", "Q5平均换手", "Q10平均换手", "Q5部分成交订单", "Q10部分成交订单", "Q5期末受限持仓", "Q10期末受限持仓"],
    {"Q5平均持仓数": lambda x: f"{x:.2f}", "Q10平均持仓数": lambda x: f"{x:.2f}",
     "Q5平均换手": lambda x: f"{x:.3f}", "Q10平均换手": lambda x: f"{x:.3f}",
     "Q5部分成交订单": integer_or_dash, "Q10部分成交订单": integer_or_dash,
     "Q5期末受限持仓": integer_or_dash, "Q10期末受限持仓": integer_or_dash},
)

def image_tag(filename: str) -> str:
    return '<img src="data:image/png;base64,' + base64.b64encode((FIG / filename).read_bytes()).decode() + f'" alt="{html.escape(filename)}">'

total_q10_better = int((comparison.return_delta_q10_minus_q5_pp > 0).sum())
total_q5_better = int((comparison.return_delta_q10_minus_q5_pp < 0).sum())
total_ties = 18 - total_q10_better - total_q5_better
summary_text = (
    f"18 个模型—数据集配对中，Q10 的累计收益高于 Q5 的有 {total_q10_better} 个，"
    f"Q5 更高的有 {total_q5_better} 个，相同的有 {total_ties} 个。"
    "该计数用于描述本测试期的组别取舍，不构成跨市场收益率汇总或统计显著性声明。"
)

html_report = f'''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>Q5 与 Q10 综合比较</title>
<style>body{{font-family:system-ui,"PingFang SC",sans-serif;color:#243440;max-width:1250px;margin:36px auto;padding:0 24px;line-height:1.65}}h1,h2{{color:#233B50}}.note{{background:#edf2f5;padding:16px;border-left:4px solid #336B87}}table{{border-collapse:collapse;width:100%;font-size:13px;margin:20px 0}}th{{background:#e8edf1}}td,th{{padding:8px;border-bottom:1px solid #ddd;text-align:right}}td:first-child,th:first-child{{text-align:left}}img{{width:100%;height:auto;margin:12px 0}}.scroll{{overflow:auto}}</style>
<h1>Q5 与 Q10：分散化组合和极端选股的综合比较</h1>
<p>本报告只比较同一模型、同一数据集、同一成本与容量约束口径下的 Q5 与 Q10；不重复各自报告中的完整净值路径、分层图和持仓明细。Q5 回答“较分散的高分组合是否稳健”，Q10 回答“最高分信号能否形成极端选股能力”。</p>
<div class="note">{summary_text}</div>
<h2>核心收益—风险取舍</h2><p>正的 Q10−Q5 收益差表示本测试期更集中选股的累计收益较高；但最大回撤、夏普、换手和期末受限持仓需共同判断，不能只按单一收益指标选组。</p><div class="scroll">{main_body}</div>{image_tag("Q5_Q10核心差异热力图.png")}
<h2>集中度是否带来额外收益</h2><p>横轴为 Q10 相对 Q5 的实际平均持仓数变化，纵轴为累计收益变化。由于 Q10 本应持有更少标的，横轴通常为负；若此时纵轴为正，说明集中化在该模型—数据集配对中带来了样本期收益提升，但不自动代表稳健投资价值。</p>{image_tag("Q5_Q10集中度收益取舍.png")}
<h2>交易实施代价：换手、部分成交与期末仓位</h2><p>此处直接比较两个组别在同一 Qlib 执行规则和10%成交量上限下的实际执行结果。部分成交与期末受限持仓提示相关收益可能包含尚未完全实现的损益。</p><div class="scroll">{execution_body}</div>{image_tag("Q5_Q10换手对比.png")}
<h2>成本敏感性取舍</h2><p>图比较基础成本提高到双倍成本后，Q5 与 Q10 的累计收益变化。更负的数值代表该组别对成本更敏感；该图不是重复各自的成本报告，而是直接检验“集中选股的收益是否更依赖低交易摩擦”。</p>{image_tag("Q5_Q10成本敏感性取舍.png") if (FIG / "Q5_Q10成本敏感性取舍.png").exists() else '<p>当前结果目录未提供完整的双倍成本原始指标，未生成成本取舍图。</p>'}
<h2>如何在最终结论中使用</h2><ul><li>若 Q10 收益提升同时伴随更高回撤、更高换手或更多受限持仓，应表述为“极端选股在样本期提高收益，但可交易性/稳健性下降”。</li><li>若 Q5 收益略低但夏普、回撤或容量约束表现更好，应表述为“分散化牺牲部分上行，换取更可实施的风险收益特征”。</li><li>若两组结论均不稳定或未通过各自的统计检验，应如实报告为“当前数据未证明预测信号具有可持续交易价值”。</li></ul>
<h2>口径与边界</h2><p>仅对同模型、同数据集进行 Q5/Q10 配对比较；不同市场货币不合并为单一收益率。短样本年化、加密市场期末受限持仓、容量上限近似和未来独立测试不足等限制，沿用各组正式报告中的披露。</p>
</html>'''
(OUT / "Q5_Q10综合比较报告.html").write_text(html_report, encoding="utf-8")

metadata = {
    "q5_metrics_source": str(q5_path), "q10_metrics_source": str(q10_path),
    "q5_results": str(Q5), "q10_results": str(Q10), "pairs": int(len(comparison)),
    "q10_return_better_pairs": total_q10_better, "q5_return_better_pairs": total_q5_better,
}
(OUT / "comparison_metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
print(json.dumps(metadata, ensure_ascii=False, indent=2))
