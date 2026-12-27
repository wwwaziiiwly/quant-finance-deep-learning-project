"""Presentation layer for completed, audited Qlib accounts.

All numbers come from saved account outputs; no trading or model selection is run here.
"""

from __future__ import annotations

import base64
import html
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from prediction_panel import DATASETS, MODEL_SPECS

MODEL_ORDER = list(MODEL_SPECS)
MARKET_NAMES = {
    "cn_daily": "A股·日频",
    "us_daily": "美股·日频",
    "crypto_daily": "加密货币·日频",
    "cn_hourly": "A股·小时输入",
    "us_hourly": "美股·小时输入",
    "crypto_4h": "加密货币·4小时输入",
}
CHART_NAMES = {
    "cn_daily": "China daily",
    "us_daily": "US daily",
    "crypto_daily": "Crypto daily",
    "cn_hourly": "China hourly input",
    "us_hourly": "US hourly input",
    "crypto_4h": "Crypto 4h input",
}
COLORS = dict(
    zip(["EW", *MODEL_ORDER], ["#515c71", "#3578bf", "#e07c35", "#299875", "#855fbe", "#c85d86"])
)


def _pct(value, decimals=1):
    return "—" if pd.isna(value) else f"{100 * value:+.{decimals}f}%"


def _num(value, decimals=2):
    return "—" if pd.isna(value) else f"{value:,.{decimals}f}"


def _table(frame, formatters=None):
    data = frame.copy()
    for col, formatter in (formatters or {}).items():
        data[col] = data[col].map(formatter)
    return (
        '<div class="table-wrap">'
        + data.to_html(index=False, escape=True, border=0, classes="data")
        + "</div>"
    )


def _figure(fig, out, name):
    folder = out / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    fig.savefig(path, dpi=145, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return f'<img loading="lazy" alt="{html.escape(name)}" src="data:image/png;base64,{encoded}">'


def _axes(ax, ylabel=None):
    ax.grid(axis="y", alpha=0.18)
    ax.spines[["top", "right"]].set_visible(False)
    if ylabel:
        ax.set_ylabel(ylabel)


def _date_axis(ax):
    ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=3, maxticks=6))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
    ax.tick_params(axis="x", labelrotation=65, labelsize=8)


def _paired_periods(returns, n):
    part = returns.loc[
        returns.cost_multiplier.eq(1) & (returns.group.eq(n) | returns.model.eq("EW")),
        ["dataset", "datetime", "model", "net_return"],
    ]
    ew = part.loc[part.model.eq("EW"), ["dataset", "datetime", "net_return"]]
    ew = ew.rename(columns={"net_return": "ew_return"})
    models = part.loc[part.model.ne("EW")]
    paired = models.merge(ew, on=["dataset", "datetime"], validate="many_to_one")
    if len(paired) != len(models):
        raise ValueError("EW period dates do not cover every model account")
    return paired


def _holdings(result, out, n):
    rows = []
    for dataset in DATASETS:
        for model in MODEL_ORDER:
            path = result / dataset / "positions" / f"{model}_{dataset}_{n}_cost1.csv"
            p = pd.read_csv(path, usecols=["datetime", "instrument", "weight"])
            grouped = p.loc[p.instrument.ne("CASH")].groupby("datetime")
            if grouped.ngroups:
                counts = grouped.size()
                max_weights = grouped.weight.max()
                hhi = grouped.weight.apply(lambda x: float(np.square(x).sum()))
                rows.append(
                    {
                        "dataset": dataset,
                        "model": model,
                        "observed_dates": len(counts),
                        "mean_realized_holdings": counts.mean(),
                        "min_realized_holdings": counts.min(),
                        "p90_largest_weight": max_weights.quantile(0.9),
                        "mean_stock_weight_hhi": hhi.mean(),
                    }
                )
            else:
                rows.append(
                    {
                        "dataset": dataset,
                        "model": model,
                        "observed_dates": 0,
                        "mean_realized_holdings": 0,
                        "min_realized_holdings": 0,
                        "p90_largest_weight": np.nan,
                        "mean_stock_weight_hhi": np.nan,
                    }
                )
    data = pd.DataFrame(rows)
    data.to_csv(out / f"Q{n}实际持仓集中度.csv", index=False, encoding="utf-8-sig")
    return data


def _heatmap(frame, value, title, out, filename, fmt=".1f", scale=100):
    ordered = frame.pivot(index="model", columns="dataset", values=value)
    ordered = ordered.reindex(index=MODEL_ORDER, columns=DATASETS)
    matrix = ordered.to_numpy(dtype=float) * scale
    bound = max(float(np.nanmax(np.abs(matrix))), 0.1)
    fig, ax = plt.subplots(figsize=(10.8, 3.6))
    image = ax.imshow(matrix, cmap="RdYlGn", vmin=-bound, vmax=bound, aspect="auto")
    for row in range(len(MODEL_ORDER)):
        for col in range(len(DATASETS)):
            value = matrix[row, col]
            ax.text(
                col,
                row,
                "—" if not np.isfinite(value) else format(value, fmt),
                ha="center",
                va="center",
                fontsize=8,
                color="white" if abs(value) > 0.58 * bound else "#1d2935",
            )
    ax.set_xticks(
        range(len(DATASETS)),
        [CHART_NAMES[x] for x in DATASETS],
        rotation=35,
        ha="right",
        fontsize=8,
    )
    ax.set_yticks(range(len(MODEL_ORDER)), MODEL_ORDER, fontsize=9)
    ax.set_title(title)
    fig.colorbar(image, ax=ax, shrink=0.75)
    return _figure(fig, out, filename)


def _nav_charts(returns, n, out):
    pieces = []
    for dataset in DATASETS:
        fig, axes = plt.subplots(1, 2, figsize=(11.8, 3.65), sharex=True)
        part = returns.loc[
            returns.dataset.eq(dataset)
            & returns.cost_multiplier.eq(1)
            & (returns.group.eq(n) | returns.model.eq("EW"))
        ]
        for model in ["EW", *MODEL_ORDER]:
            series = part.loc[part.model.eq(model)].sort_values("datetime")
            if series.empty:
                raise ValueError(f"Missing NAV: {dataset} {model}")
            nav = series.nav.to_numpy(dtype=float)
            dd = nav / np.maximum.accumulate(np.r_[1.0, nav])[1:] - 1
            date = series.datetime.dt.tz_localize(None)
            axes[0].plot(date, nav, label=model, lw=1.35, color=COLORS[model])
            axes[1].plot(date, dd * 100, lw=1.35, color=COLORS[model])
        for ax in axes:
            _axes(ax)
            _date_axis(ax)
        axes[0].axhline(1, color="#999", ls="--", lw=0.7)
        axes[0].set_title("Net asset value (initial = 1)")
        axes[1].set_title("Drawdown")
        axes[1].set_ylabel("% from running peak")
        fig.suptitle(CHART_NAMES[dataset], fontsize=12)
        fig.legend(
            *axes[0].get_legend_handles_labels(),
            loc="lower center",
            ncol=6,
            fontsize=8,
            frameon=False,
            bbox_to_anchor=(0.5, -0.11),
        )
        fig.subplots_adjust(bottom=0.28, top=0.82, wspace=0.28)
        pieces.append(
            f'<div class="chart-card">{_figure(fig, out, f"Q{n}_{dataset}_净值回撤.png")}</div>'
        )
    return "".join(pieces)


def _layer_chart(layers, n, out):
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.2))
    for ax, dataset in zip(axes.flat, DATASETS):
        market = layers.loc[layers.dataset.eq(dataset)]
        for model in MODEL_ORDER:
            part = market.loc[market.model.eq(model)].sort_values("group")
            ax.plot(
                part.group,
                part.cumulative_return * 100,
                marker="o",
                ms=2.5,
                lw=1.2,
                color=COLORS[model],
                label=model,
            )
        _axes(ax, "Net cumulative return (%)")
        ax.set_title(CHART_NAMES[dataset], fontsize=10)
        ax.set_xticks(range(1, n + 1))
        ax.tick_params(axis="x", labelsize=7)
        ax.set_xlabel("Low score → high score", fontsize=8)
    fig.legend(
        *axes.flat[0].get_legend_handles_labels(),
        loc="lower center",
        ncol=5,
        frameon=False,
        fontsize=9,
    )
    fig.subplots_adjust(hspace=0.62, wspace=0.32, bottom=0.12, top=0.93)
    return _figure(fig, out, f"Q{n}_分组收益曲线.png")


def _cost_chart(cost, n, out):
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.4), sharex=True)
    for ax, dataset in zip(axes.flat, DATASETS):
        part = cost.loc[cost.dataset.eq(dataset)]
        for model in MODEL_ORDER:
            p = part.loc[part.model.eq(model)].sort_values("cost_multiplier")
            ax.plot(
                p.cost_multiplier,
                p.excess_vs_ew_pp,
                marker="o",
                ms=3,
                lw=1.3,
                color=COLORS[model],
                label=model,
            )
        ax.axhline(0, color="#777", lw=0.7)
        _axes(ax, "Excess cumulative return (pp)")
        ax.set_xticks([0, 1, 2], ["0×", "1×", "2×"])
        ax.set_title(CHART_NAMES[dataset], fontsize=10)
    fig.legend(
        *axes.flat[0].get_legend_handles_labels(),
        loc="lower center",
        ncol=5,
        fontsize=9,
        frameon=False,
    )
    fig.subplots_adjust(hspace=0.45, wspace=0.37, bottom=0.13, top=0.94)
    return _figure(fig, out, f"Q{n}_同成本基准压力.png")


def _risk_chart(primary, n, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))
    data = primary.loc[primary.model.ne("EW")]
    for model in MODEL_ORDER:
        part = data.loc[data.model.eq(model)]
        axes[0].scatter(
            part.annualized_volatility * 100,
            part.annualized_return * 100,
            label=model,
            color=COLORS[model],
            alpha=0.8,
            s=38,
        )
        axes[1].scatter(
            part.annualized_turnover, part.max_drawdown * 100, color=COLORS[model], alpha=0.8, s=38
        )
    for ax in axes:
        _axes(ax)
    axes[0].set(xlabel="Annualized volatility (%)", ylabel="Annualized return (%)")
    axes[1].set(xlabel="Annualized traded notional / prior NAV", ylabel="Maximum drawdown (%)")
    fig.legend(
        *axes[0].get_legend_handles_labels(), loc="lower center", ncol=5, fontsize=9, frameon=False
    )
    fig.subplots_adjust(bottom=0.25, wspace=0.28)
    return _figure(fig, out, f"Q{n}_收益风险换手.png")


def _capacity_chart(cap, n, out):
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.1))
    for ax, dataset in zip(axes.flat, DATASETS):
        part = cap.loc[cap.dataset.eq(dataset)].set_index("model").reindex(MODEL_ORDER)
        values = part.return_delta_cap_minus_no_cap_pp.to_numpy()
        ax.set_yticks(np.arange(len(MODEL_ORDER)), MODEL_ORDER, fontsize=8)
        ax.invert_yaxis()
        ax.axvline(0, color="#777", lw=0.8)
        ax.set_title(CHART_NAMES[dataset], fontsize=10)
        ax.set_xlabel("Capped − uncapped (pp)", fontsize=8)
        _axes(ax)
        if np.max(np.abs(values)) < 0.05:
            ax.set_xlim(-1, 1)
            ax.set_xticks([-1, 0, 1])
            ax.text(
                0.5,
                0.5,
                "All changes < 0.05 pp",
                ha="center",
                va="center",
                transform=ax.transAxes,
                fontsize=9,
                color="#576b7a",
            )
        else:
            bars = ax.barh(
                np.arange(len(MODEL_ORDER)),
                values,
                color=[COLORS[m] for m in MODEL_ORDER],
                height=0.65,
            )
            for bar, value in zip(bars, values):
                if abs(value) < 0.05:
                    continue
                ax.annotate(
                    f"{value:+.1f}",
                    (value, bar.get_y() + bar.get_height() / 2),
                    xytext=(3 if value >= 0 else -3, 0),
                    textcoords="offset points",
                    va="center",
                    ha="left" if value >= 0 else "right",
                    fontsize=7,
                )
            ax.margins(x=0.23)
    fig.subplots_adjust(hspace=0.55, wspace=0.42, top=0.94, bottom=0.09)
    return _figure(fig, out, f"Q{n}_容量约束收益差.png")


def render_report(
    result: Path,
    out: Path,
    n: int,
    metrics: pd.DataFrame,
    returns: pd.DataFrame,
    primary: pd.DataFrame,
    capacity: pd.DataFrame,
    layers: pd.DataFrame,
    monotonicity: pd.DataFrame,
    audit: pd.DataFrame,
):
    """Save supplementary tables/figures and an embedded, self-contained HTML."""
    out = Path(out)
    returns = returns.copy()
    returns["datetime"] = pd.to_datetime(returns.datetime, utc=True)
    top = primary.loc[primary.model.ne("EW")].copy()
    if len(top) != 6 * len(MODEL_ORDER):
        raise ValueError("Expected 30 normal-cost top-group accounts")
    paired = _paired_periods(returns, n)
    pair_rows = []
    for (dataset, model), part in paired.groupby(["dataset", "model"]):
        excess = part.net_return.to_numpy() - part.ew_return.to_numpy()
        annual_factor = (
            len(part)
            * 365.25
            / float(top.loc[top.dataset.eq(dataset) & top.model.eq(model), "elapsed_days"].iloc[0])
        )
        pair_rows.append(
            {
                "dataset": dataset,
                "model": model,
                "periods": len(part),
                "period_outperformance_fraction": float(np.mean(excess > 0)),
                "active_information_ratio": (
                    float(np.mean(excess) / np.std(excess, ddof=1) * np.sqrt(annual_factor))
                    if np.std(excess, ddof=1) > 0
                    else np.nan
                ),
            }
        )
    paired_stats = pd.DataFrame(pair_rows)
    paired_stats.to_csv(out / f"Q{n}逐期基准比较.csv", index=False, encoding="utf-8-sig")
    top = top.merge(paired_stats, on=["dataset", "model"], validate="one_to_one")
    holding = _holdings(result, out, n)
    top = top.merge(holding, on=["dataset", "model"], validate="one_to_one")
    top["excess_annualized_pp"] = 100 * top.relative_annual_return
    top["excess_cumulative_pp"] = 100 * (top.cumulative_return - top.benchmark_cumulative_return)

    c = metrics.loc[
        (metrics.group.eq(n) | metrics.model.eq("EW")),
        [
            "dataset",
            "model",
            "group",
            "cost_multiplier",
            "cumulative_return",
            "sharpe_rf0",
            "total_cost_amount",
        ],
    ]
    ew = c.loc[c.model.eq("EW"), ["dataset", "cost_multiplier", "cumulative_return"]]
    ew = ew.rename(columns={"cumulative_return": "ew_cumulative_return"})
    cost = c.loc[c.model.ne("EW")].merge(
        ew, on=["dataset", "cost_multiplier"], validate="many_to_one"
    )
    cost["excess_vs_ew_pp"] = 100 * (cost.cumulative_return - cost.ew_cumulative_return)
    cost.to_csv(out / f"Q{n}同成本基准比较.csv", index=False, encoding="utf-8-sig")
    cap = capacity.loc[capacity.cost_multiplier.eq(1) & capacity.model.ne("EW")].copy()
    cap["return_delta_cap_minus_no_cap_pp"] = 100 * (
        cap.cumulative_return_10pct_cap - cap.cumulative_return_no_cap
    )
    cap["sharpe_delta_cap_minus_no_cap"] = cap.sharpe_rf0_10pct_cap - cap.sharpe_rf0_no_cap
    extra = top[
        [
            "dataset",
            "model",
            "partially_filled_orders",
            "unfilled_orders",
            "max_outside_target_exposure",
        ]
    ]
    cap = cap.merge(extra, on=["dataset", "model"], validate="one_to_one")
    cap.to_csv(out / f"Q{n}最高组容量影响.csv", index=False, encoding="utf-8-sig")
    summary = pd.DataFrame(
        [
            {
                "dataset": d,
                "market": MARKET_NAMES[d],
                "start_utc": top.loc[top.dataset.eq(d), "test_start"].iloc[0],
                "end_utc": top.loc[top.dataset.eq(d), "test_end"].iloc[0],
                "unique_assets": int(audit.loc[audit.dataset.eq(d), "instruments"].iloc[0]),
                "signal_times": int(audit.loc[audit.dataset.eq(d), "signal_times"].iloc[0]),
                "minimum_cross_section": int(
                    audit.loc[audit.dataset.eq(d), "min_cross_section"].iloc[0]
                ),
                "top_target_size_approx_min": int(
                    np.floor(audit.loc[audit.dataset.eq(d), "min_cross_section"].iloc[0] / n)
                ),
            }
            for d in DATASETS
        ]
    )
    summary.to_csv(out / f"Q{n}样本与时间窗口.csv", index=False, encoding="utf-8-sig")

    count_positive = int(top.cumulative_return.gt(0).sum())
    count_beat = int(top.excess_cumulative_pp.gt(0).sum())
    no_trades = int(top.executed_orders.eq(0).sum())
    widest_capacity = cap.loc[cap.return_delta_cap_minus_no_cap_pp.abs().idxmax()]
    widest_offtarget = top.loc[top.max_outside_target_exposure.idxmax()]
    main = top[
        [
            "dataset",
            "model",
            "cumulative_return",
            "annualized_return",
            "relative_annual_return",
            "sharpe_rf0",
            "max_drawdown",
            "annualized_turnover",
            "average_holdings",
            "terminal_fraction",
        ]
    ].copy()
    main.columns = [
        "市场",
        "模型",
        "净累计收益",
        "年化收益",
        "相对基准复合年化",
        "夏普 (rf=0)",
        "最大回撤",
        "年化双向成交额/净值",
        "平均实际持仓数",
        "期末持仓占净值",
    ]
    main["市场"] = main["市场"].map(MARKET_NAMES)
    main_table = _table(
        main,
        {
            x: _pct
            for x in ["净累计收益", "年化收益", "相对基准复合年化", "最大回撤", "期末持仓占净值"]
        }
        | {
            "夏普 (rf=0)": _num,
            "年化双向成交额/净值": lambda v: _num(v, 1),
            "平均实际持仓数": lambda v: _num(v, 1),
        },
    )
    bench = primary.loc[
        primary.model.eq("EW"),
        [
            "dataset",
            "cumulative_return",
            "annualized_return",
            "sharpe_rf0",
            "max_drawdown",
            "annualized_turnover",
        ],
    ].copy()
    bench.columns = [
        "市场",
        "EW累计收益",
        "EW年化收益",
        "EW夏普",
        "EW最大回撤",
        "EW年化双向成交额/净值",
    ]
    bench["市场"] = bench["市场"].map(MARKET_NAMES)
    bench_table = _table(
        bench,
        {
            "EW累计收益": _pct,
            "EW年化收益": _pct,
            "EW最大回撤": _pct,
            "EW夏普": _num,
            "EW年化双向成交额/净值": lambda x: _num(x, 1),
        },
    )
    ranks = top[["dataset", "model", "cumulative_return", "sharpe_rf0", "max_drawdown"]].copy()
    ranks["净收益排名"] = (
        ranks.groupby("dataset")["cumulative_return"]
        .rank(method="min", ascending=False)
        .astype("Int64")
    )
    ranks["夏普排名"] = (
        ranks.groupby("dataset")["sharpe_rf0"].rank(method="min", ascending=False).astype("Int64")
    )
    ranks["回撤排名"] = (
        ranks.groupby("dataset")["max_drawdown"].rank(method="min", ascending=False).astype("Int64")
    )
    ranks = ranks[["dataset", "model", "净收益排名", "夏普排名", "回撤排名"]]
    ranks.columns = ["市场", "模型", "净收益排名", "夏普排名", "回撤排名"]
    ranks["市场"] = ranks["市场"].map(MARKET_NAMES)
    rank_table = _table(ranks)

    risk = top[
        [
            "dataset",
            "model",
            "annualized_volatility",
            "sortino_rf0",
            "calmar",
            "win_rate",
            "active_information_ratio",
            "period_outperformance_fraction",
        ]
    ].copy()
    risk.columns = [
        "市场",
        "模型",
        "年化波动",
        "Sortino",
        "Calmar",
        "逐期胜率",
        "相对EW信息比率",
        "逐期超越EW比例",
    ]
    risk["市场"] = risk["市场"].map(MARKET_NAMES)
    risk_table = _table(
        risk,
        {
            "年化波动": _pct,
            "逐期胜率": _pct,
            "逐期超越EW比例": _pct,
            "Sortino": _num,
            "Calmar": _num,
            "相对EW信息比率": _num,
        },
    )

    layer_table = monotonicity.copy()
    layer_table = layer_table[
        ["dataset", "model", "top_minus_bottom_cumulative_return", "group_return_spearman"]
    ]
    layer_table.columns = ["市场", "模型", "最高组减最低组（累计百分点）", "组序与累计收益Spearman"]
    layer_table["市场"] = layer_table["市场"].map(MARKET_NAMES)
    layer_table["最高组减最低组（累计百分点）"] *= 100
    layer_table_html = _table(
        layer_table,
        {"最高组减最低组（累计百分点）": lambda v: f"{v:+.1f} pp", "组序与累计收益Spearman": _num},
    )

    cost_main = cost[
        [
            "dataset",
            "model",
            "cost_multiplier",
            "cumulative_return",
            "ew_cumulative_return",
            "excess_vs_ew_pp",
        ]
    ].copy()
    cost_main.columns = [
        "市场",
        "模型",
        "成本倍数",
        "最高组累计收益",
        "同成本EW累计收益",
        "差值（百分点）",
    ]
    cost_main["市场"] = cost_main["市场"].map(MARKET_NAMES)
    cost_main["成本倍数"] = cost_main["成本倍数"].map(lambda x: f"{x:g}×")
    cost_html = _table(
        cost_main,
        {
            "最高组累计收益": _pct,
            "同成本EW累计收益": _pct,
            "差值（百分点）": lambda x: f"{x:+.1f} pp",
        },
    )

    cap_main = cap[
        [
            "dataset",
            "model",
            "cumulative_return_10pct_cap",
            "cumulative_return_no_cap",
            "return_delta_cap_minus_no_cap_pp",
            "partially_filled_orders",
            "unfilled_orders",
            "max_outside_target_exposure",
        ]
    ].copy()
    cap_main.columns = [
        "市场",
        "模型",
        "有10%容量上限累计收益",
        "无比例上限累计收益",
        "收益差（百分点）",
        "部分成交单数",
        "未成交单数",
        "最大组外持仓权重",
    ]
    cap_main["市场"] = cap_main["市场"].map(MARKET_NAMES)
    cap_html = _table(
        cap_main,
        {
            "有10%容量上限累计收益": _pct,
            "无比例上限累计收益": _pct,
            "收益差（百分点）": lambda x: f"{x:+.1f} pp",
            "最大组外持仓权重": _pct,
        },
    )

    hold_table = top[
        [
            "dataset",
            "model",
            "mean_realized_holdings",
            "min_realized_holdings",
            "p90_largest_weight",
            "max_outside_target_exposure",
            "terminal_stock_count",
            "terminal_fraction",
        ]
    ].copy()
    hold_table.columns = [
        "市场",
        "模型",
        "平均实际持仓",
        "最少实际持仓",
        "单标的最大权重P90",
        "最大组外持仓权重",
        "期末持仓数",
        "期末股票占净值",
    ]
    hold_table["市场"] = hold_table["市场"].map(MARKET_NAMES)
    hold_html = _table(
        hold_table,
        {
            "平均实际持仓": lambda x: _num(x, 1),
            "单标的最大权重P90": _pct,
            "最大组外持仓权重": _pct,
            "期末股票占净值": _pct,
        },
    )

    sample = summary[
        [
            "market",
            "start_utc",
            "end_utc",
            "unique_assets",
            "signal_times",
            "minimum_cross_section",
            "top_target_size_approx_min",
        ]
    ].copy()
    sample.columns = [
        "数据",
        "测试首个入场 UTC",
        "最后退出 UTC",
        "共同标的总数",
        "调仓信号数",
        "最少每期标的",
        "最高组目标标的至少约",
    ]
    sample["测试首个入场 UTC"] = pd.to_datetime(sample["测试首个入场 UTC"]).dt.strftime("%Y-%m-%d")
    sample["最后退出 UTC"] = pd.to_datetime(sample["最后退出 UTC"]).dt.strftime("%Y-%m-%d")

    heat = _heatmap(
        top,
        "excess_cumulative_pp",
        "Excess vs matched EW (pp)",
        out,
        f"Q{n}_模型市场超额收益热力图.png",
        scale=1,
    )
    sharp = _heatmap(
        top,
        "sharpe_rf0",
        "Sharpe, zero risk-free rate",
        out,
        f"Q{n}_模型市场夏普热力图.png",
        scale=1,
    )
    navs = _nav_charts(returns, n, out)
    layer_fig = _layer_chart(layers, n, out)
    cost_fig = _cost_chart(cost, n, out)
    risk_fig = _risk_chart(primary, n, out)
    cap_fig = _capacity_chart(cap, n, out)

    group_note = (
        "Q5 每组约覆盖共同候选池的 20%，重点观察分散化、排序是否平滑，以及容量约束下的实际持仓。"
        if n == 5
        else "Q10 最高组约覆盖共同候选池的 10%，重点观察更集中选股带来的收益、回撤和持仓偏离。"
    )
    document = f"""<!doctype html><html lang="zh"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Q{n} Qlib 回测分析报告</title>
<style>
:root{{--ink:#1e2b38;--muted:#586a79;--accent:#205c98;--line:#dce5eb;--soft:#f3f7fa}}
*{{box-sizing:border-box}}body{{font:14px/1.7 -apple-system,BlinkMacSystemFont,"PingFang SC","Noto Sans CJK SC",Arial,sans-serif;color:var(--ink);margin:0;background:#edf2f5}}
main{{max-width:1260px;margin:28px auto 90px;padding:28px 34px;background:white;box-shadow:0 6px 30px #263c5014}}
h1{{font-size:26px;margin:3px 0}}h2{{font-size:20px;border-left:4px solid var(--accent);padding-left:12px;margin:34px 0 12px}}
h3{{font-size:16px;margin:20px 0 7px}}p{{max-width:1050px;margin:8px 0 14px}}.muted{{color:var(--muted)}}
.lead{{font-size:15px;color:#364d60}}.card-row{{display:flex;gap:13px;flex-wrap:wrap;margin:20px 0}}
.card{{padding:13px 18px;background:var(--soft);border:1px solid var(--line);min-width:185px;flex:1}}
.card strong{{font-size:24px;color:var(--accent);display:block}}.card small{{color:var(--muted)}}
.table-wrap{{overflow-x:auto;border:1px solid var(--line);margin:10px 0 19px;max-height:560px}}
table{{border-collapse:collapse;font-size:12px;width:100%;white-space:nowrap}}
th,td{{padding:7px 9px;border-bottom:1px solid #e8eef2;text-align:right}}
th:first-child,td:first-child,th:nth-child(2),td:nth-child(2){{text-align:left}}
thead th{{position:sticky;top:0;background:#eaf2f7;z-index:1}}tbody tr:nth-child(even){{background:#f9fbfc}}
.charts{{display:grid;grid-template-columns:repeat(auto-fit,minmax(470px,1fr));gap:10px}}
.chart-card{{border:1px solid var(--line);padding:7px}}img{{display:block;max-width:100%;height:auto;margin:8px auto 13px}}
.note{{background:#f3f8fc;border-left:3px solid #6b98bb;padding:10px 13px;margin:14px 0}}
@media(max-width:700px){{main{{margin:0;padding:15px}}.charts{{display:block}}}}
</style></head><body><main>
<h1>Q{n} · 五模型统一 Qlib 回测</h1>
<p class="lead">六套市场与输入周期，共同测试样本；Q1 至 Q{n} 和等权 EW 都经过同一类 Qlib 日级账户、手续费与 10% 成交量约束。以下图表从本次正式输出重新计算，未使用旧版报告中的数值。</p>
<div class="card-row">
<div class="card"><strong>{len(top)}</strong><small>最高组模型 × 市场账户</small></div>
<div class="card"><strong>{count_positive}/{len(top)}</strong><small>正常成本下累计净收益为正</small></div>
<div class="card"><strong>{count_beat}/{len(top)}</strong><small>超过同市场、同成本 EW</small></div>
<div class="card"><strong>{no_trades}</strong><small>全程零成交账户</small></div>
</div>
<p class="note">读图方式：先看是否有成交、是否超过同场景等权基准，再看回撤、换手、容量约束和残留持仓。{html.escape(group_note)} 不同市场使用不同币种和测试区间，不应把绝对收益简单相加。</p>
<h2>1. 输入与执行边界</h2>
{_table(sample)}
<p>日频测试覆盖 2025 年，高频输入测试覆盖约 2023 年 7 月至 2024 年 12 月；后者仍按日级开盘调仓，并非逐小时交易。预测来自固定的 Test trade 分数；仅在五模型共同有分数的标的上比较，缺少未来标签的信号不会预先剔除。</p>
<p>每账户初始 1000 万本币，目标总股票仓位 98%，预留 2% 现金；各组目标内部等权。交易在入场日第一根真实 bar 的开盘价执行，无法交易时成交量设零，旧持仓仅按过去已知价格估值。最高组与等权基准都受同一费用、现金和容量规则。</p>
<h2>2. 最高组核心金融结果</h2>
{main_table}
<p>净累计收益、年化收益与夏普均来自扣除交易费后的账户净值。相对基准复合年化按两账户终值之比及共同历时计算；它与两条年化收益直接相减不同。最大回撤越接近零越好。“年化双向成交额/净值”按 Qlib 的每期买入加卖出成交额除以上一期净值，再对日历历时年化；不是仅计算买入或仅计算卖出的单边换手。期末股票占净值不是已实现收益。</p>
<h3>同场景等权基准 EW</h3>{bench_table}
<h3>各市场五模型名次</h3>{rank_table}
<p>名次只在同一市场、同一成本及容量设置下排序；收益、夏普和回撤分别排名，不汇总成未经定义的综合分数。排名第一也未必超过 EW。</p>
<h3>模型 × 市场概览</h3>
<div class="charts"><div class="chart-card">{heat}</div><div class="chart-card">{sharp}</div></div>
<h3>收益、波动与换手的关系</h3>{risk_fig}
<h3>逐期相对表现</h3>{risk_table}
<p>逐期胜率是每个持有期净收益大于零的比例；逐期超越 EW 比例按同一日期配对。信息比率以逐期“模型净收益减 EW 净收益”的均值除以样本标准差，再按实测持有期频率年化；仅作描述，未进行显著性推断。</p>
<h2>3. 净值轨迹与回撤</h2>
<p>每张图展示同一市场的五种预测最高组与 EW，起点净值为 1。横轴用完整年月标示，右侧回撤从历史净值高点计算；须同时观察收益和下跌路径。</p>
<div class="charts">{navs}</div>
<h2>4. 分组收益与排序信号</h2>
<p>Q1 是最低预测分组，Q{n} 是最高预测分组；每组在正常成本下实际运行，均有 10% 容量约束。折线上的收益来自真实账户，可能受未成交、组外旧持仓和成本影响，不能把斜率直接等同于纯预测 RankIC。</p>
{layer_fig}
{layer_table_html}
<h2>5. 手续费压力：0×、1×、2×</h2>
<p>每个成本倍数分别与该倍数下重新运行的 EW 比较，图中单位为累计收益百分点；1× 为正式假设，0× 和 2× 为敏感性情景。保持分组和其他执行规则不变。</p>
{cost_fig}{cost_html}
<h2>6. 容量约束与成交</h2>
<p>正式账户使用前一已知 bar 和执行 bar 各 10% 的成交量上限；无比例上限账户仅作同费对照，零成交量仍不能成交。差值为“有约束减无比例上限”，正负变化都可能来自部分成交和旧持仓延续，不应自动归因于模型优劣。</p>
<p class="note">本次最大容量差异出现在 {html.escape(MARKET_NAMES[widest_capacity.dataset])}／{html.escape(widest_capacity.model)}：有约束相对无比例上限的累计收益差为 {widest_capacity.return_delta_cap_minus_no_cap_pp:+.1f} 个百分点，同时记录 {int(widest_capacity.partially_filled_orders):,} 笔部分成交。这个差异展示执行情景的重要性，不能单独解释为模型选股提升。</p>
{cap_fig}
{cap_html}
<h2>7. 实际持仓、集中度与期末风险</h2>
<p>Q{n} 的“组内目标数”是下单目标；实际持仓可因容量不足而包含上期未卖出的标的。P90 最大单标的权重是逐期最大权重的 90 分位；“最大组外持仓权重”为同日不在新目标组中的旧持仓市值除以账户净值，越高表示执行偏离越显著。</p>
<p class="note">最高组中最大的一次组外旧持仓权重为 {_pct(widest_offtarget.max_outside_target_exposure)}（{html.escape(MARKET_NAMES[widest_offtarget.dataset])}／{html.escape(widest_offtarget.model)}）。因此分层净值代表“按该组信号下单后的容量受限账户”，不代表每期都严格只持有当期组内股票。</p>
{hold_html}
<p>期末未平仓股票按最后已知报价计入净值，不意味着已按该价卖出。尤其当容量上限导致组外旧持仓累积时，报告结论应描述为“容量受限的实际持仓账户”，避免将其写成始终严格等权持有当期 Top 组。</p>
<h2>8. 方法与解释边界</h2>
<p>正式 1× 单边费用：A 股买入 5 bp、卖出 10 bp 且最低 5 元，日频买入按 100 原始股手数取整，清仓卖出已有零股可全部卖出；美股双边各 5 bp；加密货币双边各 10 bp。零无风险利率用于夏普。手续费为固定实验假设，不是每段历史的真实费率。</p>
<p>当前是开盘价成交的理想化日级模拟，容量以 bar 总成交量近似；没有盘口深度、开盘冲击、A 股涨跌停或全部历史制度变化。美股日频输入的 adj_open 缺失，价格与标签使用数据源的 open；本回测不额外重建公司行动调整，原始价格口径应在数据说明中披露。容量约束带来的大幅组外持仓，需要与无比例上限对照联合解读。不同市场的年化因子按真实持有期数与日历历时计算；其风险收益不构成可直接合并的单一实盘组合。</p>
<p class="muted">可复核文件：全部账户指标.csv、共同样本覆盖.csv、预测输入指纹.csv、Q{n}金融指标完整对比.csv、Q1-Q{n}分组指标.csv、Q{n}成本敏感性.csv、Q{n}容量敏感性.csv，以及新增的逐期基准比较、实际持仓集中度、同成本基准比较和最高组容量影响 CSV。figures/ 保存独立图片；HTML 已内嵌图片，可单独分享。逐笔交易、逐日持仓、逐期收益及输入审计保存在 qlib_results/ 与 无容量约束对照/。</p>
</main></body></html>"""
    path = out / f"Q{n}回测分析报告.html"
    path.write_text(document, encoding="utf-8")
    print("REPORT", path, "charts", len(list((out / "figures").glob("*.png"))), flush=True)
