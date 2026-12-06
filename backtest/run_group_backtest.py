"""统一测试面板辅助模块与非正式分组描述工具。

该文件向正式 Qlib 脚本提供三个模型共同测试样本、分组规则和字段校验。
直接运行本文件仅生成辅助性的非 Qlib 分组描述图，不能作为本项目正式的
金融回测结果；正式回测入口为 ``run_qlib_group_backtest.py``。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


DATASETS = [
    "cn_daily", "us_daily", "crypto_daily",
    "cn_hourly", "us_hourly", "crypto_4h",
]

MODEL_SPECS = {
    "Chronos": ("models/Chronos/formal-results-gpu", "predictions_FT_test.parquet"),
    "TimesNet": ("models/TimesNet/results", "predictions_test.parquet"),
    "iTransformer": ("models/iTransformer/results", "predictions_test.parquet"),
}

# 与 Chronos 已有的交易模拟保持一致：A 股/加密货币单边 10 bps，美股单边 5 bps。
# 值为 None 时采用该基准成本；传入数值时才用同一个自定义成本覆盖六套数据。
BASELINE_ONE_WAY_COST_BPS = {
    "cn_daily": 10.0,
    "cn_hourly": 10.0,
    "crypto_daily": 10.0,
    "crypto_4h": 10.0,
    "us_daily": 5.0,
    "us_hourly": 5.0,
}

KEYS = ["dataset", "signal_time", "entry_time", "exit_time", "instrument"]
REQUIRED = {"instrument", "signal_time", "entry_time", "exit_time", "horizon", "label", "score"}


@dataclass
class BacktestResult:
    output_dir: Path
    group_returns: pd.DataFrame
    metrics: pd.DataFrame
    audit: pd.DataFrame


def _read_model_predictions(project_root: Path, model: str, dataset: str) -> pd.DataFrame:
    relative_root, filename = MODEL_SPECS[model]
    path = project_root / relative_root / dataset / filename
    if not path.exists():
        raise FileNotFoundError(f"找不到 {model}/{dataset} 的测试预测：{path}")
    frame = pd.read_parquet(path)
    missing = REQUIRED - set(frame.columns)
    if missing:
        raise ValueError(f"{path} 缺少字段：{sorted(missing)}")

    frame = frame.loc[frame["horizon"].astype(str).eq("trade")].copy()
    if frame.empty:
        raise ValueError(f"{path} 中没有 horizon='trade' 的正式交易记录。")
    frame["dataset"] = dataset
    for column in ["signal_time", "entry_time", "exit_time"]:
        frame[column] = pd.to_datetime(frame[column], utc=True)
    frame["label"] = pd.to_numeric(frame["label"], errors="coerce")
    frame["score"] = pd.to_numeric(frame["score"], errors="coerce")
    invalid = ~np.isfinite(frame["label"]) | ~np.isfinite(frame["score"])
    if invalid.any():
        raise ValueError(f"{model}/{dataset} 有 {int(invalid.sum())} 条非有限 label 或 score；不能静默删除后回测。")
    if frame.duplicated(KEYS).any():
        raise ValueError(f"{model}/{dataset} 的交易键不唯一。")
    return frame[KEYS + ["label", "score"]].copy()


def load_common_panel(project_root: Path, datasets: Iterable[str] = DATASETS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """以三模型共同覆盖的键构造面板，避免覆盖率差异带来不公平比较。"""
    panels: list[pd.DataFrame] = []
    audits: list[dict] = []
    for dataset in datasets:
        merged: pd.DataFrame | None = None
        raw_sizes: dict[str, int] = {}
        for model in MODEL_SPECS:
            part = _read_model_predictions(project_root, model, dataset)
            raw_sizes[model] = len(part)
            score_part = part[KEYS + ["score"]].rename(columns={"score": f"score_{model}"})
            if merged is None:
                merged = part[KEYS + ["label"]].copy()
                merged = merged.merge(score_part, on=KEYS, how="inner", validate="one_to_one")
            else:
                check = merged.merge(part[KEYS + ["label"]], on=KEYS, how="inner", suffixes=("", "_other"))
                if not np.allclose(check["label"], check["label_other"], equal_nan=False):
                    raise ValueError(f"{dataset} 的 {model} 标签与其他模型不一致。")
                merged = merged.merge(score_part, on=KEYS, how="inner", validate="one_to_one")

        assert merged is not None
        if merged.empty:
            raise ValueError(f"{dataset} 没有三个模型共同覆盖的交易记录。")
        schedule = merged[["signal_time", "entry_time", "exit_time"]].drop_duplicates().sort_values("entry_time")
        if (schedule["exit_time"] <= schedule["entry_time"]).any():
            raise ValueError(f"{dataset} 存在退出时点不晚于入场时点的交易记录。")
        next_entry = schedule["entry_time"].shift(-1)
        overlaps = int((next_entry < schedule["exit_time"]).sum())
        if overlaps:
            raise ValueError(f"{dataset} 存在 {overlaps} 个持有期重叠；当前引擎只适用于非重叠 trade 标签。")
        gaps = int((next_entry > schedule["exit_time"]).sum())
        panels.append(merged)
        audits.append({
            "dataset": dataset,
            **{f"raw_{m}_rows": raw_sizes[m] for m in MODEL_SPECS},
            "common_rows": len(merged),
            "signal_times": merged["signal_time"].nunique(),
            "instruments": merged["instrument"].nunique(),
            "min_cross_section": int(merged.groupby("signal_time")["instrument"].nunique().min()),
            "max_cross_section": int(merged.groupby("signal_time")["instrument"].nunique().max()),
            "overlapping_holds": overlaps,
            "gaps_between_holds": gaps,
        })
    return pd.concat(panels, ignore_index=True), pd.DataFrame(audits)


def _assign_groups(frame: pd.DataFrame, n_groups: int) -> pd.DataFrame:
    """同一信号时点按预测分数升序分组；group=n_groups 即最高分组。"""
    if n_groups < 2:
        raise ValueError("n_groups 至少为 2。")
    frame = frame.sort_values(["signal_time", "score", "instrument"], kind="mergesort").copy()
    frame["rank"] = frame.groupby("signal_time").cumcount() + 1
    frame["n_assets"] = frame.groupby("signal_time")["instrument"].transform("size")
    if (frame["n_assets"] < n_groups).any():
        bad = frame.loc[frame["n_assets"] < n_groups, "signal_time"].min()
        raise ValueError(f"{bad} 的可交易标的少于 {n_groups}，不能严格分组。")
    frame["group"] = np.ceil(frame["rank"] * n_groups / frame["n_assets"]).astype(int)
    frame["group"] = frame["group"].clip(1, n_groups)
    return frame


def _turnover_and_cost(group_frame: pd.DataFrame, one_way_cost_bps: float) -> pd.DataFrame:
    """按组等权，基于上一持有期的实际价格变动计算调仓与成本。

    当前期目标权重是等权；下一期开始前先把上一期仓位按已实现收益漂移，
    再和新的目标权重比较。因此组合收益、换手率和成本使用同一套持仓假设。
    turnover 是买入权重与卖出权重之和；首期仅发生建仓买入。
    """
    cost_rate = one_way_cost_bps / 10_000.0
    records = []
    previous_end_weights: dict[str, float] = {}
    for time, part in group_frame.groupby("signal_time", sort=True):
        weights = {x: 1.0 / len(part) for x in part["instrument"].tolist()}
        if previous_end_weights:
            universe = set(previous_end_weights) | set(weights)
            buy = sum(max(weights.get(asset, 0.0) - previous_end_weights.get(asset, 0.0), 0.0) for asset in universe)
            sell = sum(max(previous_end_weights.get(asset, 0.0) - weights.get(asset, 0.0), 0.0) for asset in universe)
        else:
            buy, sell = 1.0, 0.0
        gross_return = float(np.average(part["simple_return"], weights=part["weight"]))
        end_values = {row.instrument: row.weight * (1.0 + row.simple_return) for row in part.itertuples()}
        ending_value = 1.0 + gross_return
        previous_end_weights = {asset: value / ending_value for asset, value in end_values.items()}
        records.append({"signal_time": time, "buy_weight": buy, "sell_weight": sell,
                        "turnover": buy + sell, "transaction_cost": (buy + sell) * cost_rate})
    return pd.DataFrame(records)


def build_group_returns(panel: pd.DataFrame, n_groups: int, one_way_cost_bps: float | None) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows: list[pd.DataFrame] = []
    holdings: list[pd.DataFrame] = []
    for dataset, data in panel.groupby("dataset", sort=False):
        dataset_cost_bps = BASELINE_ONE_WAY_COST_BPS[dataset] if one_way_cost_bps is None else float(one_way_cost_bps)
        for model in MODEL_SPECS:
            frame = data[KEYS + ["label", f"score_{model}"]].rename(columns={f"score_{model}": "score"})
            # 三模型的 label 是 ln(退出开盘价 / 入场开盘价)，不是简单收益率。
            # 组合等权收益必须先逐标的转为 exp(label)-1，再在横截面取均值。
            frame["simple_return"] = np.expm1(frame["label"])
            assigned = _assign_groups(frame, n_groups)
            assigned["model"] = model
            assigned["weight"] = 1.0 / assigned.groupby(["signal_time", "group"])["instrument"].transform("size")
            holdings.append(assigned[["model", "dataset", "signal_time", "entry_time", "exit_time", "group", "instrument", "score", "label", "weight"]])

            periodic = (assigned.groupby(["signal_time", "entry_time", "exit_time", "group"], as_index=False)
                        .agg(gross_log_return=("label", "mean"),
                             gross_return=("simple_return", "mean"),
                             n_assets=("instrument", "size")))
            periodic["model"] = model
            periodic["dataset"] = dataset
            for group in range(1, n_groups + 1):
                group_rows = assigned.loc[assigned["group"].eq(group)]
                tc = _turnover_and_cost(group_rows, dataset_cost_bps)
                mask = periodic["group"].eq(group)
                periodic.loc[mask, ["buy_weight", "sell_weight", "turnover", "transaction_cost"]] = (
                    periodic.loc[mask, ["signal_time"]].merge(tc, on="signal_time", how="left")
                    [["buy_weight", "sell_weight", "turnover", "transaction_cost"]].to_numpy()
                )
            periodic["net_return"] = (1.0 + periodic["gross_return"]) * (1.0 - periodic["transaction_cost"]) - 1.0
            periodic["one_way_cost_bps"] = dataset_cost_bps

            benchmark = (assigned.groupby(["signal_time", "entry_time", "exit_time"], as_index=False)
                         .agg(gross_log_return=("label", "mean"),
                              gross_return=("simple_return", "mean"),
                              n_assets=("instrument", "size")))
            benchmark["model"] = model
            benchmark["dataset"] = dataset
            benchmark["group"] = 0
            # 基准也采用同样的每日等权调仓和成本口径，才可与 QN 多头公平比较。
            benchmark_weights = assigned[["signal_time", "instrument", "simple_return"]].drop_duplicates()
            benchmark_weights["weight"] = 1.0 / benchmark_weights.groupby("signal_time")["instrument"].transform("size")
            tc = _turnover_and_cost(benchmark_weights, dataset_cost_bps)
            benchmark = benchmark.merge(tc, on="signal_time", how="left", validate="one_to_one")
            benchmark["net_return"] = (1.0 + benchmark["gross_return"]) * (1.0 - benchmark["transaction_cost"]) - 1.0
            benchmark["one_way_cost_bps"] = dataset_cost_bps
            rows.extend([periodic, benchmark])
    return pd.concat(rows, ignore_index=True), pd.concat(holdings, ignore_index=True)


def _metrics(frame: pd.DataFrame) -> dict:
    frame = frame.sort_values("exit_time").copy()
    returns = frame["net_return"].to_numpy(dtype=float)
    wealth = np.cumprod(1.0 + returns)
    elapsed_days = max((frame["exit_time"].iloc[-1] - frame["entry_time"].iloc[0]).total_seconds() / 86_400.0, 1.0)
    periods_per_year = len(frame) * 365.25 / elapsed_days
    standard_deviation = returns.std(ddof=1) if len(returns) > 1 else np.nan
    annual_volatility = standard_deviation * np.sqrt(periods_per_year) if np.isfinite(standard_deviation) else np.nan
    sharpe = returns.mean() / standard_deviation * np.sqrt(periods_per_year) if standard_deviation > 0 else np.nan
    drawdown = wealth / np.maximum.accumulate(wealth) - 1.0
    return {
        "observations": len(frame),
        "periods_per_year": periods_per_year,
        "cumulative_return": wealth[-1] - 1.0,
        "annualized_return": wealth[-1] ** (365.25 / elapsed_days) - 1.0,
        "annualized_volatility": annual_volatility,
        "sharpe_rf0": sharpe,
        "max_drawdown": drawdown.min(),
        "win_rate": float((returns > 0).mean()),
        "average_turnover": frame["turnover"].mean(),
        "total_transaction_cost": frame["transaction_cost"].sum(),
        "average_assets": frame["n_assets"].mean(),
    }


def summarize(group_returns: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    metrics = []
    curves = []
    for keys, part in group_returns.groupby(["model", "dataset", "group"], sort=False):
        model, dataset, group = keys
        part = part.sort_values("exit_time").copy()
        part["nav"] = (1.0 + part["net_return"]).cumprod()
        part["gross_nav"] = (1.0 + part["gross_return"]).cumprod()
        part["series"] = "EW benchmark" if group == 0 else f"Q{group}"
        curves.append(part)
        metrics.append({"model": model, "dataset": dataset, "portfolio": "EW benchmark" if group == 0 else f"Q{group}",
                        **_metrics(part)})
    return pd.DataFrame(metrics), pd.concat(curves, ignore_index=True)


def _plot_dataset(curves: pd.DataFrame, metrics: pd.DataFrame, output_dir: Path, model: str, dataset: str, n_groups: int) -> None:
    subset = curves.query("model == @model and dataset == @dataset").copy()
    selected = subset[subset["group"].isin([0, n_groups])]
    fig, ax = plt.subplots(figsize=(9, 4.6))
    for series, part in selected.groupby("series"):
        ax.plot(part["exit_time"], part["nav"], label=series, linewidth=2)
    ax.set_title(f"{model} | {dataset} | Q{n_groups} versus equal-weight benchmark")
    ax.set_ylabel("Net asset value")
    ax.grid(alpha=.25)
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(output_dir / "figures" / f"{model}_{dataset}_Q{n_groups}_nav.png", dpi=160)
    plt.close(fig)

    data = metrics.query("model == @model and dataset == @dataset and portfolio != 'EW benchmark'").copy()
    data["group_number"] = data["portfolio"].str.replace("Q", "", regex=False).astype(int)
    data = data.sort_values("group_number")
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.bar(data["portfolio"], data["annualized_return"] * 100, color="#2474a3")
    ax.axhline(0, color="black", linewidth=.8)
    ax.set_title(f"{model} | {dataset} | group annualized net return")
    ax.set_ylabel("Annualized return (%)")
    ax.grid(axis="y", alpha=.25)
    fig.tight_layout()
    fig.savefig(output_dir / "figures" / f"{model}_{dataset}_groups.png", dpi=160)
    plt.close(fig)


def run_backtest(project_root: str | Path, n_groups: int, output_dir: str | Path, one_way_cost_bps: float | None = None) -> BacktestResult:
    """执行三模型共同样本上的等权分组回测。"""
    project_root = Path(project_root).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "figures").mkdir(exist_ok=True)

    panel, audit = load_common_panel(project_root)
    group_returns, holdings = build_group_returns(panel, n_groups=n_groups, one_way_cost_bps=one_way_cost_bps)
    metrics, curves = summarize(group_returns)
    for model in MODEL_SPECS:
        for dataset in DATASETS:
            _plot_dataset(curves, metrics, output_dir, model, dataset, n_groups)

    audit["n_groups"] = n_groups
    audit["one_way_cost_bps"] = audit["dataset"].map(BASELINE_ONE_WAY_COST_BPS) if one_way_cost_bps is None else one_way_cost_bps
    panel.to_parquet(output_dir / "common_test_panel.parquet", index=False)
    audit.to_csv(output_dir / "input_audit.csv", index=False)
    holdings.to_csv(output_dir / "holdings.csv", index=False)
    group_returns.to_csv(output_dir / "group_period_returns.csv", index=False)
    curves.to_csv(output_dir / "portfolio_nav.csv", index=False)
    metrics.to_csv(output_dir / "portfolio_metrics.csv", index=False)
    return BacktestResult(output_dir, group_returns, metrics, audit)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run grouped portfolio backtest.")
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1],
                        help="Repository root; defaults to the parent of backtest/")
    parser.add_argument("--n-groups", type=int, required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--one-way-cost-bps", type=float, default=None,
                        help="统一覆盖所有数据集的单边成本（bps）；不传则使用项目固定的市场成本。")
    args = parser.parse_args()
    result = run_backtest(args.project_root, args.n_groups, args.output, args.one_way_cost_bps)
    print(result.audit.to_string(index=False))
    print(f"Saved outputs to: {result.output_dir}")
