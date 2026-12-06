"""Qlib-backed grouped portfolio backtest for the three forecasting models.

The prediction files are already produced by the three model experiments. This
script does not re-train a model and does not alter their scores. It converts
the common Test predictions into Qlib signals, builds a small local Qlib quote
provider from the project's original prices, and runs Qlib's
``SimulatorExecutor`` with a Top-K strategy.  For QN, Top-K is exactly the
highest score group of the N-way cross-sectional grouping.

The Qlib execution report (return, cost, bench, turnover, positions) is the
official financial backtest output.  The older ``run_group_backtest.py`` is
retained only for ex-post Q1--QN descriptive group charts.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import shutil
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from run_group_backtest import (
    DATASETS,
    MODEL_SPECS,
    _assign_groups,
    load_common_panel,
)


INITIAL_ACCOUNT = 10_000_000.0


# Market-specific execution assumptions.  These are applied identically to
# Chronos, TimesNet and iTransformer, and identically to Q5 and Q10.
#
# All six prediction exports define returns from a future entry open to a
# future exit open, so ``deal_price`` remains ``open`` for every dataset.
# The apparent "intraday" data sets also have non-overlapping daily trade
# labels; they are consequently executed on Qlib's day calendar.
EXECUTION_BY_DATASET = {
    # A-share: 5 bps assumed commission on both sides plus 5 bps current
    # sell-side stamp duty; standard 100-share lot and RMB 5 minimum commission.
    "cn_daily": {
        "market": "A股",
        "open_cost": 0.0005,
        "close_cost": 0.0010,
        "min_cost": 5.0,
        "trade_unit": 100,
        "limit_threshold": None,
        "currency": "CNY",
    },
    "cn_hourly": {
        "market": "A股",
        "open_cost": 0.0005,
        "close_cost": 0.0010,
        "min_cost": 5.0,
        "trade_unit": 100,
        "limit_threshold": None,
        "currency": "CNY",
    },
    # US equities: a conservative 5 bps all-in one-way trading-friction
    # assumption (commission, spread and open-price slippage); whole shares.
    "us_daily": {
        "market": "美股",
        "open_cost": 0.0005,
        "close_cost": 0.0005,
        "min_cost": 0.0,
        "trade_unit": 1,
        "limit_threshold": None,
        "currency": "USD",
    },
    "us_hourly": {
        "market": "美股",
        "open_cost": 0.0005,
        "close_cost": 0.0005,
        "min_cost": 0.0,
        "trade_unit": 1,
        "limit_threshold": None,
        "currency": "USD",
    },
    # Binance spot: standard-user 10 bps maker/taker fee approximation;
    # crypto assets can be held fractionally.
    "crypto_daily": {
        "market": "Binance现货",
        "open_cost": 0.0010,
        "close_cost": 0.0010,
        "min_cost": 0.0,
        "trade_unit": None,
        "limit_threshold": None,
        "currency": "USDT",
    },
    "crypto_4h": {
        "market": "Binance现货",
        "open_cost": 0.0010,
        "close_cost": 0.0010,
        "min_cost": 0.0,
        "trade_unit": None,
        "limit_threshold": None,
        "currency": "USDT",
    },
}


def _utc_day(values: pd.Series | pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Map UTC timestamps to Qlib's date-level execution calendar."""
    converted = pd.to_datetime(values, utc=True)
    if isinstance(converted, pd.Series):
        return converted.dt.tz_convert("UTC").dt.tz_localize(None).dt.normalize()
    return converted.tz_convert("UTC").tz_localize(None).normalize()


def _import_project_data(project_root: Path):
    path = project_root / "data" / "data.py"
    spec = importlib.util.spec_from_file_location("project_shared_data", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"无法加载统一数据模块：{path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_qlib_provider(provider: Path, quotes: pd.DataFrame, calendar: pd.DatetimeIndex) -> None:
    """Write the minimal Qlib binary provider required by SimulatorExecutor."""
    if provider.exists():
        shutil.rmtree(provider)
    (provider / "calendars").mkdir(parents=True)
    (provider / "instruments").mkdir()
    (provider / "features").mkdir()

    (provider / "calendars" / "day.txt").write_text(
        "\n".join(pd.Timestamp(x).strftime("%Y-%m-%d") for x in calendar) + "\n",
        encoding="utf-8",
    )
    instruments = sorted(quotes["qlib_instrument"].unique())
    start, end = calendar[0].strftime("%Y-%m-%d"), calendar[-1].strftime("%Y-%m-%d")
    (provider / "instruments" / "all.txt").write_text(
        "\n".join(f"{code}\t{start}\t{end}" for code in instruments) + "\n", encoding="utf-8"
    )

    for code, part in quotes.groupby("qlib_instrument", sort=True):
        values = part.set_index("date").reindex(calendar)["price"].to_numpy(dtype=float)
        if not np.isfinite(values).all() or (values <= 0).any():
            raise ValueError(f"{code} 的 Qlib 报价存在空值或非正价格。")
        feature_dir = provider / "features" / code.lower()
        feature_dir.mkdir()
        fields = {
            "open": values,
            "close": values,
            "factor": np.ones(len(values)),
            # 不启用成交量约束时 volume 不影响交易；保留足够大的正值避免被视为停牌。
            "volume": np.full(len(values), 1.0e12),
            "change": np.zeros(len(values)),
        }
        for field, field_values in fields.items():
            np.concatenate(([0.0], field_values)).astype("<f4").tofile(feature_dir / f"{field}.day.bin")


def _prepare_dataset_quotes(project_root: Path, dataset: str, panel: pd.DataFrame, provider: Path):
    """Use the exact unified input prices at every entry/exit date.

    Qlib works on a date calendar.  Signals are formed after the prior session
    close and orders are submitted on the next calendar date's open.  Thus the
    calendar records one open price per entry/exit date; the model's original
    signal time is retained in the exported input audit.
    """
    shared_data = _import_project_data(project_root)
    market = shared_data.load_market(dataset).copy()
    market["start"] = pd.to_datetime(market["start"], utc=True)
    market["date"] = _utc_day(market["start"])
    market = market[["start", "date", "instrument", "price"]].drop_duplicates(["start", "instrument"])

    schedule = panel[["signal_time", "entry_time", "exit_time"]].drop_duplicates().copy()
    schedule["signal_date"] = _utc_day(schedule["signal_time"])
    schedule["entry_date"] = _utc_day(schedule["entry_time"])
    schedule["exit_date"] = _utc_day(schedule["exit_time"])
    schedule = schedule.sort_values("entry_time")
    final_exit_date = schedule["exit_date"].max()
    # Qlib needs one later calendar point to delimit the last execution step.
    dummy_date = final_exit_date + pd.Timedelta(days=1)
    calendar = pd.DatetimeIndex(
        sorted(set(schedule["signal_date"]) | set(schedule["entry_date"]) | set(schedule["exit_date"]) | {dummy_date})
    )

    instruments = sorted(panel["instrument"].unique())
    code_map = {instrument: f"s{index:03d}" for index, instrument in enumerate(instruments)}
    exact = market.set_index(["start", "instrument"])["price"]

    # Start from available market prices by UTC day, then overwrite all dates
    # carrying actual entry or exit prices. This makes Qlib's marked-to-market
    # return over an entry-to-next-entry interval exactly the exported label.
    daily = market.sort_values("start").groupby(["date", "instrument"], as_index=False).first()
    quote = pd.MultiIndex.from_product([calendar, instruments], names=["date", "instrument"]).to_frame(index=False)
    quote = quote.merge(daily[["date", "instrument", "price"]], on=["date", "instrument"], how="left")
    quote = quote.set_index(["date", "instrument"])

    for row in panel[["entry_time", "exit_time", "instrument", "label"]].drop_duplicates().itertuples(index=False):
        try:
            entry_price = float(exact.loc[(row.entry_time, row.instrument)])
            exit_price = float(exact.loc[(row.exit_time, row.instrument)])
        except KeyError as exc:
            raise ValueError(f"{dataset}/{row.instrument} 缺少 entry/exit 原始价格：{exc}") from exc
        reconstructed = np.log(exit_price / entry_price)
        if not np.isclose(reconstructed, float(row.label), rtol=0.0, atol=2e-6):
            raise ValueError(
                f"{dataset}/{row.instrument} 的原始价格与导出 label 不一致："
                f"{reconstructed:.8f} vs {float(row.label):.8f}"
            )
        quote.loc[(_utc_day(pd.DatetimeIndex([row.entry_time]))[0], row.instrument), "price"] = entry_price
        quote.loc[(_utc_day(pd.DatetimeIndex([row.exit_time]))[0], row.instrument), "price"] = exit_price

    quote = quote.groupby(level="instrument", group_keys=False).apply(lambda x: x.ffill().bfill())
    quote = quote.reset_index()
    quote["qlib_instrument"] = quote["instrument"].map(code_map)
    _write_qlib_provider(provider, quote, calendar)
    return schedule, calendar, quote, code_map


def _top_group_size(data: pd.DataFrame, model: str, n_groups: int) -> int:
    frame = data[["signal_time", "instrument", f"score_{model}"]].rename(columns={f"score_{model}": "score"})
    assigned = _assign_groups(frame, n_groups)
    sizes = assigned.loc[assigned["group"].eq(n_groups)].groupby("signal_time").size()
    if sizes.nunique() != 1:
        raise ValueError(f"{model} 的 Q{n_groups} 标的数不是固定值，不能安全映射为 Qlib Top-K：{sizes.value_counts().to_dict()}")
    return int(sizes.iloc[0])


def _make_signal(data: pd.DataFrame, model: str, code_map: dict[str, str]) -> pd.DataFrame:
    signal = data[["signal_time", "instrument", f"score_{model}"]].copy()
    signal["datetime"] = _utc_day(signal["signal_time"])
    signal["instrument"] = signal["instrument"].map(code_map)
    signal = signal.rename(columns={f"score_{model}": "score"})[["datetime", "instrument", "score"]]
    if signal.duplicated(["datetime", "instrument"]).any():
        raise ValueError(f"{model} 在一个 Qlib 日历日期内有重复信号；请先核实信号频率。")
    # Qlib Top-K needs a deterministic order at an exact score tie.  The common
    # grouping protocol ranks ties by instrument, so we add a numerically
    # negligible lexicographic perturbation solely to reproduce that rule.
    signal = signal.sort_values(["datetime", "score", "instrument"], kind="mergesort")
    tie_break = signal.groupby("datetime").cumcount() / signal.groupby("datetime")["instrument"].transform("size")
    signal["score"] = signal["score"] + tie_break * 1e-12
    return signal.set_index(["datetime", "instrument"]).sort_index()


def _make_ew_benchmark(data: pd.DataFrame, calendar: pd.DatetimeIndex) -> pd.Series:
    frame = data[["exit_time", "instrument", "label"]].drop_duplicates().copy()
    frame["date"] = _utc_day(frame["exit_time"])
    simple = np.expm1(frame["label"])
    by_exit = pd.DataFrame({"date": frame["date"], "simple_return": simple}).groupby("date")["simple_return"].mean()
    benchmark = pd.Series(0.0, index=calendar)
    benchmark.loc[by_exit.index] = by_exit
    return benchmark


def _summarize_report(report: pd.DataFrame, model: str, dataset: str, n_groups: int) -> dict:
    report = report.copy().sort_index()
    report["net_return"] = report["return"] - report["cost"]
    net = report["net_return"].to_numpy(dtype=float)
    nav = np.cumprod(1.0 + net)
    elapsed_days = max((report.index[-1] - report.index[0]).total_seconds() / 86400.0, 1.0)
    periods_per_year = len(report) * 365.25 / elapsed_days
    volatility = float(np.std(net, ddof=1) * np.sqrt(periods_per_year)) if len(net) > 1 else np.nan
    sharpe = float(np.mean(net) / np.std(net, ddof=1) * np.sqrt(periods_per_year)) if len(net) > 1 and np.std(net, ddof=1) > 0 else np.nan
    drawdown = nav / np.maximum.accumulate(nav) - 1.0
    return {
        "model": model,
        "dataset": dataset,
        "portfolio": f"Q{n_groups} long-only",
        "observations": len(report),
        "cumulative_return": float(nav[-1] - 1.0),
        "annualized_return": float(nav[-1] ** (365.25 / elapsed_days) - 1.0),
        "annualized_volatility": volatility,
        "sharpe_rf0": sharpe,
        "max_drawdown": float(drawdown.min()),
        "win_rate": float((net > 0).mean()),
        "average_turnover": float(report["turnover"].mean()),
        "total_transaction_cost": float(report["cost"].sum()),
        "initial_account": INITIAL_ACCOUNT,
    }


def _plot_qn_vs_benchmark(report: pd.DataFrame, output: Path, title: str) -> None:
    frame = report.copy().sort_index()
    strategy_nav = (1.0 + frame["return"] - frame["cost"]).cumprod()
    benchmark_nav = (1.0 + frame["bench"]).cumprod()
    fig, ax = plt.subplots(figsize=(9, 4.6))
    ax.plot(strategy_nav.index, strategy_nav, label="Qlib QN net portfolio", linewidth=2)
    ax.plot(benchmark_nav.index, benchmark_nav, label="Equal-weight benchmark", linewidth=2)
    ax.set_title(title)
    ax.set_ylabel("Net asset value")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    plt.close(fig)


def _execution_audit() -> pd.DataFrame:
    """Return the frozen per-dataset execution assumptions for disclosure."""
    rows = []
    for dataset in DATASETS:
        setting = EXECUTION_BY_DATASET[dataset]
        rows.append(
            {
                "dataset": dataset,
                "market": setting["market"],
                "currency": setting["currency"],
                "deal_price": "open",
                "qlib_frequency": "day",
                "open_cost_bps": setting["open_cost"] * 10_000.0,
                "close_cost_bps": setting["close_cost"] * 10_000.0,
                "min_cost": setting["min_cost"],
                "trade_unit": setting["trade_unit"],
                "limit_threshold": setting["limit_threshold"],
                "price_impact_cost": 0.0,
                "volume_constraint": "not_enabled",
            }
        )
    return pd.DataFrame(rows)


def run_qlib_backtest(project_root: str | Path, n_groups: int, output_dir: str | Path) -> pd.DataFrame:
    """Run the official Qlib execution backtest for all models and datasets."""
    if n_groups not in (5, 10):
        raise ValueError("本项目只允许五分组或十分组。")
    project_root = Path(project_root).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "qlib_provider").mkdir(exist_ok=True)
    (output_dir / "reports").mkdir(exist_ok=True)
    (output_dir / "positions").mkdir(exist_ok=True)
    (output_dir / "figures").mkdir(exist_ok=True)

    panel, audit = load_common_panel(project_root)
    audit["n_groups"] = n_groups
    audit.to_csv(output_dir / "input_audit.csv", index=False)
    _execution_audit().to_csv(output_dir / "execution_settings.csv", index=False)
    panel.to_parquet(output_dir / "common_test_panel.parquet", index=False)

    # Import lazily so the script gives a useful message when run from base Python.
    try:
        import qlib
        from qlib.backtest import backtest
        from qlib.constant import REG_CN
    except ImportError as exc:
        raise ImportError(
            "未检测到 pyqlib。请在已安装 pyqlib 的 Python 环境中运行本脚本。"
        ) from exc

    if str(Path(__file__).resolve().parent) not in sys.path:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    all_metrics = []
    for dataset in DATASETS:
        data = panel.loc[panel["dataset"].eq(dataset)].copy()
        setting = EXECUTION_BY_DATASET[dataset]
        provider = output_dir / "qlib_provider" / dataset
        schedule, calendar, _quotes, code_map = _prepare_dataset_quotes(project_root, dataset, data, provider)
        benchmark = _make_ew_benchmark(data, calendar)
        end_date = schedule["exit_date"].max()

        # Qlib's day calendar contains an extra trailing point solely to delimit
        # the final execution step; `end_time` remains the actual final exit day.
        qlib.init(provider_uri=str(provider), region=REG_CN, kernels=1, clear_mem_cache=True)
        for model in MODEL_SPECS:
            topk = _top_group_size(data, model, n_groups)
            signal = _make_signal(data, model, code_map)
            strategy = {
                "class": "TopkDropoutLiquidateStrategy",
                "module_path": "qlib_strategies",
                "kwargs": {
                    "signal": signal,
                    "topk": topk,
                    "n_drop": topk,
                    "hold_thresh": 1,
                    "only_tradable": True,
                    "forbid_all_trade_at_limit": False,
                    "risk_degree": 1.0,
                },
            }
            executor = {
                "class": "SimulatorExecutor",
                "module_path": "qlib.backtest.executor",
                "kwargs": {"time_per_step": "day", "generate_portfolio_metrics": True},
            }
            portfolio_metrics, _indicator = backtest(
                start_time=calendar[0],
                end_time=end_date,
                strategy=strategy,
                executor=executor,
                benchmark=benchmark,
                account=INITIAL_ACCOUNT,
                exchange_kwargs={
                    "freq": "day",
                    "codes": sorted(code_map.values()),
                    "deal_price": "open",
                    "open_cost": setting["open_cost"],
                    "close_cost": setting["close_cost"],
                    "min_cost": setting["min_cost"],
                    "trade_unit": setting["trade_unit"],
                    "limit_threshold": setting["limit_threshold"],
                },
            )
            report, positions = portfolio_metrics["1day"]
            report = report.copy()
            report.index.name = "datetime"
            report.to_csv(output_dir / "reports" / f"{model}_{dataset}_report_normal_1day.csv")
            pd.to_pickle(positions, output_dir / "positions" / f"{model}_{dataset}_positions_normal_1day.pkl")
            _plot_qn_vs_benchmark(report, output_dir / "figures" / f"{model}_{dataset}_Q{n_groups}_qlib_nav.png", f"Qlib | {model} | {dataset} | Q{n_groups}")
            all_metrics.append(
                {
                    **_summarize_report(report, model, dataset, n_groups),
                    "market": setting["market"],
                    "currency": setting["currency"],
                    "open_cost_bps": setting["open_cost"] * 10_000.0,
                    "close_cost_bps": setting["close_cost"] * 10_000.0,
                    "min_cost": setting["min_cost"],
                    "trade_unit": setting["trade_unit"],
                }
            )

    metrics = pd.DataFrame(all_metrics).sort_values(["dataset", "model"]).reset_index(drop=True)
    metrics.to_csv(output_dir / "qlib_portfolio_metrics.csv", index=False)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Qlib grouped portfolio backtest.")
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1],
                        help="Repository root; defaults to the parent of backtest/")
    parser.add_argument("--n-groups", type=int, required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    metrics = run_qlib_backtest(args.project_root, args.n_groups, args.output)
    print(metrics.to_string(index=False))
    print(f"Saved Qlib outputs to: {Path(args.output).expanduser().resolve()}")


if __name__ == "__main__":
    # Required on macOS because Qlib may create worker processes while loading data.
    main()
