"""Pair the completed Q5 and Q10 Qlib accounts; never re-run the backtest.

Run after both group reports have finished. Only the common normal-cost top
portfolios are compared for investment results. Cost/capacity sensitivities
use matching scenarios on both sides.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import html
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from prediction_panel import DATASETS, MODEL_SPECS

MODELS = list(MODEL_SPECS)
NAMES = {
    "cn_daily": "A股日频",
    "us_daily": "美股日频",
    "crypto_daily": "加密货币日频",
    "cn_hourly": "A股小时输入",
    "us_hourly": "美股小时输入",
    "crypto_4h": "加密货币4小时输入",
}
CHART = {
    "cn_daily": "China daily",
    "us_daily": "US daily",
    "crypto_daily": "Crypto daily",
    "cn_hourly": "China hourly input",
    "us_hourly": "US hourly input",
    "crypto_4h": "Crypto 4h input",
}
COLORS = dict(zip(MODELS, ["#3478b9", "#e07c38", "#289575", "#8663b8", "#c55f82"]))
KEYS = ["dataset", "model"]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_account(
    root: Path, dataset: str, capped: bool
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    directory = root / ("qlib_results" if capped else "无容量约束对照") / dataset
    m = pd.read_csv(directory / "portfolio_metrics_all.csv")
    meta = json.loads((directory / "audit/run_environment.json").read_text(encoding="utf-8"))
    periods = pd.read_csv(directory / "period_returns_all.csv") if capped else pd.DataFrame()
    return m, periods, meta


def _check_pair(
    q5: Path, q10: Path
) -> tuple[
    pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, tuple[pd.DataFrame, pd.DataFrame, dict]
]:
    account, periods, no_cap = {5: [], 10: []}, {5: [], 10: []}, {5: [], 10: []}
    identity = {}
    critical = [
        "initial_account",
        "risk_degree",
        "cash_buffer",
        "cost_multipliers",
        "execution",
        "market_impact",
        "limit_threshold",
        "volume_constraints",
        "nonzero_observed_volume_required",
        "volume_cap_basis",
        "provider_volume",
    ]
    for dataset in DATASETS:
        row = {"dataset": dataset}
        for n, root in [(5, q5), (10, q10)]:
            full, ret, env = _read_account(root, dataset, capped=True)
            ref, _, ref_env = _read_account(root, dataset, capped=False)
            if (
                env.get("groups") != n
                or env.get("volume_constraints") != 0.1
                or env.get("risk_degree") != 0.98
                or env.get("cash_buffer") != 0.02
                or ref_env.get("groups") != n
                or ref_env.get("volume_constraints") is not None
                or ref_env.get("nonzero_observed_volume_required") is not True
            ):
                raise ValueError(f"{dataset}/Q{n}: unexpected or incomplete account settings")
            if len(full) != 3 + 5 * (n + 2) or len(ref) != 18:
                raise ValueError(f"{dataset}/Q{n}: missing capped or uncapped accounts")
            if full[["model", "group", "cost_multiplier"]].duplicated().any():
                raise ValueError(f"{dataset}/Q{n}: duplicated account")
            if (
                not full.minimum_cash.ge(-0.01).all()
                or not full[
                    [
                        "account_nav_reconciled",
                        "cost_reconciled",
                        "period_return_product_reconciled",
                    ]
                ]
                .all()
                .all()
                or not full.max_reference_bar_participation.le(0.100001).all()
                or not ref.minimum_cash.ge(-0.01).all()
                or not ref[
                    [
                        "account_nav_reconciled",
                        "cost_reconciled",
                        "period_return_product_reconciled",
                    ]
                ]
                .all()
                .all()
            ):
                raise ValueError(f"{dataset}/Q{n}: account or capacity audit failed")
            if len(ret.groupby(["model", "group", "cost_multiplier"])) != len(full):
                raise ValueError(f"{dataset}/Q{n}: incomplete period-return series")
            if n == 5:
                reference_env, ref_ref_env = env, ref_env
            else:
                if any(env.get(k) != reference_env.get(k) for k in critical):
                    raise ValueError(f"{dataset}: Q5 and Q10 formal settings differ")
                if any(
                    ref_env.get(k) != ref_ref_env.get(k)
                    for k in critical
                    if k != "volume_constraints"
                ):
                    raise ValueError(f"{dataset}: Q5 and Q10 uncapped settings differ")
            account[n].append(full)
            periods[n].append(ret)
            no_cap[n].append(ref)
            row[f"q{n}_accounts"] = len(full)
            row[f"q{n}_reference_accounts"] = len(ref)
        left = q5 / "qlib_results" / dataset
        right = q10 / "qlib_results" / dataset
        for name in ("common_test_panel.parquet", "audit/input_fingerprints.csv"):
            path_left, path_right = left / name, right / name
            if _sha(path_left) != _sha(path_right):
                raise ValueError(f"{dataset}: Q5/Q10 {name} differs")
            row[name.replace("/", "_") + "_sha256"] = _sha(path_left)
        identity[dataset] = row
    q5_m, q10_m = (pd.concat(account[n], ignore_index=True) for n in (5, 10))
    q5_r, q10_r = (pd.concat(periods[n], ignore_index=True) for n in (5, 10))
    q5_nc, q10_nc = (pd.concat(no_cap[n], ignore_index=True) for n in (5, 10))
    # A common benchmark is essential: otherwise Q10-Q5 could be a benchmark difference.
    ew5 = q5_m.loc[
        q5_m.model.eq("EW"), ["dataset", "cost_multiplier", "final_account", "cumulative_return"]
    ]
    ew10 = q10_m.loc[
        q10_m.model.eq("EW"), ["dataset", "cost_multiplier", "final_account", "cumulative_return"]
    ]
    benchmarks = ew5.merge(
        ew10, on=["dataset", "cost_multiplier"], suffixes=("_q5", "_q10"), validate="one_to_one"
    )
    if len(benchmarks) != 18 or not np.allclose(
        benchmarks.final_account_q5, benchmarks.final_account_q10, atol=1e-5, rtol=0
    ):
        raise ValueError("Q5/Q10 matched EW accounts are not identical")
    ew_ret5 = q5_r.loc[q5_r.model.eq("EW"), ["dataset", "cost_multiplier", "datetime", "nav"]]
    ew_ret10 = q10_r.loc[q10_r.model.eq("EW"), ["dataset", "cost_multiplier", "datetime", "nav"]]
    ew_dates = ["dataset", "cost_multiplier", "datetime"]
    ew_path = ew_ret5.merge(ew_ret10, on=ew_dates, suffixes=("_q5", "_q10"), validate="one_to_one")
    if (
        len(ew_path) != len(ew_ret5)
        or len(ew_path) != len(ew_ret10)
        or not np.allclose(ew_path.nav_q5, ew_path.nav_q10, atol=1e-9, rtol=0)
    ):
        raise ValueError("Q5/Q10 matched EW account paths differ")
    nr5 = q5_nc.loc[q5_nc.model.eq("EW"), ["dataset", "cost_multiplier", "final_account"]]
    nr10 = q10_nc.loc[q10_nc.model.eq("EW"), ["dataset", "cost_multiplier", "final_account"]]
    no_cap_ew = nr5.merge(
        nr10, on=["dataset", "cost_multiplier"], suffixes=("_q5", "_q10"), validate="one_to_one"
    )
    if len(no_cap_ew) != 18 or not np.allclose(
        no_cap_ew.final_account_q5, no_cap_ew.final_account_q10, atol=1e-5, rtol=0
    ):
        raise ValueError("Q5/Q10 no-cap EW accounts differ")
    meta = {
        "markets": DATASETS,
        "models": MODELS,
        "source_q5": str(q5),
        "source_q10": str(q10),
        "dataset_identity": list(identity.values()),
        "benchmark_max_nav_difference": float((ew_path.nav_q5 - ew_path.nav_q10).abs().max()),
        "benchmark_max_return_difference": float(
            (benchmarks.cumulative_return_q5 - benchmarks.cumulative_return_q10).abs().max()
        ),
    }
    return q5_m, q10_m, q5_r, q10_r, (q5_nc, q10_nc, meta)


def _target_nested(q5: Path, q10: Path) -> pd.DataFrame:
    rows = []
    keys = ["dataset", "model", "signal_time", "instrument"]
    for dataset in DATASETS:

        def top(n, root):
            file = root / "qlib_results" / dataset / "audit/group_assignments.csv"
            a = pd.read_csv(file, usecols=keys + ["group", "rank", "n_assets"])
            a = a.loc[a.group.eq(n)].drop(columns="group")
            if a.duplicated(keys).any():
                raise ValueError(f"{dataset}: duplicated Q{n} assignment")
            return a

        a, b = top(5, q5), top(10, q10)
        joint = b.merge(
            a, on=keys, how="left", indicator=True, suffixes=("_q10", "_q5"), validate="one_to_one"
        )
        if (
            not joint._merge.eq("both").all()
            or not joint.rank_q10.eq(joint.rank_q5).all()
            or not joint.n_assets_q10.eq(joint.n_assets_q5).all()
        ):
            raise ValueError(f"{dataset}: Q10 target is not a ranked subset of Q5")
        a_size = a.groupby(["dataset", "model", "signal_time"]).size().rename("q5_target_size")
        b_size = b.groupby(["dataset", "model", "signal_time"]).size().rename("q10_target_size")
        sizes = pd.concat([a_size, b_size], axis=1, verify_integrity=False)
        if sizes.isna().any().any():
            raise ValueError(f"{dataset}: Q5/Q10 signal schedules differ")
        for model, part in sizes.reset_index().groupby("model"):
            rows.append(
                {
                    "dataset": dataset,
                    "model": model,
                    "signal_times": len(part),
                    "q5_mean_target_size": part.q5_target_size.mean(),
                    "q10_mean_target_size": part.q10_target_size.mean(),
                    "q5_min_target_size": int(part.q5_target_size.min()),
                    "q10_min_target_size": int(part.q10_target_size.min()),
                    "q10_target_inside_q5_fraction": 1.0,
                }
            )
    target = pd.DataFrame(rows)
    if len(target) != len(DATASETS) * len(MODELS):
        raise ValueError("Q5/Q10 target comparisons are incomplete")
    return target


def _realized_holding(root: Path, n: int) -> pd.DataFrame:
    values = []
    for dataset in DATASETS:
        for model in MODELS:
            path = (
                root / "qlib_results" / dataset / "positions" / f"{model}_{dataset}_{n}_cost1.csv"
            )
            p = pd.read_csv(path, usecols=["datetime", "instrument", "weight"])
            p = p.loc[p.instrument.ne("CASH")]
            grouped = p.groupby("datetime")
            if not grouped.ngroups:
                raise ValueError(f"{dataset}/{model}/Q{n}: no realized stock positions")
            count = grouped.instrument.size()
            largest = grouped.weight.max()
            values.append(
                {
                    "dataset": dataset,
                    "model": model,
                    f"q{n}_mean_realized_holdings": count.mean(),
                    f"q{n}_p90_largest_weight": largest.quantile(0.9),
                    f"q{n}_min_realized_holdings": int(count.min()),
                }
            )
    return pd.DataFrame(values)


def _top(m: pd.DataFrame, n: int) -> pd.DataFrame:
    t = m.loc[m.model.ne("EW") & m.group.eq(n) & m.cost_multiplier.eq(1)].copy()
    if len(t) != 30 or t[KEYS].duplicated().any():
        raise ValueError(f"Missing 30 distinct Q{n} top portfolios at normal cost")
    return t


def _pair_accounts(q5_m: pd.DataFrame, q10_m: pd.DataFrame) -> pd.DataFrame:
    a, b = _top(q5_m, 5), _top(q10_m, 10)
    paired = a.merge(
        b, on=KEYS + ["cost_multiplier"], suffixes=("_q5", "_q10"), validate="one_to_one"
    )
    if len(paired) != 30:
        raise ValueError("No complete 30-pair comparison")
    if not (
        paired.test_start_q5.eq(paired.test_start_q10).all()
        and paired.test_end_q5.eq(paired.test_end_q10).all()
        and paired.initial_account_q5.eq(paired.initial_account_q10).all()
    ):
        raise ValueError("Portfolio test period or capital differs")
    paired["return_q10_minus_q5_pp"] = 100 * (
        paired.cumulative_return_q10 - paired.cumulative_return_q5
    )
    paired["annual_return_q10_minus_q5_pp"] = 100 * (
        paired.annualized_return_q10 - paired.annualized_return_q5
    )
    paired["sharpe_q10_minus_q5"] = paired.sharpe_rf0_q10 - paired.sharpe_rf0_q5
    paired["drawdown_improvement_q10_pp"] = 100 * (paired.max_drawdown_q10 - paired.max_drawdown_q5)
    paired["turnover_q10_minus_q5"] = paired.annualized_turnover_q10 - paired.annualized_turnover_q5
    paired["offtarget_q10_minus_q5_pp"] = 100 * (
        paired.max_outside_target_exposure_q10 - paired.max_outside_target_exposure_q5
    )
    return paired


def _paired_periods(
    q5_r: pd.DataFrame, q10_r: pd.DataFrame, accounts: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    def reduce(r, n):
        t = r.loc[
            r.model.ne("EW") & r.group.eq(n) & r.cost_multiplier.eq(1),
            ["dataset", "model", "datetime", "net_return", "nav"],
        ]
        if t.duplicated(KEYS + ["datetime"]).any():
            raise ValueError(f"Duplicate Q{n} return timestamps")
        return t

    a, b = reduce(q5_r, 5), reduce(q10_r, 10)
    joined = a.merge(b, on=KEYS + ["datetime"], suffixes=("_q5", "_q10"), validate="one_to_one")
    if len(joined) != len(a) or len(joined) != len(b):
        raise ValueError("Q5/Q10 top portfolios do not have identical period dates")
    joined["datetime"] = pd.to_datetime(joined.datetime, utc=True)
    joined["relative_nav_q10_over_q5"] = joined.nav_q10 / joined.nav_q5
    joined["period_spread_q10_minus_q5"] = joined.net_return_q10 - joined.net_return_q5
    summaries = []
    for (dataset, model), part in joined.groupby(KEYS):
        t = part.sort_values("datetime")
        account = accounts.loc[accounts.dataset.eq(dataset) & accounts.model.eq(model)].iloc[0]
        relative = t.relative_nav_q10_over_q5.to_numpy()
        peak = np.maximum.accumulate(np.r_[1.0, relative])[1:]
        spread = t.period_spread_q10_minus_q5.to_numpy()
        freq = len(t) * 365.25 / account.elapsed_days_q5
        std = spread.std(ddof=1)
        if not np.isclose(
            relative[-1], account.final_account_q10 / account.final_account_q5, atol=1e-9
        ):
            raise ValueError(f"{dataset}/{model}: relative NAV does not reconcile")
        summaries.append(
            {
                "dataset": dataset,
                "model": model,
                "periods": len(t),
                "final_relative_nav": relative[-1],
                "relative_annualized_return": relative[-1] ** (365.25 / account.elapsed_days_q5)
                - 1,
                "relative_max_drawdown": float((relative / peak - 1).min()),
                "q10_period_outperformance": float(np.mean(spread > 0)),
                "paired_active_ir": (
                    float(spread.mean() / std * np.sqrt(freq)) if std > 0 else np.nan
                ),
                "worst_period_spread_pp": float(spread.min() * 100),
            }
        )
    return joined, pd.DataFrame(summaries)


def _cost_pair(q5_m: pd.DataFrame, q10_m: pd.DataFrame) -> pd.DataFrame:
    def reshape(m, n, suffix):
        t = m.loc[
            m.model.ne("EW") & m.group.eq(n), KEYS + ["cost_multiplier", "cumulative_return"]
        ].copy()
        if len(t) != 90 or t.duplicated(KEYS + ["cost_multiplier"]).any():
            raise ValueError(f"Q{n}: missing 0×/1×/2× cost scenarios")
        return t.rename(columns={"cumulative_return": f"return_{suffix}"})

    a = reshape(q5_m, 5, "q5")
    b = reshape(q10_m, 10, "q10")
    cost = a.merge(b, on=KEYS + ["cost_multiplier"], validate="one_to_one")
    cost["q10_minus_q5_pp"] = 100 * (cost.return_q10 - cost.return_q5)
    base = cost.loc[cost.cost_multiplier.eq(1), KEYS + ["q10_minus_q5_pp"]]
    cost = cost.merge(
        base.rename(columns={"q10_minus_q5_pp": "base_gap_pp"}), on=KEYS, validate="many_to_one"
    )
    cost["gap_change_from_normal_pp"] = cost.q10_minus_q5_pp - cost.base_gap_pp
    return cost


def _capacity_pair(q5_nc: pd.DataFrame, q10_nc: pd.DataFrame, paired: pd.DataFrame) -> pd.DataFrame:
    def reduce(m, n, tag):
        t = m.loc[
            m.model.ne("EW") & m.group.eq(n) & m.cost_multiplier.eq(1),
            KEYS + ["cumulative_return", "sharpe_rf0", "average_holdings"],
        ].copy()
        if len(t) != 30 or t[KEYS].duplicated().any():
            raise ValueError(f"Q{n}: incomplete no-cap reference")
        return t.rename(
            columns={
                x: f"{x}_{tag}" for x in ["cumulative_return", "sharpe_rf0", "average_holdings"]
            }
        )

    a, b = reduce(q5_nc, 5, "q5_nocap"), reduce(q10_nc, 10, "q10_nocap")
    cap = (
        paired[
            KEYS
            + [
                "cumulative_return_q5",
                "cumulative_return_q10",
                "partially_filled_orders_q5",
                "partially_filled_orders_q10",
                "executed_orders_q5",
                "executed_orders_q10",
                "max_outside_target_exposure_q5",
                "max_outside_target_exposure_q10",
            ]
        ]
        .merge(a, on=KEYS, validate="one_to_one")
        .merge(b, on=KEYS, validate="one_to_one")
    )
    cap["q5_cap_effect_pp"] = 100 * (cap.cumulative_return_q5 - cap.cumulative_return_q5_nocap)
    cap["q10_cap_effect_pp"] = 100 * (cap.cumulative_return_q10 - cap.cumulative_return_q10_nocap)
    cap["q10_minus_q5_cap_effect_pp"] = cap.q10_cap_effect_pp - cap.q5_cap_effect_pp
    cap["q5_partial_fraction"] = cap.partially_filled_orders_q5 / cap.executed_orders_q5
    cap["q10_partial_fraction"] = cap.partially_filled_orders_q10 / cap.executed_orders_q10
    return cap


def _image(fig, folder: Path, filename: str) -> str:
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / filename
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return (
        f'<img loading="lazy" alt="{html.escape(filename)}" src="data:image/png;base64,{encoded}">'
    )


def _axis(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=0.18)


def _matrix(ax, frame, field: str, title: str, decimals=1):
    matrix = (
        frame.pivot(index="model", columns="dataset", values=field)
        .reindex(index=MODELS, columns=DATASETS)
        .to_numpy(dtype=float)
    )
    bound = max(np.max(np.abs(matrix)), 0.1)
    img = ax.imshow(matrix, cmap="RdYlGn", vmin=-bound, vmax=bound, aspect="auto")
    ax.set_xticks(
        range(len(DATASETS)), [CHART[d] for d in DATASETS], rotation=40, ha="right", fontsize=8
    )
    ax.set_yticks(range(len(MODELS)), MODELS, fontsize=9)
    ax.set_title(title, fontsize=11)
    for i in range(len(MODELS)):
        for j in range(len(DATASETS)):
            x = matrix[i, j]
            label = (
                f"{x:+.{decimals}f}"
                if abs(x) >= 0.5 * 10 ** (-decimals)
                else ("0." + "0" * decimals)
            )
            ax.text(
                j,
                i,
                label,
                ha="center",
                va="center",
                fontsize=8,
                color="white" if abs(x) > 0.6 * bound else "#23313c",
            )
    return img


def _difference_heatmaps(paired: pd.DataFrame, figdir: Path) -> str:
    fig, axes = plt.subplots(3, 1, figsize=(11.6, 11.3))
    items = [
        ("return_q10_minus_q5_pp", "Q10 − Q5 cumulative return (pp)"),
        ("sharpe_q10_minus_q5", "Q10 − Q5 Sharpe"),
        ("drawdown_improvement_q10_pp", "Q10 − Q5 max drawdown (pp; higher = smaller loss)"),
    ]
    for ax, (field, title) in zip(axes, items):
        image = _matrix(ax, paired, field, title, decimals=2 if "Sharpe" in title else 1)
        fig.colorbar(image, ax=ax, shrink=0.73, pad=0.015)
    fig.subplots_adjust(hspace=0.96, right=0.91, left=0.12, top=0.97, bottom=0.10)
    return _image(fig, figdir, "Q5_Q10收益风险配对差异.png")


def _relative_paths(periods: pd.DataFrame, figdir: Path) -> str:
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 7))
    for ax, dataset in zip(axes.flat, DATASETS):
        sel = periods.loc[periods.dataset.eq(dataset)]
        for model in MODELS:
            p = sel.loc[sel.model.eq(model)].sort_values("datetime")
            dates = p.datetime.dt.tz_localize(None)
            ax.plot(dates, p.relative_nav_q10_over_q5, color=COLORS[model], label=model, lw=1.2)
        ax.axhline(1, color="#667", lw=0.7, ls="--")
        ax.set_title(CHART[dataset], fontsize=10)
        ax.xaxis.set_major_locator(mdates.AutoDateLocator(minticks=3, maxticks=5))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))
        ax.tick_params(axis="x", labelrotation=65, labelsize=8)
        _axis(ax)
        ax.set_ylabel("Q10 NAV / Q5 NAV", fontsize=8)
    fig.legend(
        *axes.flat[0].get_legend_handles_labels(),
        ncol=5,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.03),
        frameon=False,
        fontsize=9,
    )
    fig.subplots_adjust(wspace=0.32, hspace=0.60, bottom=0.14, top=0.94)
    return _image(fig, figdir, "Q5_Q10逐期相对净值.png")


def _target_vs_realized(execution: pd.DataFrame, figdir: Path) -> str:
    fig, axes = plt.subplots(1, 2, figsize=(11.3, 4.3))
    for ax, n in zip(axes, (5, 10)):
        for model in MODELS:
            p = execution.loc[execution.model.eq(model)]
            ax.scatter(
                p[f"q{n}_mean_target_size"],
                p[f"q{n}_mean_realized_holdings"],
                color=COLORS[model],
                label=model,
                s=46,
                alpha=0.82,
            )
        limit = (
            max(
                execution[f"q{n}_mean_target_size"].max(),
                execution[f"q{n}_mean_realized_holdings"].max(),
            )
            * 1.08
        )
        ax.plot([0, limit], [0, limit], ls="--", color="#777", lw=0.8)
        ax.set(
            xlim=(0, limit),
            ylim=(0, limit),
            xlabel="Mean target assets",
            ylabel="Mean actual holdings",
            title=f"Q{n}: target and actual assets",
        )
        _axis(ax)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        ncol=5,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.03),
        frameon=False,
        fontsize=9,
    )
    fig.subplots_adjust(wspace=0.28, bottom=0.24, top=0.9)
    return _image(fig, figdir, "Q5_Q10目标与实际持仓.png")


def _scenario_heatmaps(cost: pd.DataFrame, capacity: pd.DataFrame, figdir: Path) -> str:
    higher_cost = cost.loc[cost.cost_multiplier.eq(2)]
    fig, axes = plt.subplots(2, 1, figsize=(11.6, 7.5))
    for ax, f, field, title in [
        (
            axes[0],
            higher_cost,
            "gap_change_from_normal_pp",
            "Change in Q10 − Q5 gap: 2× cost minus 1× cost (pp)",
        ),
        (
            axes[1],
            capacity,
            "q10_minus_q5_cap_effect_pp",
            "Difference in capacity effects: Q10 minus Q5 (pp)",
        ),
    ]:
        image = _matrix(ax, f, field, title)
        fig.colorbar(image, ax=ax, shrink=0.73, pad=0.015)
    fig.subplots_adjust(hspace=0.88, right=0.91, left=0.12, top=0.96, bottom=0.14)
    return _image(fig, figdir, "Q5_Q10成本容量差异.png")


def _pct(x):
    return "—" if pd.isna(x) else f"{100*x:+.1f}%"


def _number(x, decimals=2):
    return "—" if pd.isna(x) else f"{x:+.{decimals}f}"


def _table(frame: pd.DataFrame, columns: dict[str, str], formatters=None) -> str:
    v = frame[list(columns)].rename(columns=columns).copy()
    if "市场" in v.columns:
        v["市场"] = v["市场"].map(NAMES)
    for col, f in (formatters or {}).items():
        v[col] = v[col].map(f)
    return '<div class="scroll">' + v.to_html(index=False, escape=True, border=0) + "</div>"


def _report(
    out: Path,
    paired: pd.DataFrame,
    period_summary: pd.DataFrame,
    target: pd.DataFrame,
    execution: pd.DataFrame,
    cost: pd.DataFrame,
    capacity: pd.DataFrame,
    metadata: dict,
    periods: pd.DataFrame,
) -> None:
    figures = out / "figures"
    h1 = _difference_heatmaps(paired, figures)
    h2 = _relative_paths(periods, figures)
    h3 = _target_vs_realized(execution, figures)
    h4 = _scenario_heatmaps(cost, capacity, figures)
    work = paired.merge(period_summary, on=KEYS, validate="one_to_one")
    winner = int(work.return_q10_minus_q5_pp.gt(0).sum())
    better_sharpe = int(work.sharpe_q10_minus_q5.gt(0).sum())
    less_drawdown = int(work.drawdown_improvement_q10_pp.gt(0).sum())
    most_displaced = execution.loc[execution.max_outside_target_exposure_q10.idxmax()]
    cost2 = cost.loc[cost.cost_multiplier.eq(2)]
    large_cap = capacity.loc[capacity.q10_minus_q5_cap_effect_pp.abs().idxmax()]
    window = (
        paired.groupby("dataset", sort=False)
        .first()
        .reset_index()[["dataset", "test_start_q5", "test_end_q5"]]
    )
    window = window.merge(
        target.groupby("dataset", sort=False)
        .first()
        .reset_index()[["dataset", "signal_times", "q5_mean_target_size", "q10_mean_target_size"]],
        on="dataset",
        validate="one_to_one",
    )
    window["test_start_q5"] = pd.to_datetime(window.test_start_q5, utc=True).dt.strftime("%Y-%m-%d")
    window["test_end_q5"] = pd.to_datetime(window.test_end_q5, utc=True).dt.strftime("%Y-%m-%d")
    window_table = _table(
        window,
        {
            "dataset": "市场",
            "test_start_q5": "首次入场UTC",
            "test_end_q5": "最后退出UTC",
            "signal_times": "信号次数",
            "q5_mean_target_size": "Q5平均目标标的数",
            "q10_mean_target_size": "Q10平均目标标的数",
        },
        {"Q5平均目标标的数": lambda x: f"{x:.1f}", "Q10平均目标标的数": lambda x: f"{x:.1f}"},
    )
    main = _table(
        work,
        {
            "dataset": "市场",
            "model": "模型",
            "cumulative_return_q5": "Q5净累计收益",
            "cumulative_return_q10": "Q10净累计收益",
            "return_q10_minus_q5_pp": "Q10−Q5收益差(pp)",
            "sharpe_q10_minus_q5": "夏普差",
            "drawdown_improvement_q10_pp": "最大回撤改善(pp)",
            "annualized_turnover_q5": "Q5年化双向成交额/净值",
            "annualized_turnover_q10": "Q10年化双向成交额/净值",
        },
        {
            "Q5净累计收益": _pct,
            "Q10净累计收益": _pct,
            "Q10−Q5收益差(pp)": _number,
            "夏普差": _number,
            "最大回撤改善(pp)": _number,
            "Q5年化双向成交额/净值": lambda x: f"{x:.1f}",
            "Q10年化双向成交额/净值": lambda x: f"{x:.1f}",
        },
    )
    period_table = _table(
        work,
        {
            "dataset": "市场",
            "model": "模型",
            "relative_annualized_return": "Q10/Q5相对复合年化",
            "q10_period_outperformance": "Q10逐期超过Q5占比",
            "paired_active_ir": "逐期差值信息比率",
            "relative_max_drawdown": "相对净值最大回撤",
            "worst_period_spread_pp": "最差逐期收益差(pp)",
        },
        {
            "Q10/Q5相对复合年化": _pct,
            "Q10逐期超过Q5占比": _pct,
            "逐期差值信息比率": _number,
            "相对净值最大回撤": _pct,
            "最差逐期收益差(pp)": _number,
        },
    )
    execution_table = _table(
        execution,
        {
            "dataset": "市场",
            "model": "模型",
            "q5_mean_target_size": "Q5平均目标数",
            "q10_mean_target_size": "Q10平均目标数",
            "q5_mean_realized_holdings": "Q5平均实际持仓数",
            "q10_mean_realized_holdings": "Q10平均实际持仓数",
            "q5_p90_largest_weight": "Q5单标的最大权重P90",
            "q10_p90_largest_weight": "Q10单标的最大权重P90",
            "max_outside_target_exposure_q5": "Q5最大组外持仓权重",
            "max_outside_target_exposure_q10": "Q10最大组外持仓权重",
        },
        {
            x: lambda v: f"{v:.1f}"
            for x in ["Q5平均目标数", "Q10平均目标数", "Q5平均实际持仓数", "Q10平均实际持仓数"]
        }
        | {
            x: _pct
            for x in [
                "Q5单标的最大权重P90",
                "Q10单标的最大权重P90",
                "Q5最大组外持仓权重",
                "Q10最大组外持仓权重",
            ]
        },
    )
    cost_table = _table(
        cost2,
        {
            "dataset": "市场",
            "model": "模型",
            "base_gap_pp": "1×时Q10−Q5(pp)",
            "q10_minus_q5_pp": "2×时Q10−Q5(pp)",
            "gap_change_from_normal_pp": "成本翻倍后差值变化(pp)",
        },
        {"1×时Q10−Q5(pp)": _number, "2×时Q10−Q5(pp)": _number, "成本翻倍后差值变化(pp)": _number},
    )
    cap_table = _table(
        capacity,
        {
            "dataset": "市场",
            "model": "模型",
            "q5_cap_effect_pp": "Q5容量影响(pp)",
            "q10_cap_effect_pp": "Q10容量影响(pp)",
            "q10_minus_q5_cap_effect_pp": "Q10−Q5容量影响差(pp)",
            "q5_partial_fraction": "Q5部分成交占实际成交订单",
            "q10_partial_fraction": "Q10部分成交占实际成交订单",
        },
        {
            "Q5容量影响(pp)": _number,
            "Q10容量影响(pp)": _number,
            "Q10−Q5容量影响差(pp)": _number,
            "Q5部分成交占实际成交订单": _pct,
            "Q10部分成交占实际成交订单": _pct,
        },
    )
    model_summary = (
        paired.groupby("model", sort=False)
        .agg(
            paired_markets=("dataset", "count"),
            q10_higher_return=("return_q10_minus_q5_pp", lambda x: int(x.gt(0).sum())),
            q10_higher_sharpe=("sharpe_q10_minus_q5", lambda x: int(x.gt(0).sum())),
            q10_smaller_drawdown=("drawdown_improvement_q10_pp", lambda x: int(x.gt(0).sum())),
            median_return_gap_pp=("return_q10_minus_q5_pp", "median"),
        )
        .reset_index()
    )
    model_summary.to_csv(out / "Q5_Q10模型配对摘要.csv", index=False, encoding="utf-8-sig")
    summary_table = _table(
        model_summary,
        {
            "model": "模型",
            "paired_markets": "配对市场数",
            "q10_higher_return": "Q10累计收益更高的市场数",
            "q10_higher_sharpe": "Q10夏普更高的市场数",
            "q10_smaller_drawdown": "Q10回撤更小的市场数",
            "median_return_gap_pp": "累计收益差中位数(pp)",
        },
        {"累计收益差中位数(pp)": _number},
    )
    page = f"""<!doctype html><html lang="zh"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Q5 与 Q10 配对比较</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;background:#edf2f5;color:#213444;font:14px/1.68 -apple-system,BlinkMacSystemFont,"PingFang SC",Arial,sans-serif}}
main{{max-width:1260px;margin:26px auto 70px;background:white;padding:28px 34px;box-shadow:0 8px 28px #23394a18}}
h1{{font-size:27px;margin:4px 0}}h2{{font-size:20px;border-left:4px solid #2870ae;padding-left:12px;margin:32px 0 12px}}
p{{max-width:1080px}}.sub{{color:#5a6d7e}}.note{{background:#f1f7fb;padding:12px 15px;border-left:3px solid #5d93bd}}
.cards{{display:flex;gap:12px;flex-wrap:wrap;margin:18px 0}}.cards div{{flex:1;min-width:175px;background:#f4f8fb;padding:14px;border:1px solid #dde9f0}}
.cards b{{display:block;color:#20669c;font-size:25px}}.cards span{{color:#576d7b}}
.scroll{{overflow:auto;border:1px solid #dfe8ee;max-height:580px;margin:12px 0 18px}}
table{{border-collapse:collapse;width:100%;font-size:12px;white-space:nowrap}}
th,td{{border-bottom:1px solid #e9eff3;text-align:right;padding:7px 9px}}
th:first-child,td:first-child,th:nth-child(2),td:nth-child(2){{text-align:left}}
th{{background:#eaf3f8;position:sticky;top:0}}tbody tr:nth-child(even){{background:#f9fbfc}}
img{{display:block;width:100%;height:auto;margin:15px auto 23px;border:1px solid #e2ebf0;padding:5px}}
@media(max-width:700px){{main{{margin:0;padding:15px}}}}
</style></head><body><main>
<h1>Q5 与 Q10 · 同模型同市场配对比较</h1>
<p class="sub">基于本次五模型、六市场的共同 Test 输入和统一 Qlib 执行。这里只比较分组粒度带来的增量变化；各组完整净值、金融指标与预测能力详见 Q5/Q10 单独报告。</p>
<div class="cards">
<div><b>{len(paired)}</b><span>模型 × 市场配对</span></div>
<div><b>{winner}/{len(paired)}</b><span>Q10 样本期累计净收益较高</span></div>
<div><b>{better_sharpe}/{len(paired)}</b><span>Q10 夏普较高</span></div>
<div><b>{less_drawdown}/{len(paired)}</b><span>Q10 最大回撤较小</span></div>
</div>
<p class="note">先验可比性：同一市场的 Q5/Q10 预测输入文件指纹及共同测试面板一致；同成本 EW 基准的账户终值一致；Q10 目标标的在每个信号时点都属于 Q5 最高组。分组差异只描述本次样本期，不表示应按事后收益选用 Q5 或 Q10。</p>
{window_table}
<h2>1. 更窄的最高组是否改善收益风险？</h2>
<p>正的收益差与夏普差表示 Q10 较高；“最大回撤改善”为 Q10 最大回撤减 Q5 最大回撤，因此正值表示 Q10 跌幅较小。不同市场货币和测试窗口不合并成一个投资收益率。</p>
{main}{h1}
<h3>按模型汇总的配对市场数</h3>{summary_table}
<p>各模型的“市场数”和收益差中位数只描述六套异质数据的配对结果，不是跨币种、跨测试窗口汇成的实际可投资收益。</p>
<h2>2. 差异是否贯穿测试期？</h2>
<p>图为同日 Q10 净值除以 Q5 净值，基准线为 1；超过 1 表示从起点至该日 Q10 净值较高。它是两个独立 Qlib 账户的比值，不是新建的可直接交易的多空组合，也不能据图推断统计显著性。</p>
{h2}
{period_table}
<p>“逐期差值信息比率”按配对净收益差的均值和样本标准差、再以持有期频率年化；考虑到逐期相关与样本选择，当前不做显著性声明。</p>
<h2>3. 目标集中化与实际持仓</h2>
<p>目标上 Q10 约为候选池的前 10%，Q5 约为前 20%；包含关系为逐时点逐标的核验。图中虚线代表“平均实际持仓数等于平均目标数”。实际持仓可因容量受限、旧股票卖不掉而高于目标；清仓后的纯现金日不计入平均实际股票持仓数。</p>
{h3}{execution_table}
<p class="note">本次 Q10 最高组最大的组外旧持仓权重为 {_pct(most_displaced.max_outside_target_exposure_q10)}（{html.escape(NAMES[most_displaced.dataset])}／{html.escape(most_displaced.model)}）。因此收益差不能完全归因于“前 10% 比前 20% 的排序更准确”。</p>
<h2>4. 交易成本会改变 Q10 与 Q5 的差距吗？</h2>
<p>分别在 0×、1×、2× 固定成本下重新运行同一账户；表列出从 1× 升至 2× 时“Q10−Q5”收益差的变化。负值表示成本翻倍后 Q10 相对 Q5 更不利。双向成交额/净值包含买入与卖出，不能误称为单边换手率。</p>
{cost_table}
<h2>5. 容量限制会改变相对结论吗？</h2>
<p>“容量影响”是同组别在 10% 成交量限制下的累计收益减去无比例上限参考账户；两者均保持相同模型、市场、成本与零成交量不可成交规则。差中差为 Q10 容量影响减 Q5 容量影响，只描述执行情景，不能证明选股更有效。</p>
{h4}{cap_table}
<p class="note">本次容量影响差绝对值最大的是 {html.escape(NAMES[large_cap.dataset])}／{html.escape(large_cap.model)}：Q10−Q5 容量影响差为 {large_cap.q10_minus_q5_cap_effect_pp:+.1f} 个百分点。大幅差异应与部分成交和组外旧持仓一同解释。</p>
<h2>6. 报告使用与方法边界</h2>
<p>可先引用配对收益、夏普和回撤，再检查实际持仓、成本与容量是否支持同一方向的解释。某组净收益相对另一组较高，不意味着其超过同场景 EW；两组均没有自动获得“有效交易策略”的结论。</p>
<p>固定 1000 万本币初始资金、98% 目标股票仓位、正常成本及 10% 成交量上限；高频仅指输入 K 线，交易仍为按日开盘执行。未模拟开盘盘口深度、实际冲击及全部市场交易制度。期末残留股票按已知报价估值。实验比较的是本次固定参数和测试窗口，不是多个独立市场或训练轮次上的稳健性证明。</p>
<p class="sub">可复核输出：配对核心指标、逐期相对表现、分组包含关系、执行与集中度、成本取舍、容量取舍、模型配对摘要 CSV；figures/ 提供独立图片。HTML 内嵌图片，可单独分发；账户原始记录仍在 outputs/五分组/ 与 outputs/十分组/。</p>
</main></body></html>"""
    (out / "Q5_Q10综合比较报告.html").write_text(page, encoding="utf-8")
    metadata["pairs"] = len(paired)
    metadata["q10_higher_return_pairs"] = winner
    metadata["q10_higher_sharpe_pairs"] = better_sharpe
    metadata["q10_smaller_drawdown_pairs"] = less_drawdown
    (out / "comparison_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def analyze(q5: Path, q10: Path, out: Path) -> None:
    q5, q10, out = (Path(p).expanduser().resolve() for p in (q5, q10, out))
    if not q5.is_dir() or not q10.is_dir() or q5 == q10:
        raise ValueError("Provide two distinct complete Q5/Q10 output directories")
    q5_m, q10_m, q5_r, q10_r, (q5_nc, q10_nc, metadata) = _check_pair(q5, q10)
    target = _target_nested(q5, q10)
    accounts = _pair_accounts(q5_m, q10_m)
    periods, period_summary = _paired_periods(q5_r, q10_r, accounts)
    execution = target.merge(_realized_holding(q5, 5), on=KEYS, validate="one_to_one")
    execution = execution.merge(_realized_holding(q10, 10), on=KEYS, validate="one_to_one")
    execution = execution.merge(
        accounts[
            KEYS
            + [
                "max_outside_target_exposure_q5",
                "max_outside_target_exposure_q10",
                "terminal_stock_count_q5",
                "terminal_stock_count_q10",
                "partially_filled_orders_q5",
                "partially_filled_orders_q10",
                "annualized_turnover_q5",
                "annualized_turnover_q10",
            ]
        ],
        on=KEYS,
        validate="one_to_one",
    )
    cost = _cost_pair(q5_m, q10_m)
    capacity = _capacity_pair(q5_nc, q10_nc, accounts)
    out.mkdir(parents=True, exist_ok=True)
    core_fields = [
        "dataset",
        "model",
        "test_start_q5",
        "test_end_q5",
        "cumulative_return_q5",
        "cumulative_return_q10",
        "return_q10_minus_q5_pp",
        "annualized_return_q5",
        "annualized_return_q10",
        "annual_return_q10_minus_q5_pp",
        "sharpe_rf0_q5",
        "sharpe_rf0_q10",
        "sharpe_q10_minus_q5",
        "max_drawdown_q5",
        "max_drawdown_q10",
        "drawdown_improvement_q10_pp",
        "annualized_turnover_q5",
        "annualized_turnover_q10",
        "turnover_q10_minus_q5",
        "average_holdings_q5",
        "average_holdings_q10",
        "max_outside_target_exposure_q5",
        "max_outside_target_exposure_q10",
        "offtarget_q10_minus_q5_pp",
        "partially_filled_orders_q5",
        "partially_filled_orders_q10",
        "terminal_stock_count_q5",
        "terminal_stock_count_q10",
    ]
    for frame, name in [
        (accounts[core_fields], "Q5_Q10配对核心指标.csv"),
        (period_summary, "Q5_Q10逐期相对表现.csv"),
        (target, "Q5_Q10分组包含关系.csv"),
        (execution, "Q5_Q10执行与集中度.csv"),
        (cost, "Q5_Q10成本取舍.csv"),
        (capacity, "Q5_Q10容量取舍.csv"),
    ]:
        frame.to_csv(out / name, index=False, encoding="utf-8-sig")
    _report(out, accounts, period_summary, target, execution, cost, capacity, metadata, periods)
    print(
        "COMPLETE",
        out / "Q5_Q10综合比较报告.html",
        "pairs",
        len(accounts),
        "figures",
        len(list((out / "figures").glob("*.png"))),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parent = Path(__file__).resolve().parent / "outputs"
    parser.add_argument("--q5-results", type=Path, default=parent / "五分组")
    parser.add_argument("--q10-results", type=Path, default=parent / "十分组")
    parser.add_argument("--output", type=Path, default=parent / "Q5_Q10综合比较")
    args = parser.parse_args()
    analyze(args.q5_results, args.q10_results, args.output)
