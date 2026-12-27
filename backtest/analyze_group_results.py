"""Audit completed Q5/Q10 accounts and build comparable financial reports."""

from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from prediction_panel import DATASETS, MODEL_SPECS
from report_detail import render_report


def analyze(results: Path, output: Path, n_groups: int) -> None:
    result = Path(results).expanduser().resolve()
    out = Path(output).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    ms = []
    rs = []
    coverage = []
    fp = []
    capacity = []
    for dataset in DATASETS:
        base = result / dataset
        if not (base / "audit/run_environment.json").is_file():
            raise FileNotFoundError(dataset + " unfinished")
        main_settings = json.loads(
            (base / "audit/run_environment.json").read_text(encoding="utf-8")
        )
        if (
            main_settings.get("groups") != n_groups
            or main_settings.get("volume_constraints") != 0.1
            or main_settings.get("risk_degree") != 0.98
        ):
            raise ValueError(
                f"{dataset}: capped account settings differ from the shared specification"
            )
        m = pd.read_csv(base / "portfolio_metrics_all.csv")
        assert len(m) == 3 + (n_groups + 2) * len(MODEL_SPECS)
        ms.append(m)
        rs.append(pd.read_csv(base / "period_returns_all.csv"))
        coverage.append(pd.read_csv(base / "input_audit.csv"))
        source_fp = pd.read_csv(base / "audit/input_fingerprints.csv")
        fp.append(source_fp)
        reference_root = result.parent / "无容量约束对照" / dataset
        reference = reference_root / "portfolio_metrics_all.csv"
        if not reference.is_file():
            raise FileNotFoundError("Missing capacity reference: " + str(reference))
        reference_environment = reference_root / "audit/run_environment.json"
        if not reference_environment.is_file():
            raise ValueError(f"{dataset}: uncapped reference has not completed")
        settings = json.loads(reference_environment.read_text(encoding="utf-8"))
        if (
            settings.get("nonzero_observed_volume_required") is not True
            or settings.get("volume_constraints") is not None
            or settings.get("groups") != n_groups
            or settings.get("risk_degree") != main_settings["risk_degree"]
            or settings.get("cost_multipliers") != main_settings["cost_multipliers"]
        ):
            raise ValueError(
                f"{dataset}: uncapped reference has different or outdated execution settings"
            )
        reference_fp = pd.read_csv(reference_root / "audit/input_fingerprints.csv")
        columns = ["model", "dataset", "sha256"]
        if (
            not source_fp[columns]
            .sort_values(columns)
            .reset_index(drop=True)
            .equals(reference_fp[columns].sort_values(columns).reset_index(drop=True))
        ):
            raise ValueError(f"{dataset}: capped and uncapped predictions differ")
        frame = pd.read_csv(reference)
        if len(frame) != 3 * (1 + len(MODEL_SPECS)):
            raise ValueError(f"{dataset}: uncapped account count is incomplete")
        capacity.append(frame)
    metrics = pd.concat(ms, ignore_index=True)
    returns = pd.concat(rs, ignore_index=True)
    audit = pd.concat(coverage, ignore_index=True)
    fingerprints = pd.concat(fp, ignore_index=True)
    assert len(fingerprints) == len(DATASETS) * len(MODEL_SPECS)
    assert metrics.minimum_cash.ge(-0.01).all()
    assert metrics.account_nav_reconciled.all() and metrics.cost_reconciled.all()
    assert metrics.max_reference_bar_participation.le(0.100001).all()
    assert metrics.max_lagged_volume_participation.le(0.100001).all()
    assert metrics.period_return_product_reconciled.all()
    no_cap = pd.concat(capacity, ignore_index=True)
    if (
        not no_cap.minimum_cash.ge(-0.01).all()
        or not no_cap.account_nav_reconciled.all()
        or not no_cap.cost_reconciled.all()
        or not no_cap.period_return_product_reconciled.all()
    ):
        raise ValueError("Uncapped accounts failed cash or accounting checks")
    metrics.to_csv(out / "全部账户指标.csv", index=False, encoding="utf-8-sig")
    audit.to_csv(out / "共同样本覆盖.csv", index=False, encoding="utf-8-sig")
    fingerprints.to_csv(out / "预测输入指纹.csv", index=False, encoding="utf-8-sig")
    primary = metrics.loc[
        metrics.cost_multiplier.eq(1) & (metrics.group.eq(n_groups) | metrics.model.eq("EW"))
    ].copy()
    base = primary.loc[
        primary.model.eq("EW"),
        ["dataset", "cumulative_return", "annualized_return", "sharpe_rf0", "final_account"],
    ].rename(
        columns={
            c: "benchmark_" + c
            for c in ["cumulative_return", "annualized_return", "sharpe_rf0", "final_account"]
        }
    )
    primary = primary.merge(base, on="dataset", validate="many_to_one")
    primary["relative_annual_return"] = (
        primary.final_account / primary.benchmark_final_account
    ) ** (365.25 / primary.elapsed_days) - 1
    primary["trade_status"] = np.where(
        primary.executed_orders.gt(0), "有成交", "无成交；交易价值不评价"
    )
    primary["terminal_fraction"] = primary.terminal_stock_value / primary.final_account
    primary["cash_only_terminal_stress_return"] = (
        primary.final_account - primary.terminal_stock_value
    ) / primary.initial_account - 1
    stress = metrics.loc[
        metrics.group.eq(n_groups) | metrics.model.eq("EW"),
        ["dataset", "model", "group", "cost_multiplier", "cumulative_return", "sharpe_rf0"],
    ]
    for factor, title in [(0, "zero_cost"), (2, "double_cost")]:
        part = (
            stress.loc[stress.cost_multiplier.eq(factor)]
            .drop(columns="cost_multiplier")
            .rename(
                columns={"cumulative_return": title + "_return", "sharpe_rf0": title + "_sharpe"}
            )
        )
        primary = primary.merge(part, on=["dataset", "model", "group"], validate="one_to_one")
    primary.to_csv(out / f"Q{n_groups}金融指标完整对比.csv", index=False, encoding="utf-8-sig")
    stress.to_csv(out / f"Q{n_groups}成本敏感性.csv", index=False, encoding="utf-8-sig")
    base = metrics.loc[
        metrics.group.eq(n_groups) | metrics.model.eq("EW"),
        [
            "dataset",
            "model",
            "group",
            "cost_multiplier",
            "cumulative_return",
            "sharpe_rf0",
            "average_turnover",
            "terminal_stock_count",
        ],
    ]
    cap_table = base.merge(
        no_cap[
            [
                "dataset",
                "model",
                "group",
                "cost_multiplier",
                "cumulative_return",
                "sharpe_rf0",
                "average_turnover",
                "terminal_stock_count",
            ]
        ],
        on=["dataset", "model", "group", "cost_multiplier"],
        suffixes=("_10pct_cap", "_no_cap"),
        validate="one_to_one",
    )
    cap_table.to_csv(out / f"Q{n_groups}容量敏感性.csv", index=False, encoding="utf-8-sig")
    layers = metrics.loc[metrics.cost_multiplier.eq(1) & metrics.model.ne("EW")]
    layers.to_csv(out / f"Q1-Q{n_groups}分组指标.csv", index=False, encoding="utf-8-sig")
    ranks = primary.loc[primary.model.ne("EW")].copy()
    for field, ascending in [
        ("cumulative_return", False),
        ("sharpe_rf0", False),
        ("max_drawdown", False),
        ("average_turnover", True),
    ]:
        values = ranks[field].where(ranks.executed_orders.gt(0))
        ranks[field + "_rank"] = (
            values.groupby(ranks.dataset).rank(ascending=ascending, method="min").astype("Int64")
        )
    ranks.to_csv(out / f"Q{n_groups}模型排名.csv", index=False, encoding="utf-8-sig")
    layer_rows = []
    for (dataset, model), part in layers.groupby(["dataset", "model"]):
        part = part.sort_values("group")
        layer_rows.append(
            {
                "dataset": dataset,
                "model": model,
                "groups": n_groups,
                "top_minus_bottom_cumulative_return": part.cumulative_return.iloc[-1]
                - part.cumulative_return.iloc[0],
                "group_return_spearman": part.group.corr(part.cumulative_return, method="spearman"),
                "top_average_holdings": part.average_holdings.iloc[-1],
                "top_annualized_turnover": part.annualized_turnover.iloc[-1],
            }
        )
    monotonicity = pd.DataFrame(layer_rows)
    monotonicity.to_csv(out / f"Q{n_groups}分层与持仓.csv", index=False, encoding="utf-8-sig")
    render_report(
        result, out, n_groups, metrics, returns, primary, cap_table, layers, monotonicity, audit
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--groups", type=int, choices=[5, 10], required=True)
    a = p.parse_args()
    analyze(a.results, a.output, a.groups)
