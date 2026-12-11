"""Summarize only completed Chronos runs into metrics.csv and an offline HTML report."""

import argparse
from pathlib import Path
import json

import pandas as pd

from data import DATASETS, SPLITS
from evaluate import scores
from run import PARTITION_RULE, verify_predictions, write_json


def render(root):
    coverage, audit, metrics, strategies = [], [], [], []
    protocol = json.loads((root / "protocol.json").read_text(encoding="utf-8"))
    if protocol["split_protocol"] != PARTITION_RULE:
        raise ValueError("This report requires the current repository file partitions")
    prediction_rows = 0
    for dataset in DATASETS:
        folder = root / dataset
        if not (folder / "completed.json").is_file():
            raise FileNotFoundError(f"Missing completed run: {folder}")
        data_manifest = json.loads((folder / "data_manifest.json").read_text(encoding="utf-8"))
        if data_manifest["data_revision"] != protocol["data_revision"]:
            raise ValueError(f"{dataset}: inconsistent data revision")
        training = json.loads((folder / "training.json").read_text(encoding="utf-8"))
        if training["optimizer_split"] != "train" or training["selection_split"] != "valid":
            raise ValueError(f"{dataset}: missing train/valid separation")
        coverage.append(pd.read_csv(folder / "coverage.csv").assign(dataset=dataset))
        partition_audit = pd.read_csv(folder / "split_audit.csv").assign(dataset=dataset)
        if partition_audit.cross_split_targets.ne(0).any():
            raise ValueError(f"{dataset}: targets outside the source partition")
        audit.append(partition_audit)
        sample = pd.read_parquet(folder / "samples.parquet")
        for mode in ("ZS", "FT"):
            for split in SPLITS:
                predictions = pd.read_parquet(folder / f"predictions_{mode}_{split}.parquet")
                verify_predictions(predictions, sample.loc[sample.split.eq(split)], mode)
                prediction_rows += len(predictions)
                for horizon, group in predictions.groupby("horizon", sort=False):
                    key = {"dataset": dataset, "mode": mode, "split": split, "horizon": horizon}
                    metrics.append({**key, "regime": "all", **scores(group)})
                    if split == "test":
                        for regime, part in group.groupby("regime", sort=False):
                            metrics.append({**key, "regime": regime, **scores(part)})
            nav = pd.read_csv(folder / f"nav_{mode}.csv")
            for portfolio, part in nav.groupby("portfolio", sort=False):
                value = part.nav
                ret = value.pct_change().dropna()
                frequency = 365 if dataset.startswith("crypto") else 252
                std = ret.std()
                strategies.append({
                    "dataset": dataset, "mode": mode, "portfolio": portfolio, "periods": len(ret),
                    "period_return": value.iloc[-1] - 1,
                    "annual_return": value.iloc[-1] ** (frequency / max(1, len(ret))) - 1,
                    "sharpe": ret.mean() / std * frequency**0.5 if std > 0 else float("nan"),
                    "max_drawdown": (value / value.cummax() - 1).min(),
                    "mean_turnover": part.turnover.mean(),
                })
    metrics = pd.DataFrame(metrics)
    coverage = pd.concat(coverage, ignore_index=True)
    audit = pd.concat(audit, ignore_index=True)
    strategies = pd.DataFrame(strategies)
    metrics.to_csv(root / "metrics.csv", index=False)
    coverage.to_csv(root / "coverage_all.csv", index=False)
    audit.to_csv(root / "split_audit_all.csv", index=False)
    strategies.to_csv(root / "backtest_preview_metrics.csv", index=False)

    overview = metrics.loc[
        metrics["split"].eq("test") & metrics["regime"].eq("all") & metrics["horizon"].ne("trade")
    ]
    def table(frame):
        return frame.to_html(index=False, float_format=lambda value: f"{value:.6f}", na_rep="—")

    (root / "Chronos_正式结果.html").write_text(f"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><title>Chronos 六数据集结果</title>
<style>
body {{font:16px/1.6 system-ui,sans-serif;max-width:1160px;margin:36px auto;padding:0 20px;color:#1f2d38}}
table {{border-collapse:collapse;font-size:14px}} th,td {{padding:5px 9px;border-bottom:1px solid #dde5eb}}
th {{background:#eef4f6;text-align:left}} section {{overflow-x:auto}}
</style>
<h1>Chronos 六数据集结果</h1>
<p>使用 GitHub 提交 {protocol['data_revision'][:7]} 中的三个源文件分段。
高频按 2022 年、2023 年上半年、2023 年下半年至 2024 年末切分。
日频按 2020–2023、2024、2025 年切分。共核对 36 份预测文件和 {prediction_rows:,} 行分数。</p>
<h2>测试集预测指标</h2><section>{table(overview)}</section>
<p>完整 Train、Valid、Test 及高波动分组指标见 metrics.csv。FT 的 Train 是样本内评分。</p>
<h2>样本覆盖</h2><p>samples 为导出的预测行数，labels 为具有可观测真实收益的行数。</p>
<section>{table(coverage)}</section>
<h2>分段审计</h2><p>earlier_split_history 为复用较早已发生行情的窗口数，cross_split_targets 为跨段标签数。</p>
<section>{table(audit)}</section>
<h2>原 Chronos 开盘价模拟</h2><p>以下为单模型组合预览。正式 Qlib 分组回测须使用三组新预测的共同样本。</p>
<section>{table(strategies)}</section></html>""", encoding="utf-8")
    write_json(root / "run_complete.json", {
        "data_revision": protocol["data_revision"], "datasets_complete": len(DATASETS),
        "prediction_files": len(DATASETS) * len(SPLITS) * 2, "prediction_rows": prediction_rows,
        "cross_split_targets": int(audit.cross_split_targets.sum()),
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", required=True, type=Path)
    render(parser.parse_args().results)
