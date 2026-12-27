"""Frozen five-model common-panel validation; no forecasting or training."""

from pathlib import Path

from typing import Iterable

import numpy as np

import pandas as pd

from refreshed_inputs import DATASETS, MODEL_SPECS

KEYS = ["dataset", "signal_time", "entry_time", "exit_time", "instrument"]

REQUIRED = {"instrument", "signal_time", "entry_time", "exit_time", "horizon", "label", "score"}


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
    invalid = np.isinf(frame["label"]) | ~np.isfinite(frame["score"])
    if invalid.any():
        raise ValueError(
            f"{model}/{dataset} 有 {int(invalid.sum())} 条非有限 label 或 score；不能静默删除后回测。"
        )
    if frame.duplicated(KEYS).any():
        raise ValueError(f"{model}/{dataset} 的交易键不唯一。")
    return frame[KEYS + ["label", "score"]].copy()


def load_common_panel(
    project_root: Path, datasets: Iterable[str] = DATASETS
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """以五种预测共同覆盖的键构造面板，避免覆盖率差异带来不公平比较。"""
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
                check = merged.merge(
                    part[KEYS + ["label"]], on=KEYS, how="inner", suffixes=("", "_other")
                )
                if not np.allclose(check["label"], check["label_other"], equal_nan=True):
                    raise ValueError(f"{dataset} 的 {model} 标签与其他模型不一致。")
                merged = merged.merge(score_part, on=KEYS, how="inner", validate="one_to_one")

        assert merged is not None
        if merged.empty:
            raise ValueError(f"{dataset} 没有五种预测共同覆盖的交易记录。")
        schedule = (
            merged[["signal_time", "entry_time", "exit_time"]]
            .drop_duplicates()
            .sort_values("entry_time")
        )
        if (schedule["exit_time"] <= schedule["entry_time"]).any():
            raise ValueError(f"{dataset} 存在退出时点不晚于入场时点的交易记录。")
        next_entry = schedule["entry_time"].shift(-1)
        overlaps = int((next_entry < schedule["exit_time"]).sum())
        if overlaps:
            raise ValueError(
                f"{dataset} 存在 {overlaps} 个持有期重叠；当前引擎只适用于非重叠 trade 标签。"
            )
        gaps = int((next_entry > schedule["exit_time"]).sum())
        panels.append(merged)
        audits.append(
            {
                "dataset": dataset,
                **{f"raw_{m}_rows": raw_sizes[m] for m in MODEL_SPECS},
                "common_rows": len(merged),
                "signal_times": merged["signal_time"].nunique(),
                "instruments": merged["instrument"].nunique(),
                "min_cross_section": int(
                    merged.groupby("signal_time")["instrument"].nunique().min()
                ),
                "max_cross_section": int(
                    merged.groupby("signal_time")["instrument"].nunique().max()
                ),
                "overlapping_holds": overlaps,
                "gaps_between_holds": gaps,
            }
        )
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
