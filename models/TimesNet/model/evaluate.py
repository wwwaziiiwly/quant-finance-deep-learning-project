"""Prediction metrics shared by the TimesNet benchmark reports."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _correlations(rows: pd.DataFrame, rank: bool) -> pd.Series:
    def one(group: pd.DataFrame) -> float:
        pair = group[["score", "label"]].dropna()
        if len(pair) < 3 or pair.score.nunique() < 2 or pair.label.nunique() < 2:
            return np.nan
        method = "spearman" if rank else "pearson"
        return float(pair.score.corr(pair.label, method=method))

    # Select only the metric columns so this also works on pandas 2.0/2.1,
    # where GroupBy.apply does not yet accept include_groups.
    return rows.groupby("signal_time", sort=False)[["score", "label"]].apply(one)


def scores(predictions: pd.DataFrame) -> dict[str, float | int]:
    """Compute the shared primary metrics plus diagnostic statistics."""

    rows = predictions.dropna(subset=["label", "score"])
    if rows.empty:
        return {
            "mae": np.nan,
            "mse": np.nan,
            "rmse": np.nan,
            "ic": np.nan,
            "rank_ic": np.nan,
            "icir": np.nan,
            "rank_icir": np.nan,
            "rank_ic_positive_rate": np.nan,
            "ic_periods": 0,
            "rank_ic_periods": 0,
            "n": 0,
        }
    error = rows.score - rows.label
    ic = _correlations(rows, rank=False).dropna()
    rank_ic = _correlations(rows, rank=True).dropna()

    def ratio(values: pd.Series) -> float:
        deviation = values.std(ddof=1)
        return float(values.mean() / deviation) if len(values) > 1 and deviation > 0 else np.nan

    return {
        "mae": float(error.abs().mean()),
        "mse": float(error.pow(2).mean()),
        "rmse": float(np.sqrt(error.pow(2).mean())),
        "ic": float(ic.mean()) if len(ic) else np.nan,
        "rank_ic": float(rank_ic.mean()) if len(rank_ic) else np.nan,
        "icir": ratio(ic),
        "rank_icir": ratio(rank_ic),
        "rank_ic_positive_rate": float((rank_ic > 0).mean()) if len(rank_ic) else np.nan,
        "ic_periods": int(ic.count()),
        "rank_ic_periods": int(rank_ic.count()),
        "n": int(len(rows)),
    }


def evaluate_predictions(predictions: pd.DataFrame) -> pd.DataFrame:
    """Return overall and normal/high-volatility metrics for every split and horizon."""

    records = []
    keys = ["split", "horizon"]
    for (split, horizon), group in predictions.groupby(keys, sort=False):
        eligible = int(group.label.notna().sum())
        predicted = int(group.loc[group.label.notna(), "score"].notna().sum())
        records.append(
            {
                "split": split,
                "regime": "all",
                "horizon": horizon,
                "eligible": eligible,
                "predicted": predicted,
                "coverage": predicted / eligible if eligible else np.nan,
                **scores(group),
            }
        )
        if split == "test" and "regime" in group:
            for regime, part in group.groupby("regime", sort=False):
                eligible = int(part.label.notna().sum())
                predicted = int(part.loc[part.label.notna(), "score"].notna().sum())
                records.append(
                    {
                        "split": split,
                        "regime": regime,
                        "horizon": horizon,
                        "eligible": eligible,
                        "predicted": predicted,
                        "coverage": predicted / eligible if eligible else np.nan,
                        **scores(part),
                    }
                )
    return pd.DataFrame(records)
