"""Join new team trade scores on the shared test keys and reconcile execution prices."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from data import DATASETS

KEYS = ["dataset", "signal_time", "entry_time", "exit_time", "instrument"]


def read_trade(path, dataset):
    data = pd.read_parquet(path)
    data = data.loc[data.horizon.astype(str).eq("trade")].copy()
    if "split" in data and not data.split.eq("test").all():
        raise ValueError(f"{path}: mixed train/valid/test rows")
    if "dataset" in data and not data.dataset.eq(dataset).all():
        raise ValueError(f"{path}: mixed datasets")
    data["dataset"] = dataset
    for column in KEYS[1:4]:
        data[column] = pd.to_datetime(data[column], utc=True).dt.as_unit("ns")
    if data[KEYS].isna().any().any() or data.duplicated(KEYS).any():
        raise ValueError(f"{path}: null or duplicate trade key")
    return data[KEYS + ["label", "score"]]


def reconcile_quotes(panel, path):
    quote = pd.read_parquet(path, columns=["start", "instrument", "price"])
    quote["start"] = pd.to_datetime(quote.start, utc=True).dt.as_unit("ns")
    price = quote.set_index(["instrument", "start"]).price
    entry = price.reindex(pd.MultiIndex.from_frame(panel[["instrument", "entry_time"]]))
    exit_ = price.reindex(pd.MultiIndex.from_frame(panel[["instrument", "exit_time"]]))
    if not (entry.gt(0).all() and exit_.gt(0).all()):
        raise ValueError(f"{path}: absent or invalid execution open")
    if not np.allclose(np.log(exit_.to_numpy()) - np.log(entry.to_numpy()), panel.label, atol=2e-6, rtol=0):
        raise ValueError(f"{path}: execution prices do not reproduce the shared labels")


def build(root, peers, out, mode):
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Use an empty handoff directory: {out}")
    panels, audits = [], []
    for dataset in DATASETS:
        folder = root / dataset
        predictions = read_trade(folder / f"predictions_{mode}_test.parquet", dataset)
        common = predictions.loc[np.isfinite(predictions.label)].rename(columns={"score": "score_Chronos"})
        if common.empty or not np.isfinite(common.score_Chronos).all():
            raise ValueError(f"{dataset}: empty or non-finite Chronos scores on trade inputs")
        reference = predictions[KEYS + ["label"]].rename(columns={"label": "reference"})
        audit = {"dataset": dataset, "chronos_eligible": len(common)}
        for label, directory, filename in peers:
            path = directory / dataset / filename
            peer = read_trade(path, dataset)
            checked = peer.merge(reference, on=KEYS, how="left", indicator=True, validate="one_to_one")
            if checked._merge.ne("both").any():
                raise ValueError(f"{path}: foreign sample keys. Check updated data and split protocol.")
            if not np.allclose(checked.label, checked.reference, equal_nan=True, atol=2e-6, rtol=0):
                raise ValueError(f"{path}: labels differ from the shared sample")
            peer = checked.loc[np.isfinite(checked.reference), KEYS + ["score"]]
            if not np.isfinite(peer.score).all():
                raise ValueError(f"{path}: non-finite score on a realized trade")
            audit[f"eligible_{label}"] = len(peer)
            common = common.merge(peer.rename(columns={"score": f"score_{label}"}), on=KEYS,
                                  how="inner", validate="one_to_one")
        if common.empty:
            raise ValueError(f"{dataset}: no common trade rows")
        reconcile_quotes(common, folder / "test_quotes.parquet")
        panels.append(common)
        audits.append({**audit, "common_rows": len(common), "trade_signals": common.signal_time.nunique(),
                       "min_assets": common.groupby("signal_time").instrument.nunique().min()})
    out.mkdir(parents=True, exist_ok=True)
    pd.concat(panels, ignore_index=True).to_parquet(out / "common_test_panel.parquet", index=False)
    pd.DataFrame(audits).to_csv(out / "input_audit.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--chronos", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", default="FT", choices=("FT", "ZS"))
    parser.add_argument("--peer", action="append", nargs=3, metavar=("MODEL", "DIR", "FILE"), required=True)
    args = parser.parse_args()
    names = [item[0] for item in args.peer]
    if len(set(names)) != len(names) or "Chronos" in names:
        parser.error("Use distinct peer model names")
    build(args.chronos, [(name, Path(directory), filename) for name, directory, filename in args.peer],
          args.output, args.mode)
