"""Shared loader and sample builder for the six prepared parquet datasets."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
SPLITS = ("train", "valid", "test")
DATASETS = {
    "cn_daily": ("日频", "A股", "daily"),
    "us_daily": ("日频", "美股", "daily"),
    "crypto_daily": ("日频", "加密货币", "daily"),
    "cn_hourly": ("高频", "A股", "hourly"),
    "us_hourly": ("高频", "美股", "hourly"),
    "crypto_4h": ("高频", "加密货币", "crypto_4h"),
}
LOOKBACK = 64


def _default_data_root() -> Path:
    """Locate the directory holding the prepared 日频/ and 高频/ folders."""
    candidates = [ROOT]
    candidates.extend(parent / "data" for parent in ROOT.parents)
    candidates.append(Path.home() / "data")
    for candidate in candidates:
        if (candidate / "日频" / "A股" / "train.parquet").is_file():
            return candidate
    return ROOT


def _require_columns(frame: pd.DataFrame, columns: set[str], path: Path) -> None:
    missing = sorted(columns.difference(frame.columns))
    if missing:
        raise ValueError(f"{path} missing required columns: {', '.join(missing)}")


def _validate_splits(frame: pd.DataFrame, name: str) -> None:
    bounds = {}
    for split in SPLITS:
        values = frame.loc[frame.split.eq(split), "start"]
        if values.empty:
            raise ValueError(f"{name}: {split}.parquet has no usable rows")
        bounds[split] = (values.min(), values.max())
    if not (bounds["train"][1] < bounds["valid"][0]
            and bounds["valid"][1] < bounds["test"][0]):
        raise ValueError(f"{name}: train/valid/test files overlap or are not chronological: {bounds}")


def load_market(name: str, data_root: str | Path | None = None) -> pd.DataFrame:
    """Read split files as supplied; never redownload or repartition them.

    ``data_root`` points to the directory containing the 日频/ and 高频/ folders.
    If omitted, common project and home-directory data layouts are searched.
    """
    if name not in DATASETS:
        raise KeyError(f"Unknown dataset {name!r}; choose from {', '.join(DATASETS)}")
    root = Path(data_root).expanduser().resolve() if data_root else _default_data_root()
    frequency, market_name, kind = DATASETS[name]
    folder = root / frequency / market_name
    frames = []
    for split in SPLITS:
        path = folder / f"{split}.parquet"
        if not path.is_file():
            raise FileNotFoundError(f"Missing required dataset file: {path}")
        part = pd.read_parquet(path)
        part["split"] = split  # The split filename is the source of truth.
        frames.append(part)
    df = pd.concat(frames, ignore_index=True)
    _require_columns(df, {"instrument", "open", "volume"}, folder)
    df["instrument"] = df["instrument"].astype(str)
    df["open"] = pd.to_numeric(df["open"], errors="coerce")
    df["volume"] = pd.to_numeric(df["volume"], errors="coerce")

    if kind == "daily":
        _require_columns(df, {"session_date", "bar_open_utc", "bar_close_utc"}, folder)
        df["session"] = pd.to_datetime(df["session_date"], errors="raise").dt.normalize()
        df["start"] = pd.to_datetime(df["bar_open_utc"], utc=True, errors="raise")
        df["end"] = pd.to_datetime(df["bar_close_utc"], utc=True, errors="raise")
        if name == "cn_daily":
            _require_columns(df, {"adj_open"}, folder)
            df["price"] = pd.to_numeric(df["adj_open"], errors="coerce")
        else:
            df["price"] = df["open"]
        if "is_tradable" in df:
            # The prepared data uses a boolean column; do not interpret strings
            # such as "False" as True if a file was exported with object dtype.
            status = df["is_tradable"]
            if status.dtype == object:
                status = status.astype(str).str.strip().str.lower().map(
                    {"true": True, "1": True, "yes": True, "false": False, "0": False, "no": False}
                )
            df["is_tradable"] = status.fillna(False).astype(bool)
        else:
            df["is_tradable"] = df["volume"].gt(0)
    else:
        _require_columns(df, {"datetime"}, folder)
        raw_end = pd.to_datetime(df["datetime"], errors="raise")
        timezone = (
            "UTC" if kind == "crypto_4h"
            else "Asia/Shanghai" if name == "cn_hourly"
            else "America/New_York"
        )
        local_end = (
            raw_end.dt.tz_localize(timezone, ambiguous="raise", nonexistent="raise")
            if raw_end.dt.tz is None else raw_end.dt.tz_convert(timezone)
        )
        duration = pd.Timedelta(hours=4 if kind == "crypto_4h" else 1)
        local_start = local_end - duration
        # Crypto bars are grouped by the UTC date on which each 4-hour bar
        # begins. A bar ending at 00:00 belongs to the preceding UTC session.
        session_time = local_start if kind == "crypto_4h" else local_end
        df["session"] = session_time.dt.tz_localize(None).dt.normalize()
        if name == "us_hourly":
            # Last bars on regular and half trading days are 30 minutes long.
            shortened = local_end.dt.strftime("%H:%M").isin(["13:00", "16:00"])
            local_start = local_start + pd.to_timedelta(shortened.astype(int) * 30, unit="min")
        df["start"] = local_start.dt.tz_convert("UTC")
        df["end"] = local_end.dt.tz_convert("UTC")
        df["price"] = df["open"]
        df["is_tradable"] = df["volume"].gt(0)

    df = df.dropna(subset=["instrument", "start", "end", "price"])
    duplicated = df.duplicated(["instrument", "start"], keep=False)
    if duplicated.any():
        duplicate_splits = df.loc[duplicated].groupby(["instrument", "start"]).split.nunique()
        if duplicate_splits.gt(1).any():
            raise ValueError(f"{name}: instrument/time rows overlap across split files")
        df = df.drop_duplicates(["instrument", "start"], keep="first")
    df = df.sort_values(["instrument", "start"]).reset_index(drop=True)
    _validate_splits(df, name)
    return df


def windows(df: pd.DataFrame, name: str):
    """Build 64-step return contexts, future targets, and common sample labels."""
    daily = name.endswith("_daily")
    horizons = (1, 5) if daily else (1, 4)
    grid = df.drop_duplicates("start").sort_values("start")
    sessions, starts, ends = grid.session.to_numpy(), grid.start.to_numpy(), grid.end.to_numpy()
    splits = grid.split.to_numpy()
    first = np.flatnonzero(np.r_[True, sessions[1:] != sessions[:-1]])
    trades = (
        # Preserve the Chronos session-level trade signal at the penultimate
        # bar before the next session; enter/exit at consecutive session opens.
        {first[j + 1] - 2: (first[j + 1], first[j + 2]) for j in range(len(first) - 2)}
        if not daily else {}
    )
    rows, contexts, futures = [], [], []
    for instrument, observations in df.groupby("instrument"):
        asset = observations.set_index("start").reindex(grid.start)
        prices = asset.price.where(asset.price.gt(0)).to_numpy()
        log_price = np.log(prices)
        returns = np.r_[np.nan, np.diff(log_price)]
        tradable = asset.is_tradable.fillna(False).to_numpy(bool)
        valid_input = tradable & np.r_[False, tradable[:-1]]
        for i in range(LOOKBACK, len(grid)):
            past = slice(i - LOOKBACK + 1, i + 1)
            context = returns[past]
            if not (valid_input[past].all() and np.isfinite(context).all()):
                continue
            # Match the benchmark timing: equity daily enters at the next bar;
            # crypto daily and intraday enter at the second following bar.
            entry = i + 1 if daily and name != "crypto_daily" else i + 2
            tasks = [(str(h), entry, entry + h) for h in horizons]
            if daily:
                tasks.append(("trade", entry, entry + 1))
            elif i in trades:
                tasks.append(("trade", *trades[i]))
            targets = [
                (h, enter, exit_)
                for h, enter, exit_ in tasks
                if (exit_ < len(grid)
                    and splits[i] == splits[enter] == splits[exit_]
                    and ends[i] < starts[enter])
            ]
            if not targets:
                continue
            row_id = len(contexts)
            contexts.append(context)
            futures.append(returns[i + 1:max(exit_ for _, _, exit_ in targets) + 1])
            for horizon, enter, exit_ in targets:
                rows.append((row_id, instrument, splits[i], ends[i], starts[enter], starts[exit_],
                             horizon, enter - i, exit_ - i,
                             log_price[exit_] - log_price[enter]))
    columns = ["window", "instrument", "split", "signal_time", "entry_time", "exit_time",
               "horizon", "left", "right", "label"]
    sample = pd.DataFrame(rows, columns=columns).sort_values(
        ["signal_time", "instrument", "horizon"]
    )
    if not futures:
        raise ValueError(f"{name}: no valid forecast windows; check coverage and split lengths")
    width = max(map(len, futures))
    target = np.full((len(futures), width), np.nan, dtype="float32")
    for index, values in enumerate(futures):
        target[index, :len(values)] = values
    context = np.asarray(contexts, dtype="float32")
    recent = np.std(context[:, -20:], axis=1)
    signal = sample.drop_duplicates("window").assign(vol=lambda frame: recent[frame.window])
    regime = signal.groupby("signal_time").vol.median()
    train_times = signal.loc[signal.split.eq("train"), "signal_time"].unique()
    if len(train_times) == 0:
        raise ValueError(f"{name}: no training windows available to define volatility threshold")
    cutoff = regime.loc[train_times].quantile(0.8)
    sample["regime"] = np.where(sample.signal_time.map(regime) > cutoff, "high", "normal")
    return sample, context, target
