"""Shared input and label construction for the six market-frequency panels."""

import os
from pathlib import Path

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

DATASETS = {
    "cn_daily": ("日频", "A股"),
    "us_daily": ("日频", "美股"),
    "crypto_daily": ("日频", "加密货币"),
    "cn_hourly": ("高频", "A股"),
    "us_hourly": ("高频", "美股"),
    "crypto_4h": ("高频", "加密货币"),
}
SPLITS = ("train", "valid", "test")
LOOKBACK = 64


def source_files(root, name):
    folder = Path(root).joinpath(*DATASETS[name])
    return {split: folder / f"{split}.parquet" for split in SPLITS}


def _read_files(root, name):
    return pd.concat(
        [pd.read_parquet(path).assign(split=split)
         for split, path in source_files(root, name).items()],
        ignore_index=True,
    )


def _bar_times(frame, name):
    if name.endswith("_daily"):
        frame["session"] = pd.to_datetime(frame.session_date)
        frame["start"] = pd.to_datetime(frame.bar_open_utc, utc=True)
        frame["end"] = pd.to_datetime(frame.bar_close_utc, utc=True)
        frame["price"] = frame.adj_open if name == "cn_daily" else frame.open
        return
    end = pd.to_datetime(frame.datetime)
    if name == "crypto_4h":
        zone = "UTC"
        start = end - pd.Timedelta(hours=4)
        frame["session"] = start.dt.normalize()
    else:
        zone = "Asia/Shanghai" if name == "cn_hourly" else "America/New_York"
        start = end - pd.Timedelta(hours=1)
        if name == "us_hourly":
            last_half_hour = end.dt.strftime("%H:%M").isin(("13:00", "16:00"))
            start = start + pd.to_timedelta(30 * last_half_hour.astype(int), unit="min")
        frame["session"] = end.dt.normalize()
    frame["start"] = start.dt.tz_localize(zone).dt.tz_convert("UTC")
    frame["end"] = end.dt.tz_localize(zone).dt.tz_convert("UTC")
    frame["price"] = frame.open
    frame["is_tradable"] = frame.volume.gt(0)


def load_market(name, root=None):
    """Normalize one market while retaining the split carried by each source file."""
    if root is None:
        root = os.environ.get("CHRONOS_DATA", Path(__file__).resolve().parent)
    frame = _read_files(root, name)
    _bar_times(frame, name)
    wanted = ("instrument", "session", "start", "end", "split", "price", "open",
              "close", "volume", "is_tradable")
    columns = list(wanted) + [col for col in ("is_st", "adjustflag") if col in frame]
    frame = frame.loc[:, columns]
    if frame[list(wanted[:5])].isna().any().any() or (frame.end <= frame.start).any():
        raise ValueError(f"{name}: missing identifiers/timestamps or invalid bar interval")
    if frame.duplicated(["instrument", "start"]).any():
        raise ValueError(f"{name}: duplicate (instrument, UTC bar open)")
    grid = frame[["start", "end", "session", "split"]].drop_duplicates().sort_values("start")
    if not grid.start.is_unique or not grid.end.is_unique or not grid.end.is_monotonic_increasing:
        raise ValueError(f"{name}: inconsistent or unordered market bar calendar")
    if tuple(grid.split.drop_duplicates()) != SPLITS:
        raise ValueError(f"{name}: source partitions are empty or out of chronological order")
    order = pd.Categorical(grid.split, categories=SPLITS, ordered=True).codes
    if np.any(order[1:] < order[:-1]) or grid.groupby("session").split.nunique().gt(1).any():
        raise ValueError(f"{name}: train, valid and test overlap on the market calendar")
    if (grid.end.iloc[:-1].to_numpy() > grid.start.iloc[1:].to_numpy()).any():
        raise ValueError(f"{name}: market bar intervals overlap")
    return frame.sort_values(["instrument", "start"], ignore_index=True)


def _task_grid(grid, name):
    daily = name.endswith("_daily")
    starts = pd.DatetimeIndex(grid.start).as_unit("ns").asi8
    ends = pd.DatetimeIndex(grid.end).as_unit("ns").asi8
    splits = grid.split.to_numpy()
    index = np.arange(len(grid))
    entry = index + (1 if daily and name != "crypto_daily" else 2)
    long = 5 if daily else 4
    tasks = [("1", index, entry, entry + 1), (str(long), index, entry, entry + long)]
    if daily:
        tasks.append(("trade", index, entry, entry + 1))
    else:
        sessions = grid.session.to_numpy()
        first = np.flatnonzero(np.r_[True, sessions[1:] != sessions[:-1]])
        # Preserve the prior signal at the penultimate bar of the session.
        tasks.append(("trade", first[1:-1] - 2, first[1:-1], first[2:]))
    output = {}
    for horizon, signal, enter, exit_ in tasks:
        bounded = (signal >= LOOKBACK) & (exit_ < len(grid))
        signal, enter, exit_ = signal[bounded], enter[bounded], exit_[bounded]
        same_split = (splits[signal] == splits[enter]) & (splits[enter] == splits[exit_])
        same_split &= ends[signal] < starts[enter]
        output[horizon] = signal[same_split], enter[same_split], exit_[same_split]
    return output, starts, ends


def windows(frame, name):
    """Build the prior sample keys, masks and chronological return sequences."""
    grid = frame.drop_duplicates("start").sort_values("start")
    tasks, starts, ends = _task_grid(grid, name)
    splits = grid.split.to_numpy()
    rightmost = np.zeros(len(grid), dtype=int)
    for signal, _, exit_ in tasks.values():
        rightmost[signal] = np.maximum(rightmost[signal], exit_ - signal)
    width = rightmost.max()
    if width == 0:
        raise ValueError(f"{name}: the calendar contains no in-partition forecast targets")

    parts, contexts, futures = [], [], []
    offset = 0
    for instrument, observations in frame.groupby("instrument", sort=True):
        asset = observations.set_index("start").reindex(grid.start)
        prices = asset.price.to_numpy(dtype=float, na_value=np.nan)
        log_price = np.log(np.where(np.isfinite(prices) & (prices > 0), prices, np.nan))
        returns = np.r_[np.nan, np.diff(log_price)]
        tradable = asset.is_tradable.eq(True).to_numpy(dtype=bool, na_value=False)
        usable = np.isfinite(returns) & tradable & np.r_[False, tradable[:-1]]
        good = np.r_[np.zeros(LOOKBACK - 1, dtype=bool),
                     sliding_window_view(usable, LOOKBACK).all(axis=1)]
        signals = np.flatnonzero(good & (rightmost > 0))
        if not signals.size:
            continue
        index_to_window = np.full(len(grid), -1, dtype=int)
        index_to_window[signals] = np.arange(offset, offset + signals.size)
        offset += signals.size
        contexts.append(sliding_window_view(returns, LOOKBACK)[signals - LOOKBACK + 1].astype("float32"))
        steps = np.arange(1, width + 1)
        indices = np.minimum(signals[:, None] + steps, len(returns) - 1)
        future = np.where(steps <= rightmost[signals, None], returns[indices], np.nan)
        futures.append(future.astype("float32"))

        for horizon, (signal, enter, exit_) in tasks.items():
            keep = good[signal]
            signal, enter, exit_ = signal[keep], enter[keep], exit_[keep]
            if not signal.size:
                continue
            parts.append(pd.DataFrame({
                "window": index_to_window[signal],
                "instrument": instrument,
                "split": splits[signal],
                "signal_time": pd.to_datetime(ends[signal], utc=True),
                "entry_time": pd.to_datetime(starts[enter], utc=True),
                "exit_time": pd.to_datetime(starts[exit_], utc=True),
                "horizon": horizon,
                "left": enter - signal,
                "right": exit_ - signal,
                "label": log_price[exit_] - log_price[enter],
            }))
    if not parts:
        raise ValueError(f"{name}: no complete 64-return contexts")
    sample = pd.concat(parts, ignore_index=True).sort_values(
        ["signal_time", "instrument", "horizon"], ignore_index=True
    )
    context = np.concatenate(contexts)
    target = np.concatenate(futures)
    # Keep the original target width when the longest task has no eligible asset.
    target = target[:, :sample.right.max()].copy()
    recent = np.std(context[:, -20:], axis=1)
    signal = sample.drop_duplicates("window").assign(vol=lambda rows: recent[rows.window])
    regime = signal.groupby("signal_time").vol.median()
    train_regime = signal.loc[signal.split.eq("train")].groupby("signal_time").vol.median()
    cutoff = train_regime.quantile(0.8)
    if not np.isfinite(cutoff):
        raise ValueError(f"{name}: no training signals to estimate the volatility threshold")
    sample["regime"] = np.where(sample.signal_time.map(regime) > cutoff, "high", "normal")
    return sample, context, target
