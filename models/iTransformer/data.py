"""Read the repository benchmark data and construct shared samples."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import pandas as pd


MODEL_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = MODEL_DIR.parents[1]
SAMPLES_RELATIVE = "models/iTransformer/.cache/samples"
DATASETS = {
    "cn_daily": ("daily", "cn"),
    "us_daily": ("daily", "us"),
    "crypto_daily": ("daily", "crypto"),
    "cn_hourly": ("intraday", "cn"),
    "us_hourly": ("intraday", "us"),
    "crypto_4h": ("intraday", "crypto"),
}
LOOKBACK = 64
SPLITS = ("train", "valid", "test")
FREQUENCY_FOLDERS = {"daily": "日频", "intraday": "高频"}
MARKET_FOLDERS = {"cn": "A股", "us": "美股", "crypto": "加密货币"}


def read_quotes(relative: str) -> pd.DataFrame:
    catalog = json.loads((MODEL_DIR / "catalog.json").read_text(encoding="utf-8"))["files"]
    raw = (PROJECT_ROOT / "data" / relative).read_bytes()
    if sha256(raw).hexdigest() != catalog[relative]["sha256"]:
        raise ValueError(f"Quote file does not match the data catalog: {relative}")
    return pd.read_parquet(BytesIO(raw))


def load_market(name: str, read_parquet=read_quotes) -> pd.DataFrame:
    """Load one standardized market-frequency dataset from this directory."""
    location, market = DATASETS[name]
    folder = f"{FREQUENCY_FOLDERS[location]}/{MARKET_FOLDERS[market]}"
    df = pd.concat([
        read_parquet(f"{folder}/{part}.parquet").assign(split=part)
        for part in SPLITS
    ], ignore_index=True)
    if location == "daily":
        df["session"] = pd.to_datetime(df.session_date)
        df["start"] = pd.to_datetime(df.bar_open_utc, utc=True)
        df["end"] = pd.to_datetime(df.bar_close_utc, utc=True)
        df["price"] = df.adj_open if name == "cn_daily" else df.open
        expected = np.select(
            [df.session.dt.year < 2024, df.session.dt.year == 2024],
            ["train", "valid"],
            default="test",
        )
        if not df["split"].eq(expected).all():
            raise ValueError(f"{name}: a daily file contains records outside its date split")
        df["is_tradable"] = df.is_tradable.eq(True)
    else:
        end = pd.to_datetime(df.datetime)
        if market == "crypto":
            start = end - pd.Timedelta(hours=4)
            df["session"] = start.dt.normalize()
            zone = "UTC"
        else:
            df["session"] = end.dt.normalize()
            start = end - pd.Timedelta(hours=1)
            if market == "us":
                shorter = end.dt.strftime("%H:%M").isin(["13:00", "16:00"])
                start = start + pd.to_timedelta(shorter.astype(int) * 30, unit="min")
            zone = "Asia/Shanghai" if market == "cn" else "America/New_York"
        df["start"] = start.dt.tz_localize(zone).dt.tz_convert("UTC")
        df["end"] = end.dt.tz_localize(zone).dt.tz_convert("UTC")
        df["price"] = df.open
        df["is_tradable"] = df.volume.gt(0)
    df["start"] = df.start.astype("datetime64[ns, UTC]")
    df["end"] = df.end.astype("datetime64[ns, UTC]")
    if df.duplicated(["instrument", "start"]).any():
        raise ValueError(f"{name}: duplicate instrument and bar start")
    return df.sort_values(["instrument", "start"])


def windows(df: pd.DataFrame, name: str):
    """Create chronological contexts and all shared forecasting/trading labels."""
    daily = name.endswith("_daily")
    horizons = (1, 5) if daily else (1, 4)
    grid = df.drop_duplicates("start").sort_values("start")
    sessions = grid.session.to_numpy()
    starts = grid.start.to_numpy()
    ends = grid.end.to_numpy()
    splits = grid.split.to_numpy()
    first = np.flatnonzero(np.r_[True, sessions[1:] != sessions[:-1]])
    trades = {first[j + 1] - 2: (first[j + 1], first[j + 2]) for j in range(len(first) - 2)} if not daily else {}
    rows, contexts, futures = [], [], []
    for instrument, observations in df.groupby("instrument"):
        asset = observations.set_index("start").reindex(grid.start)
        prices = asset.price.where(asset.price.gt(0)).to_numpy()
        log_price = np.log(prices)
        returns = np.r_[np.nan, np.diff(log_price)]
        tradable = asset.is_tradable.eq(True).to_numpy(bool)
        valid_input = tradable & np.r_[False, tradable[:-1]]
        for i in range(LOOKBACK, len(grid)):
            past = slice(i - LOOKBACK + 1, i + 1)
            context = returns[past]
            if not (valid_input[past].all() and np.isfinite(context).all()):
                continue
            entry = i + 1 if daily and name != "crypto_daily" else i + 2
            tasks = [(str(h), entry, entry + h) for h in horizons]
            if daily:
                tasks.append(("trade", entry, entry + 1))
            elif i in trades:
                tasks.append(("trade", *trades[i]))
            targets = [
                (horizon, enter, exit_)
                for horizon, enter, exit_ in tasks
                if exit_ < len(grid) and splits[i] == splits[exit_] and ends[i] < starts[enter]
            ]
            if not targets:
                continue
            row_id = len(contexts)
            contexts.append(context)
            futures.append(returns[i + 1 : max(exit_ for _, _, exit_ in targets) + 1])
            for horizon, enter, exit_ in targets:
                rows.append(
                    (
                        row_id,
                        instrument,
                        splits[i],
                        ends[i],
                        starts[enter],
                        starts[exit_],
                        horizon,
                        enter - i,
                        exit_ - i,
                        log_price[exit_] - log_price[enter],
                    )
                )
    columns = [
        "window",
        "instrument",
        "split",
        "signal_time",
        "entry_time",
        "exit_time",
        "horizon",
        "left",
        "right",
        "label",
    ]
    sample = pd.DataFrame(rows, columns=columns).sort_values(["signal_time", "instrument", "horizon"])
    width = max(map(len, futures))
    target = np.full((len(futures), width), np.nan, dtype="float32")
    for index, values in enumerate(futures):
        target[index, : len(values)] = values
    context = np.asarray(contexts, dtype="float32")
    recent = np.std(context[:, -20:], axis=1)
    signal = sample.drop_duplicates("window").assign(vol=lambda frame: recent[frame.window])
    regime = signal.groupby("signal_time").vol.median()
    cutoff = regime.loc[signal.loc[signal.split.eq("train"), "signal_time"].unique()].quantile(0.8)
    sample["regime"] = np.where(sample.signal_time.map(regime) > cutoff, "high", "normal")
    return sample, context, target
