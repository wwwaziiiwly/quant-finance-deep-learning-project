"""Read the team project and verify its frozen benchmark samples."""

import hashlib
import io
import json
from dataclasses import dataclass
from zipfile import ZipFile

import numpy as np
import pandas as pd


DATASETS = ("cn_daily", "us_daily", "crypto_daily", "cn_hourly", "us_hourly", "crypto_4h")
LOOKBACK = 64
SPLITS = ("train", "valid", "test")
TIMES = ["signal_time", "entry_time", "exit_time"]
KEYS = ["instrument", "split", *TIMES, "horizon"]
SUPPORTED_HORIZONS = {
    name: {"1", "5" if name.endswith("_daily") else "4", "trade"} for name in DATASETS
}


def sha256(data):
    return hashlib.sha256(data).hexdigest()


class TeamData:
    def __init__(self, path, archive=None):
        self.path = path
        self.archive = archive
        if archive is not None:
            self.members = {item.filename for item in archive.infolist()
                            if not item.is_dir() and not item.filename.startswith("__MACOSX/")}
        self.catalog = json.loads(self.read("data/catalog.json"))["files"]
        self.data_logic_sha256 = sha256(self.read("data/data.py"))

    def read(self, relative, required=True):
        if self.archive is None:
            path = self.path / relative
            if not path.is_file() and relative.startswith("data/"):
                path = self.path / "data/processed" / relative.removeprefix("data/")
            if not path.is_file() and relative.startswith("Chronos/results/"):
                path = self.path / "models/Chronos/formal-results-gpu" / relative.removeprefix("Chronos/results/")
            if not path.is_file() and relative.split("/", 1)[0] in {"Chronos", "TimesNet", "iTransformer"}:
                path = self.path / "models" / relative
            if not required and not path.is_file():
                return None
            return path.read_bytes()
        matches = sorted(name for name in self.members if ("/" + name).endswith("/" + relative))
        if len(matches) == 1:
            return self.archive.read(matches[0])
        if not matches and not required:
            return None
        raise ValueError(f"Expected one archive entry for {relative}, found {len(matches)}")

    def raw(self, rel):
        data = self.read("data/" + rel)
        if sha256(data) != self.catalog[rel]["sha256"]:
            raise ValueError(f"Team data hash mismatch: {rel}")
        return data

    def frozen(self, model, dataset, filename, required=True):
        data = self.read(f"{model}/results/{dataset}/{filename}", required=required)
        if data is None:
            return None, None
        frame = pd.read_parquet(io.BytesIO(data))
        for col in TIMES:
            frame[col] = pd.to_datetime(frame[col], utc=True).astype("datetime64[ns, UTC]")
        return frame, sha256(data)


def quote_panel(team, name):
    market = name.split("_")[0]
    if name.endswith("_daily"):
        source = pd.read_csv(io.BytesIO(team.raw(f"daily/{market}.csv")), dtype={"instrument": str})
        session = pd.to_datetime(source["session_date"])
        start = pd.to_datetime(source["bar_open_utc"], utc=True)
        end = pd.to_datetime(source["bar_close_utc"], utc=True)
        field = "adj_open" if market == "cn" else "open"
        source["split"] = np.select([session.dt.year.lt(2024), session.dt.year.eq(2024)],
                                    ["train", "valid"], default="test")
        tradable = source["is_tradable"].eq(True)
    else:
        source = pd.concat([
            pd.read_parquet(io.BytesIO(team.raw(f"intraday/{market}/{part}.parquet")))
            .assign(split=part) for part in SPLITS
        ], ignore_index=True)
        closing = pd.to_datetime(source["datetime"])
        opening = closing - pd.Timedelta(hours=4 if market == "crypto" else 1)
        if market == "us":
            shortened_bar = closing.dt.strftime("%H:%M").isin(["13:00", "16:00"])
            opening += pd.to_timedelta(shortened_bar.astype(int) * 30, unit="m")
        zone = {"cn": "Asia/Shanghai", "us": "America/New_York", "crypto": "UTC"}[market]
        start = opening.dt.tz_localize(zone).dt.tz_convert("UTC")
        end = closing.dt.tz_localize(zone).dt.tz_convert("UTC")
        field = "open"
        tradable = source["volume"].gt(0)

    source = source.assign(start=start, end=end, price=source[field], tradable=tradable)
    if source.duplicated(["instrument", "start"]).any():
        raise ValueError(f"{name}: duplicate raw asset/opening key")
    grid = source[["start", "end", "split"]].drop_duplicates().sort_values("start").set_index("start")
    if not grid.index.is_unique or not grid.end.is_unique or not grid.end.is_monotonic_increasing:
        raise ValueError(f"{name}: ambiguous team trading timeline")
    if list(grid["split"].unique()) != list(SPLITS):
        raise ValueError(f"{name}: market splits must be chronological")
    prices = source.pivot(index="start", columns="instrument", values="price").reindex(grid.index)
    traded = source.pivot(index="start", columns="instrument", values="tradable").reindex(grid.index)
    log_prices = np.log(prices.where(prices.gt(0)))
    returns = log_prices.diff()
    clean = traded.eq(True) & traded.shift(1, fill_value=False).eq(True)
    return grid, log_prices, returns, clean, field


@dataclass
class AlignedMarket:
    name: str
    sample: pd.DataFrame
    dates: pd.DatetimeIndex
    instruments: list
    x: np.ndarray
    have_history: np.ndarray
    future: np.ndarray
    is_train: np.ndarray
    time_row: np.ndarray
    asset_col: np.ndarray
    audit: dict


def align_market(team, name):
    reference, chrono_hash = team.frozen("Chronos", name, "samples.parquet")
    other, timesnet_hash = team.frozen("TimesNet", name, "samples.parquet")
    pd.testing.assert_frame_equal(reference, other, check_exact=True)
    if reference.duplicated(KEYS).any() or set(reference.horizon) != SUPPORTED_HORIZONS[name]:
        raise ValueError(f"{name}: unexpected or duplicate benchmark keys")

    grid, log_price, returns, clean, field = quote_panel(team, name)
    dates = pd.DatetimeIndex(grid["end"])
    instruments = log_price.columns.to_list()
    time_row = dates.get_indexer(reference.signal_time)
    asset_col = log_price.columns.get_indexer(reference.instrument)
    left = reference.left.to_numpy(dtype=int)
    right = reference.right.to_numpy(dtype=int)
    entry = time_row + left
    end = time_row + right
    splits = grid["split"].to_numpy()
    if ((time_row < LOOKBACK) | (asset_col < 0) | (left < 1) | (right <= left)
            | (end >= len(grid))).any():
        raise ValueError(f"{name}: unknown sample keys or invalid forecast offsets")
    if (not grid.index[entry].equals(pd.DatetimeIndex(reference.entry_time))
            or not grid.index[end].equals(pd.DatetimeIndex(reference.exit_time))
            or not np.array_equal(splits[time_row], reference.split)
            or not np.array_equal(splits[time_row], splits[end])
            or np.any(dates[time_row] >= grid.index[entry])):
        raise ValueError(f"{name}: time matching or split boundary failed")
    values = log_price.to_numpy()
    recomputed = values[end, asset_col] - values[entry, asset_col]
    np.testing.assert_allclose(recomputed, reference.label.to_numpy(), atol=1e-12,
                               rtol=0, equal_nan=True)
    label_diff = float(np.nanmax(np.abs(recomputed - reference.label.to_numpy())))

    # A token is eligible using only the prices and tradability observed by its signal.
    observed = returns.where(clean).to_numpy()
    contexts = np.lib.stride_tricks.sliding_window_view(
        observed.T, LOOKBACK, axis=-1).transpose(1, 0, 2)
    x = np.full((len(grid), len(instruments), LOOKBACK), np.nan, dtype=np.float32)
    x[LOOKBACK - 1:] = contexts
    have_history = np.isfinite(x).all(axis=2)
    windows = reference[["window", "signal_time", "instrument"]].drop_duplicates()
    if not windows.window.is_unique or windows.duplicated(["signal_time", "instrument"]).any():
        raise ValueError(f"{name}: window ids are not unique per signal and asset")
    accepted = np.zeros_like(have_history)
    accepted[time_row, asset_col] = True
    # The published calendar decides which days have a valid horizon. On each such
    # date, eligibility of an asset must agree with its observed history only.
    expected = have_history & accepted.any(axis=1, keepdims=True)
    if not np.array_equal(accepted, expected):
        raise ValueError(f"{name}: sample coverage differs from history-only eligibility")

    # Use the same future path target as TimesNet. Each window's path ends exactly
    # at its last declared exit, so it cannot contain another split's prices.
    longest = np.zeros_like(have_history, dtype=int)
    np.maximum.at(longest, (time_row, asset_col), right)
    steps = np.arange(1, int(right.max()) + 1)
    future_indices = np.minimum(np.arange(len(grid))[:, None] + steps, len(grid) - 1)
    in_path = (steps[None, None, :] <= longest[..., None])
    future = returns.to_numpy()[future_indices].transpose(0, 2, 1)
    future = np.where(in_path, future, np.nan).astype(np.float32)
    is_train = splits == "train"
    audit = {"dataset": name, "aligned": True, "price_field": field,
             "raw_market_times": len(grid), "instruments": len(instruments),
             "samples": len(reference), "horizons": sorted(set(reference.horizon)),
             "rows_by_split": reference.split.value_counts().reindex(SPLITS).to_dict(),
             "chronos_sample_sha256": chrono_hash, "timesnet_sample_sha256": timesnet_hash,
             "team_data_logic_sha256": team.data_logic_sha256,
             "maximum_recomputed_label_difference": label_diff}
    return AlignedMarket(name, reference, dates, instruments, x, have_history,
                         future, is_train, time_row, asset_col, audit)
