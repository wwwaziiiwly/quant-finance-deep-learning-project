"""Read frozen expanded predictions and make honest, volume-aware Qlib quotes."""

from pathlib import Path
import importlib.util
from types import SimpleNamespace
import numpy as np
import pandas as pd

from project_paths import DATASETS as DATASETS, MODEL_SPECS as MODEL_SPECS, DATA_LOADER


def import_data(root):
    path = Path(root) / DATA_LOADER
    if not path.is_file():
        raise FileNotFoundError(f"Missing market-data loader: {path}")
    spec = importlib.util.spec_from_file_location("frozen_chronos_data", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return SimpleNamespace(
        load_market=lambda name: module.load_market(name, root=Path(root) / "data")
    )


def utc_day(values):
    v = pd.to_datetime(values, utc=True)
    return (
        v.dt.tz_localize(None).dt.normalize()
        if isinstance(v, pd.Series)
        else v.tz_localize(None).normalize()
    )


def prepare_quotes(root, dataset, panel, provider):
    market = import_data(root).load_market(dataset)
    schedule = (
        panel[["signal_time", "entry_time", "exit_time"]]
        .drop_duplicates()
        .sort_values("entry_time")
        .copy()
    )
    for a, b in [
        ("signal_time", "signal_date"),
        ("entry_time", "entry_date"),
        ("exit_time", "exit_date"),
    ]:
        schedule[b] = utc_day(schedule[a])
    if schedule.entry_date.duplicated().any():
        raise ValueError("More than one daily execution schedule")
    market["date"] = utc_day(market.start)
    final = schedule.exit_date.max()
    initial = schedule.signal_date.min()
    dates = sorted(
        set(market.loc[market.date.between(initial, final), "date"])
        | {final + pd.Timedelta(days=1)}
    )
    calendar = pd.DatetimeIndex(dates)
    names = sorted(panel.instrument.unique())
    codes = {n: f"s{i:03d}" for i, n in enumerate(names)}
    # Label reconciliation is an audit, never a future-price eligibility filter.
    lookup = market[["instrument", "start", "price"]]
    check = panel[["instrument", "entry_time", "exit_time", "label"]].drop_duplicates()
    check = check.merge(
        lookup.rename(columns={"start": "entry_time", "price": "entry_price"}),
        on=["instrument", "entry_time"],
        how="left",
        validate="many_to_one",
    )
    check = check.merge(
        lookup.rename(columns={"start": "exit_time", "price": "exit_price"}),
        on=["instrument", "exit_time"],
        how="left",
        validate="many_to_one",
    )
    rebuilt = np.log(check.exit_price / check.entry_price)
    if not np.allclose(rebuilt, check.label, atol=2e-6, rtol=0, equal_nan=True):
        raise ValueError(f"{dataset}: frozen labels disagree with source prices")
    # Quote valuation uses only last-known prices. Missing bars have ZERO executable volume.
    # No backwards filling from a later listing, or fabricated volume, is permitted.
    daily = market.sort_values("start").drop_duplicates(["date", "instrument"]).copy()
    # The Qlib quote for an execution date is the first observed source bar.
    # Check it matches the prediction's entry bar whenever that bar exists.
    entries = panel[["instrument", "entry_time"]].drop_duplicates().copy()
    entries["date"] = utc_day(entries.entry_time)
    observed = entries.merge(
        daily[["date", "instrument", "start"]],
        on=["date", "instrument"],
        how="left",
        validate="many_to_one",
    )
    wrong = observed.start.notna() & pd.to_datetime(observed.start, utc=True).ne(
        pd.to_datetime(observed.entry_time, utc=True)
    )
    if wrong.any():
        raise ValueError(
            f"{dataset}: Qlib daily open differs from prediction entry_time on {int(wrong.sum())} rows"
        )
    grid = pd.MultiIndex.from_product([calendar, names], names=["date", "instrument"]).to_frame(
        index=False
    )
    quote = grid.merge(
        daily[["date", "instrument", "price", "open", "volume", "is_tradable"]],
        on=["date", "instrument"],
        how="left",
    )
    quote = quote.sort_values(["instrument", "date"]).reset_index(drop=True)
    quote["observed_price"] = quote.price
    quote["raw_open"] = quote.open
    quote["raw_volume"] = quote.volume.where(
        quote.is_tradable.eq(True) & quote.price.gt(0) & quote.open.gt(0), 0
    ).fillna(0)
    if dataset == "cn_daily":
        quote["factor"] = (quote.price / quote.open).where(quote.price.gt(0) & quote.open.gt(0))
    else:
        quote["factor"] = 1.0
    quote["factor"] = quote.groupby("instrument").factor.ffill().fillna(1.0)
    quote["price"] = (
        quote.price.where(quote.price.gt(0)).groupby(quote.instrument).ffill().fillna(1.0)
    )
    quote["adjusted_volume"] = quote.raw_volume / quote.factor
    quote["lagged_adjusted_volume"] = quote.groupby("instrument").adjusted_volume.shift(1).fillna(0)
    quote["qlib_instrument"] = quote.instrument.map(codes)
    (provider / "calendars").mkdir(parents=True, exist_ok=True)
    (provider / "instruments").mkdir(exist_ok=True)
    (provider / "features").mkdir(exist_ok=True)
    (provider / "calendars/day.txt").write_text(
        "\n".join(x.strftime("%Y-%m-%d") for x in calendar) + "\n"
    )
    (provider / "instruments/all.txt").write_text(
        "\n".join(f"{c}\t{calendar[0]:%Y-%m-%d}\t{calendar[-1]:%Y-%m-%d}" for c in codes.values())
        + "\n"
    )
    for name, rows in quote.groupby("instrument", sort=False):
        rows = rows.set_index("date").reindex(calendar)
        folder = provider / "features" / codes[name]
        folder.mkdir(exist_ok=True)
        fields = {
            "open": rows.price,
            "close": rows.price,
            "volume": rows.adjusted_volume,
            "factor": rows.factor,
            "change": pd.Series(0.0, index=calendar),
        }
        for field, values in fields.items():
            np.r_[0.0, values].astype("<f4").tofile(folder / (field + ".day.bin"))
    quote.to_parquet(provider / "quote_audit.parquet", index=False)
    return schedule, calendar, quote, codes


def execution_metadata(root, dataset, quotes, calendar, codes, provider):
    return quotes.set_index(["date", "instrument"])
