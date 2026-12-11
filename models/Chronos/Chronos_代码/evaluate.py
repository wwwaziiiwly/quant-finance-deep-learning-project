"""Common metrics and an open-price portfolio simulation on explicit execution dates."""
import numpy as np
import pandas as pd


def scores(predictions):
    rows = predictions.dropna(subset=["label", "score"])
    if rows.empty:
        return {"mae": float("nan"), "mse": float("nan"), "rank_ic": float("nan"),
                "ic_periods": 0, "n": 0}
    error = rows.score - rows.label
    ranks = rows.groupby("signal_time")[["score", "label"]].rank()
    ic = ranks.groupby(rows.signal_time).corr().xs("score", level=1).label
    return {"mae": float(error.abs().mean()), "mse": float(error.pow(2).mean()),
            "rank_ic": float(ic.mean()), "ic_periods": int(ic.count()), "n": len(rows)}


def backtest(market, trades, name):
    first = market.start.eq(market.groupby("session").start.transform("min"))
    daily = market.loc[first].copy()
    prices = daily.pivot(index="start", columns="instrument", values="price")
    tradable = daily.pivot(index="start", columns="instrument", values="is_tradable").fillna(False)
    upper = lower = tradable.copy()
    if name.startswith("cn"):
        growth = daily.instrument.str.contains(r"(?:SZ)?30[01]\d{3}$")
        star = daily.instrument.str.contains(r"(?:SH)?68[89]\d{3}$")
        st = daily.get("is_st", pd.Series(False, index=daily.index)).eq(True)
        limit = np.where(st, .05, np.where(star | (growth & (daily.session >= "2020-08-24")), .20, .10))
        previous = market.groupby("instrument").close.shift().reindex(daily.index)
        move = daily.open / previous - 1
        daily["buy"] = move.lt(limit - .001) | move.isna()
        daily["sell"] = move.gt(-limit + .001) | move.isna()
        upper = tradable & daily.pivot(index="start", columns="instrument", values="buy")
        lower = tradable & daily.pivot(index="start", columns="instrument", values="sell")
    schedule = trades.drop_duplicates("entry_time").set_index("entry_time").exit_time
    by_entry = {key: group.set_index("instrument").score for key, group in trades.groupby("entry_time")}
    width = max(1, round(prices.shape[1] * .2))
    fee = .001 if name.startswith(("cn", "crypto")) else .0005
    rows = []
    if schedule.empty:
        return pd.DataFrame()
    for portfolio, cost in [("top20_gross", 0), ("top20_net", fee), ("equal_net", fee)]:
        cash = 1.
        shares = pd.Series(0., index=prices.columns)
        mark = prices.ffill()
        for date in prices.loc[schedule.index.min():schedule.max()].index:
            price = mark.loc[date]
            equity = cash + shares.mul(price).sum()
            ranked = by_entry.get(date, pd.Series(dtype=float)).sort_index().sort_values(ascending=False, kind="stable")
            if portfolio == "equal_net" and date in by_entry:
                desired = prices.columns
            else:
                desired = ranked.head(width).index
            target = pd.Series(0., index=shares.index)
            target.loc[desired] = equity / max(1, len(desired))
            delta = (target / price).fillna(0) - shares
            sell = (-delta.clip(upper=0)).where(lower.loc[date], 0)
            proceeds = sell.mul(price).fillna(0)
            cash += proceeds.sum() * (1 - cost)
            shares -= sell
            buy = delta.clip(lower=0).where(upper.loc[date], 0)
            spent = buy.mul(price).fillna(0)
            factor = min(1., cash / (spent.sum() * (1 + cost))) if spent.sum() else 0.
            shares += buy * factor
            cash -= spent.sum() * factor * (1 + cost)
            rows.append((date, portfolio, cash + shares.mul(price).sum(),
                         (proceeds.sum() + spent.sum() * factor) / equity))
    return pd.DataFrame(rows, columns=["time", "portfolio", "nav", "turnover"])
