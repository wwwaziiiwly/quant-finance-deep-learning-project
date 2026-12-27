#!/usr/bin/env python3
"""用 Alpaca 免费历史 SIP 数据构建美股 Top100 的三年期 60 分钟数据集。

候选池来自下载时的 S&P 500 成分股快照。程序默认使用 2021 年日线
VWAP × volume 筛选流动性 Top100；随后下载 2022 至 2024 年 30 分钟线，
按 NYSE 交易日历合成为从 09:30 开始的 60 分钟线。凭证只从环境变量读取。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import os
import sys
import threading
import time
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Iterable
from zoneinfo import ZoneInfo

try:
    import pandas as pd
except ModuleNotFoundError:
    pd = None  # type: ignore[assignment]

try:
    import pandas_market_calendars as mcal
except ModuleNotFoundError:
    mcal = None  # type: ignore[assignment]

try:
    import requests
    from bs4 import BeautifulSoup
except ModuleNotFoundError:
    requests = None  # type: ignore[assignment]
    BeautifulSoup = None  # type: ignore[assignment]


LOGGER = logging.getLogger("us_stock_intraday")
NEW_YORK_TZ = ZoneInfo("America/New_York")
SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")
WIKIMEDIA_URL = (
    "https://api.wikimedia.org/core/v1/wikipedia/en/page/"
    "List_of_S%26P_500_companies/html"
)
ALPACA_DATA_URL = "https://data.alpaca.markets/v2/stocks/bars"
FINAL_COLUMNS = [
    "datetime",
    "instrument",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "amount",
    "adjustflag",
]
LIQUIDITY_COLUMNS = [
    "instrument",
    "source_ticker",
    "api_symbol",
    "security",
    "valid_liquidity_days",
    "average_daily_amount",
    "eligible",
    "liquidity_metric",
]


class DatasetBuildError(RuntimeError):
    """无法安全生成数据集时抛出的错误。"""


class DataSourceError(DatasetBuildError):
    """外部数据源查询失败。"""


@dataclass(frozen=True)
class USStockConfig:
    constituent_source: str
    liquidity_start: str
    liquidity_end: str
    data_start: str
    data_end: str
    top_n: int
    min_liquidity_days: int
    interval: str = "60min"
    raw_interval: str = "30Min"
    feed: str = "sip"
    adjustment: str = "split"
    filter_version: int = 3


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    project_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description="用 Alpaca 免费历史 SIP 数据构建美股 Top100 三年期60分钟数据集。"
    )
    parser.add_argument("--liquidity-start", default="2021-01-01")
    parser.add_argument("--liquidity-end", default="2021-12-31")
    parser.add_argument("--data-start", default="2022-01-01")
    parser.add_argument("--data-end", default="2024-12-31")
    parser.add_argument("--top-n", type=int, default=100)
    parser.add_argument("--min-liquidity-days", type=int, default=200)
    parser.add_argument(
        "--output-dir", type=Path, default=project_dir / "data"
    )
    parser.add_argument("--api-key-env", default="APCA_API_KEY_ID")
    parser.add_argument("--api-secret-env", default="APCA_API_SECRET_KEY")
    parser.add_argument("--symbol-batch-size", type=int, default=30)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--retries", type=int, default=5)
    parser.add_argument("--timeout", type=float, default=45.0)
    parser.add_argument("--request-delay", type=float, default=0.05)
    parser.add_argument("--force-refresh", action="store_true")
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default="INFO",
    )
    return parser.parse_args(argv)


def require_dependencies() -> None:
    missing: list[str] = []
    if pd is None:
        missing.append("pandas")
    if mcal is None:
        missing.append("pandas_market_calendars")
    if requests is None:
        missing.append("requests")
    if BeautifulSoup is None:
        missing.append("beautifulsoup4")
    try:
        import pyarrow  # noqa: F401
    except ModuleNotFoundError:
        missing.append("pyarrow")
    if missing:
        raise DatasetBuildError(
            "缺少依赖："
            + ", ".join(sorted(set(missing)))
            + "。请安装 requirements_us_stock_intraday.txt。"
        )


def parse_date(value: str, name: str) -> datetime:
    try:
        return datetime.strptime(value, "%Y-%m-%d")
    except ValueError as exc:
        raise DatasetBuildError(f"{name} 必须是 YYYY-MM-DD：{value!r}") from exc


def build_config(args: argparse.Namespace) -> USStockConfig:
    liquidity_start = parse_date(args.liquidity_start, "liquidity_start")
    liquidity_end = parse_date(args.liquidity_end, "liquidity_end")
    data_start = parse_date(args.data_start, "data_start")
    data_end = parse_date(args.data_end, "data_end")
    if liquidity_start > liquidity_end:
        raise DatasetBuildError("流动性起始日不能晚于结束日")
    if data_start > data_end:
        raise DatasetBuildError("行情起始日不能晚于结束日")
    if liquidity_end >= data_start:
        raise DatasetBuildError("流动性筛选期必须早于行情期")
    if args.top_n <= 0 or args.min_liquidity_days <= 0:
        raise DatasetBuildError("top_n 和 min_liquidity_days 必须大于0")
    if args.symbol_batch_size <= 0:
        raise DatasetBuildError("symbol_batch_size 必须大于0")
    if not 1 <= args.workers <= 8:
        raise DatasetBuildError("workers 必须在1到8之间")
    if args.retries <= 0 or args.timeout <= 0 or args.request_delay < 0:
        raise DatasetBuildError("请求参数不合法")
    return USStockConfig(
        constituent_source="current S&P 500 snapshot from Wikimedia",
        liquidity_start=args.liquidity_start,
        liquidity_end=args.liquidity_end,
        data_start=args.data_start,
        data_end=args.data_end,
        top_n=args.top_n,
        min_liquidity_days=args.min_liquidity_days,
    )


def atomic_write_json(payload: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f".{path.name}.{os.getpid()}.tmp"
    try:
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, default=str),
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def atomic_write_csv(frame: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f".{path.name}.{os.getpid()}.tmp"
    try:
        frame.to_csv(temporary, index=False, encoding="utf-8-sig")
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def atomic_write_parquet(frame: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f".{path.name}.{os.getpid()}.tmp"
    try:
        frame.to_parquet(temporary, index=False)
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def response_error_message(response: Any) -> str:
    try:
        payload = response.json()
        if isinstance(payload, dict):
            return str(payload.get("message") or payload.get("error") or payload)
    except Exception:
        pass
    return f"HTTP {response.status_code}"


def request_json(
    session: Any,
    url: str,
    label: str,
    args: argparse.Namespace,
    params: dict[str, Any] | None = None,
) -> Any:
    last_error: Exception | None = None
    for attempt in range(1, args.retries + 1):
        try:
            response = session.get(url, params=params, timeout=args.timeout)
            if response.status_code in {401, 403}:
                raise DataSourceError(
                    f"{label}权限失败：{response_error_message(response)}。"
                    "请检查 Alpaca Key 和 Secret。"
                )
            if response.status_code == 429 or response.status_code >= 500:
                raise DataSourceError(response_error_message(response))
            if response.status_code >= 400:
                raise DataSourceError(
                    f"{label}请求被拒绝：{response_error_message(response)}"
                )
            payload = response.json()
            if args.request_delay:
                time.sleep(args.request_delay)
            return payload
        except DataSourceError as exc:
            last_error = exc
            if "权限失败" in str(exc) or "请求被拒绝" in str(exc):
                break
        except Exception as exc:
            last_error = exc
        if attempt < args.retries:
            wait = min(2 ** (attempt - 1), 30)
            LOGGER.warning("%s失败，%d秒后重试：%s", label, wait, last_error)
            time.sleep(wait)
    raise DataSourceError(f"{label}在重试后仍失败：{last_error}")


class AlpacaClient:
    def __init__(self, api_key: str, api_secret: str, args: argparse.Namespace) -> None:
        self.args = args
        self.session = requests.Session()
        self.session.headers.update(
            {
                "APCA-API-KEY-ID": api_key,
                "APCA-API-SECRET-KEY": api_secret,
                "User-Agent": "quant-finance-course-benchmark/1.0",
            }
        )

    def close(self) -> None:
        self.session.close()

    def bars(
        self,
        symbols: Iterable[str],
        timeframe: str,
        start: str,
        end: str,
    ) -> dict[str, list[dict[str, Any]]]:
        symbol_list = [str(symbol).upper() for symbol in symbols]
        if not symbol_list:
            return {}
        combined = {symbol: [] for symbol in symbol_list}
        base_params: dict[str, Any] = {
            "symbols": ",".join(symbol_list),
            "timeframe": timeframe,
            "start": start,
            "end": end,
            "limit": 10000,
            "adjustment": "split",
            "feed": "sip",
            "sort": "asc",
        }
        page_token: str | None = None
        seen_tokens: set[str] = set()
        page = 0
        while True:
            params = dict(base_params)
            if page_token:
                params["page_token"] = page_token
            page += 1
            payload = request_json(
                self.session,
                ALPACA_DATA_URL,
                f"查询Alpaca {timeframe}行情第{page}页",
                self.args,
                params=params,
            )
            if not isinstance(payload, dict) or not isinstance(
                payload.get("bars"), dict
            ):
                raise DataSourceError("Alpaca行情响应缺少bars对象")
            for symbol, rows in payload["bars"].items():
                normalized = str(symbol).upper()
                if normalized not in combined:
                    raise DataSourceError(f"Alpaca返回未请求股票：{normalized}")
                if not isinstance(rows, list):
                    raise DataSourceError(f"{normalized}的bars不是列表")
                combined[normalized].extend(rows)
            next_token = payload.get("next_page_token")
            if next_token in {None, ""}:
                break
            if not isinstance(next_token, str):
                raise DataSourceError("Alpaca分页token类型异常")
            if next_token in seen_tokens:
                raise DataSourceError("Alpaca返回重复分页token")
            seen_tokens.add(next_token)
            page_token = next_token
        return combined


def api_time_range(start: str, inclusive_end: str) -> tuple[str, str]:
    start_dt = parse_date(start, "start")
    end_dt = parse_date(inclusive_end, "end") + timedelta(days=1)
    return (
        f"{start_dt:%Y-%m-%d}T00:00:00Z",
        f"{end_dt:%Y-%m-%d}T00:00:00Z",
    )


def fetch_sp500_html(session: Any, cache_file: Path, args: argparse.Namespace) -> str:
    if cache_file.exists() and not args.force_refresh:
        return cache_file.read_text(encoding="utf-8")
    last_error: Exception | None = None
    for attempt in range(1, args.retries + 1):
        try:
            response = session.get(
                WIKIMEDIA_URL,
                headers={"User-Agent": "quant-finance-course-benchmark/1.0"},
                timeout=args.timeout,
            )
            response.raise_for_status()
            text = response.text
            if "<table" not in text:
                raise DataSourceError("响应中没有成分股表格")
            cache_file.parent.mkdir(parents=True, exist_ok=True)
            temporary = cache_file.parent / f".{cache_file.name}.{os.getpid()}.tmp"
            temporary.write_text(text, encoding="utf-8")
            os.replace(temporary, cache_file)
            return text
        except Exception as exc:
            last_error = exc
            if attempt < args.retries:
                time.sleep(min(2 ** (attempt - 1), 30))
    raise DataSourceError(f"下载S&P 500成分股失败：{last_error}")


def parse_sp500_constituents(html: str) -> Any:
    soup = BeautifulSoup(html, "html.parser")
    table = soup.find("table")
    if table is None:
        raise DatasetBuildError("S&P 500页面没有表格")
    rows: list[dict[str, str]] = []
    for row in table.find_all("tr")[1:]:
        cells = row.find_all(["th", "td"])
        if len(cells) < 2:
            continue
        ticker = cells[0].get_text(" ", strip=True).upper()
        security = cells[1].get_text(" ", strip=True)
        if ticker:
            rows.append({"ticker": ticker, "security": security})
    result = pd.DataFrame(rows).drop_duplicates("ticker").sort_values("ticker")
    if len(result) < 490:
        raise DatasetBuildError(
            f"S&P 500成分股仅解析到{len(result)}只，页面可能已变化"
        )
    return result.reset_index(drop=True)


def build_candidates(constituents: Any) -> Any:
    rows = [
        {
            "instrument": str(row.ticker).upper().replace(".", "-"),
            "source_ticker": str(row.ticker).upper(),
            "api_symbol": str(row.ticker).upper(),
            "security": row.security,
        }
        for row in constituents.itertuples(index=False)
    ]
    candidates = (
        pd.DataFrame(rows)
        .drop_duplicates("instrument")
        .sort_values("instrument")
        .reset_index(drop=True)
    )
    if len(candidates) < 490:
        raise DatasetBuildError("S&P 500候选池低于安全门槛490")
    return candidates


def symbol_variants(symbol: str) -> list[str]:
    value = symbol.upper()
    return list(dict.fromkeys([value, value.replace(".", "-")]))


def finite_number(value: Any, label: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise DatasetBuildError(f"{label}无法解析为数值") from exc
    if not math.isfinite(number):
        raise DatasetBuildError(f"{label}不是有限数值")
    return number


def summarize_liquidity(
    bars: list[dict[str, Any]],
    candidate: Any,
    minimum_days: int,
    api_symbol: str | None = None,
) -> dict[str, Any]:
    timestamps: list[Any] = []
    amounts: list[float] = []
    for index, bar in enumerate(bars):
        if not isinstance(bar, dict) or not {"t", "v", "vw"}.issubset(bar):
            raise DatasetBuildError(f"{candidate.instrument}第{index}根日线字段不完整")
        timestamp = pd.to_datetime(bar["t"], utc=True, errors="coerce")
        if pd.isna(timestamp):
            raise DatasetBuildError(f"{candidate.instrument}日线时间戳无效")
        volume = finite_number(bar["v"], f"{candidate.instrument}日线volume")
        if volume < 0:
            raise DatasetBuildError(f"{candidate.instrument}日线volume不能为负")
        timestamps.append(timestamp)
        if volume > 0:
            vwap = finite_number(bar["vw"], f"{candidate.instrument}日线VWAP")
            if vwap <= 0:
                raise DatasetBuildError(f"{candidate.instrument}日线VWAP必须为正")
            amounts.append(vwap * volume)
    if timestamps != sorted(timestamps) or len(timestamps) != len(set(timestamps)):
        raise DatasetBuildError(f"{candidate.instrument}日线重复或未排序")
    valid_days = len(amounts)
    average = sum(amounts) / valid_days if valid_days else None
    return {
        "instrument": candidate.instrument,
        "source_ticker": candidate.source_ticker,
        "api_symbol": api_symbol or candidate.api_symbol,
        "security": candidate.security,
        "valid_liquidity_days": valid_days,
        "average_daily_amount": average,
        "eligible": bool(valid_days >= minimum_days and average is not None),
        "liquidity_metric": "mean_daily_sip_vwap_x_volume",
    }


def load_partial_liquidity(path: Path, force_refresh: bool) -> Any:
    if force_refresh or not path.exists():
        return pd.DataFrame(columns=LIQUIDITY_COLUMNS)
    try:
        cached = pd.read_csv(path)
        if not set(LIQUIDITY_COLUMNS).issubset(cached.columns):
            raise ValueError("字段不完整")
        if cached["instrument"].duplicated().any():
            raise ValueError("股票代码重复")
        metrics = set(cached["liquidity_metric"].dropna().unique())
        if metrics != {"mean_daily_sip_vwap_x_volume"}:
            raise ValueError("流动性口径不匹配")
        return cached[LIQUIDITY_COLUMNS].copy()
    except Exception as exc:
        LOGGER.warning("流动性缓存无效，将重新下载：%s", exc)
        return pd.DataFrame(columns=LIQUIDITY_COLUMNS)


def build_liquidity_ranking(
    client: AlpacaClient,
    candidates: Any,
    config: USStockConfig,
    cache_file: Path,
    args: argparse.Namespace,
) -> Any:
    summaries = load_partial_liquidity(cache_file, args.force_refresh)
    completed = set(summaries["instrument"].astype(str))
    missing = candidates.loc[~candidates["instrument"].isin(completed)]
    start, end = api_time_range(config.liquidity_start, config.liquidity_end)
    rows = list(missing.itertuples(index=False))
    total_batches = (len(rows) + args.symbol_batch_size - 1) // args.symbol_batch_size
    for offset in range(0, len(rows), args.symbol_batch_size):
        batch = rows[offset : offset + args.symbol_batch_size]
        LOGGER.info(
            "下载日线批次：%d/%d",
            offset // args.symbol_batch_size + 1,
            total_batches,
        )
        result = client.bars([row.api_symbol for row in batch], "1Day", start, end)
        batch_summaries: list[dict[str, Any]] = []
        for row in batch:
            used_symbol = row.api_symbol
            bars = result.get(used_symbol, [])
            if not bars and "." in row.api_symbol:
                for variant in symbol_variants(row.api_symbol)[1:]:
                    fallback = client.bars([variant], "1Day", start, end)
                    if fallback.get(variant):
                        used_symbol = variant
                        bars = fallback[variant]
                        break
            batch_summaries.append(
                summarize_liquidity(
                    bars,
                    row,
                    config.min_liquidity_days,
                    api_symbol=used_symbol,
                )
            )
        summaries = pd.concat(
            [summaries, pd.DataFrame(batch_summaries)], ignore_index=True
        )
        summaries = summaries[LIQUIDITY_COLUMNS].sort_values(
            "instrument", ignore_index=True
        )
        atomic_write_csv(summaries, cache_file)
    if len(summaries) != len(candidates):
        raise DatasetBuildError("流动性汇总股票数不完整")
    summaries["eligible"] = summaries["eligible"].astype(str).str.lower().map(
        {"true": True, "false": False}
    ).fillna(False)
    summaries["average_daily_amount"] = pd.to_numeric(
        summaries["average_daily_amount"], errors="coerce"
    )
    ranking = summaries.loc[
        summaries["eligible"] & summaries["average_daily_amount"].notna()
    ].copy()
    ranking = ranking.sort_values(
        ["average_daily_amount", "instrument"],
        ascending=[False, True],
        kind="mergesort",
        ignore_index=True,
    )
    ranking.insert(0, "liquidity_rank", range(1, len(ranking) + 1))
    if len(ranking) < config.top_n:
        raise DatasetBuildError("满足流动性覆盖要求的股票不足")
    return ranking


def build_nyse_schedule(start: str, end: str) -> Any:
    raw = mcal.get_calendar("NYSE").schedule(start_date=start, end_date=end)
    if raw.empty:
        raise DatasetBuildError("NYSE交易日历为空")
    schedule = pd.DataFrame(
        {
            "session_date": pd.to_datetime(raw.index).date,
            "market_open": raw["market_open"]
            .dt.tz_convert(NEW_YORK_TZ)
            .dt.tz_localize(None)
            .to_numpy(),
            "market_close": raw["market_close"]
            .dt.tz_convert(NEW_YORK_TZ)
            .dt.tz_localize(None)
            .to_numpy(),
        }
    ).reset_index(drop=True)
    if schedule["session_date"].duplicated().any():
        raise DatasetBuildError("NYSE交易日历日期重复")
    durations = (
        schedule["market_close"] - schedule["market_open"]
    ).dt.total_seconds() / 60
    if not bool(durations.isin([210.0, 390.0]).all()):
        raise DatasetBuildError("NYSE出现非标准交易时长")
    if start == "2024-01-01" and end == "2024-12-31":
        counts = durations.value_counts().to_dict()
        if len(schedule) != 252 or counts != {390.0: 249, 210.0: 3}:
            raise DatasetBuildError(
                "2024 NYSE日历应为252天（249个普通日、3个提前收盘日）"
            )
    return schedule


def expected_session_starts(schedule: Any) -> tuple[list[Any], list[Any]]:
    raw_starts: list[Any] = []
    final_ends: list[Any] = []
    for row in schedule.itertuples(index=False):
        starts = list(
            pd.date_range(
                row.market_open,
                row.market_close - pd.Timedelta(minutes=30),
                freq="30min",
            )
        )
        raw_starts.extend(starts)
        for index in range(0, len(starts), 2):
            final_ends.append(
                min(starts[index] + pd.Timedelta(hours=1), row.market_close)
            )
    return raw_starts, final_ends


def bars_to_raw_frame(bars: list[dict[str, Any]], symbol: str) -> Any:
    rows: list[dict[str, Any]] = []
    for index, bar in enumerate(bars):
        required = {"t", "o", "h", "l", "c", "v", "vw"}
        if not isinstance(bar, dict) or not required.issubset(bar):
            raise DatasetBuildError(f"{symbol}第{index}根30分钟线字段不完整")
        timestamp = pd.to_datetime(bar["t"], utc=True, errors="coerce")
        if pd.isna(timestamp):
            raise DatasetBuildError(f"{symbol}存在无效时间戳")
        values = {
            key: finite_number(bar[key], f"{symbol} {key}")
            for key in ["o", "h", "l", "c", "v", "vw"]
        }
        if any(values[key] <= 0 for key in ["o", "h", "l", "c", "vw"]):
            raise DatasetBuildError(f"{symbol}价格或VWAP必须为正")
        if values["v"] < 0:
            raise DatasetBuildError(f"{symbol}成交量不能为负")
        if values["l"] > min(values["o"], values["c"], values["h"]):
            raise DatasetBuildError(f"{symbol}最低价关系异常")
        if values["h"] < max(values["o"], values["c"], values["l"]):
            raise DatasetBuildError(f"{symbol}最高价关系异常")
        rows.append(
            {
                "bar_start": timestamp.tz_convert(NEW_YORK_TZ).tz_localize(None),
                "open": values["o"],
                "high": values["h"],
                "low": values["l"],
                "close": values["c"],
                "volume": values["v"],
                "amount": values["vw"] * values["v"],
            }
        )
    frame = pd.DataFrame(
        rows,
        columns=["bar_start", "open", "high", "low", "close", "volume", "amount"],
    )
    if frame.empty:
        return frame
    if not frame["bar_start"].is_monotonic_increasing:
        raise DatasetBuildError(f"{symbol}时间戳未排序")
    if frame["bar_start"].duplicated().any():
        raise DatasetBuildError(f"{symbol}时间戳重复")
    return frame


def aggregate_30min_to_60min(
    bars: list[dict[str, Any]],
    api_symbol: str,
    instrument: str,
    schedule: Any,
) -> Any:
    raw = bars_to_raw_frame(bars, api_symbol)
    expected_raw, expected_final = expected_session_starts(schedule)
    expected_set = set(expected_raw)
    regular = raw.loc[raw["bar_start"].isin(expected_set)].copy()
    actual_set = set(regular["bar_start"])
    if actual_set != expected_set or len(regular) != len(expected_raw):
        raise DatasetBuildError(
            f"{instrument}正常时段30分钟线不完整：期望{len(expected_raw)}根，"
            f"实际{len(regular)}根，缺失{len(expected_set-actual_set)}根"
        )
    regular = regular.set_index("bar_start", drop=False)
    records: list[dict[str, Any]] = []
    for session in schedule.itertuples(index=False):
        starts = list(
            pd.date_range(
                session.market_open,
                session.market_close - pd.Timedelta(minutes=30),
                freq="30min",
            )
        )
        day = regular.loc[starts]
        for index in range(0, len(day), 2):
            group = day.iloc[index : index + 2]
            records.append(
                {
                    "datetime": min(
                        group.iloc[0]["bar_start"] + pd.Timedelta(hours=1),
                        session.market_close,
                    ),
                    "instrument": instrument,
                    "open": float(group.iloc[0]["open"]),
                    "high": float(group["high"].max()),
                    "low": float(group["low"].min()),
                    "close": float(group.iloc[-1]["close"]),
                    "volume": float(group["volume"].sum()),
                    "amount": float(group["amount"].sum()),
                    "adjustflag": 1,
                }
            )
    result = pd.DataFrame(records, columns=FINAL_COLUMNS)
    result["datetime"] = pd.to_datetime(result["datetime"])
    result["instrument"] = result["instrument"].astype("string")
    result["adjustflag"] = result["adjustflag"].astype("int8")
    validate_instrument_frame(result, instrument, expected_final)
    return result


def validate_instrument_frame(
    frame: Any,
    instrument: str,
    expected_datetimes: list[Any],
) -> None:
    if set(FINAL_COLUMNS).difference(frame.columns):
        raise DatasetBuildError(f"{instrument}行情字段不完整")
    if frame[FINAL_COLUMNS].isna().any().any():
        raise DatasetBuildError(f"{instrument}行情存在空值")
    if frame.duplicated(["datetime", "instrument"]).any():
        raise DatasetBuildError(f"{instrument}行情存在重复联合主键")
    if frame["instrument"].astype(str).unique().tolist() != [instrument]:
        raise DatasetBuildError(f"{instrument}行情代码异常")
    actual = pd.to_datetime(frame["datetime"]).tolist()
    if actual != list(expected_datetimes):
        raise DatasetBuildError(
            f"{instrument}时间网格不完整：期望{len(expected_datetimes)}行，"
            f"实际{len(frame)}行"
        )
    numeric = frame[["open", "high", "low", "close", "volume", "amount"]]
    if not bool(numeric.apply(lambda col: col.map(math.isfinite)).all().all()):
        raise DatasetBuildError(f"{instrument}存在非有限数值")
    if (frame[["open", "high", "low", "close"]] <= 0).any().any():
        raise DatasetBuildError(f"{instrument} OHLC必须为正")
    if (frame[["volume", "amount"]] < 0).any().any():
        raise DatasetBuildError(f"{instrument}成交量或成交额不能为负")
    if (
        (frame["low"] > frame[["open", "close", "high"]].min(axis=1)).any()
        or (frame["high"] < frame[["open", "close", "low"]].max(axis=1)).any()
    ):
        raise DatasetBuildError(f"{instrument} OHLC高低价关系异常")
    flags = set(pd.to_numeric(frame["adjustflag"], errors="coerce").astype(int))
    if flags != {1}:
        raise DatasetBuildError(f"{instrument} adjustflag必须恒为1")


def load_or_download_intraday(
    client: AlpacaClient,
    api_symbol: str,
    instrument: str,
    config: USStockConfig,
    schedule: Any,
    cache_file: Path,
    force_refresh: bool,
) -> tuple[Any, str]:
    _, expected_final = expected_session_starts(schedule)
    if cache_file.exists() and not force_refresh:
        try:
            cached = pd.read_parquet(cache_file)[FINAL_COLUMNS]
            validate_instrument_frame(cached, instrument, expected_final)
            return cached, api_symbol
        except Exception as exc:
            LOGGER.warning("%s小时行情缓存无效：%s", instrument, exc)
    start, end = api_time_range(config.data_start, config.data_end)
    last_error: Exception | None = None
    for variant in symbol_variants(api_symbol):
        try:
            payload = client.bars([variant], "30Min", start, end)
            bars = payload.get(variant, [])
            if not bars:
                raise DatasetBuildError(f"{variant}没有30分钟行情")
            frame = aggregate_30min_to_60min(bars, variant, instrument, schedule)
            atomic_write_parquet(frame, cache_file)
            return frame, variant
        except Exception as exc:
            last_error = exc
    raise DatasetBuildError(f"{instrument}的所有代码变体均失败：{last_error}")


def config_hash(config: USStockConfig) -> str:
    return hashlib.sha256(
        json.dumps(asdict(config), sort_keys=True).encode("utf-8")
    ).hexdigest()[:12]


def data_period_label(config: USStockConfig) -> str:
    start = parse_date(config.data_start, "data_start")
    end = parse_date(config.data_end, "data_end")
    if (
        start.month == 1
        and start.day == 1
        and end.month == 12
        and end.day == 31
    ):
        if start.year == end.year:
            return str(start.year)
        return f"{start.year}-{end.year}"
    return f"{start:%Y%m%d}-{end:%Y%m%d}"


def output_paths(output_dir: Path, config: USStockConfig) -> dict[str, Path]:
    period = data_period_label(config)
    stem = f"us_stock_60min_top{config.top_n}_{period}"
    return {
        "dataset": output_dir / f"{stem}.parquet",
        "universe": output_dir / f"{stem}_universe.csv",
        "metadata": output_dir / f"{stem}_metadata.json",
        "failure": output_dir / "us_stock_last_failed_run.json",
    }


def validate_combined_dataset(
    dataset: Any,
    instruments: list[str],
    expected_datetimes: list[Any],
) -> None:
    if dataset.columns.tolist() != FINAL_COLUMNS:
        raise DatasetBuildError("最终字段顺序异常")
    if dataset.isna().any().any():
        raise DatasetBuildError("最终数据集存在空值")
    if dataset.duplicated(["datetime", "instrument"]).any():
        raise DatasetBuildError("最终数据集存在重复联合主键")
    if sorted(dataset["instrument"].astype(str).unique()) != sorted(instruments):
        raise DatasetBuildError("最终股票集合与universe不一致")
    for instrument in instruments:
        frame = dataset.loc[dataset["instrument"].astype(str) == instrument]
        validate_instrument_frame(
            frame.sort_values("datetime", ignore_index=True),
            instrument,
            expected_datetimes,
        )
    if len(dataset) != len(expected_datetimes) * len(instruments):
        raise DatasetBuildError("最终数据集行数异常")


def run_download(args: argparse.Namespace) -> dict[str, Path]:
    require_dependencies()
    config = build_config(args)
    api_key = os.environ.get(args.api_key_env, "").strip()
    api_secret = os.environ.get(args.api_secret_env, "").strip()
    missing_credentials = [
        name
        for name, value in [
            (args.api_key_env, api_key),
            (args.api_secret_env, api_secret),
        ]
        if not value
    ]
    if missing_credentials:
        raise DatasetBuildError(
            "缺少Alpaca环境变量："
            + ", ".join(missing_credentials)
            + "。请在同一终端中export后再运行。"
        )

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = output_paths(output_dir, config)
    data_period = data_period_label(config)
    cache_root = (
        output_dir
        / "_cache"
        / f"alpaca_sip_60min_top{config.top_n}_{data_period}_{config_hash(config)}"
    )
    intraday_cache = cache_root / "intraday"
    intraday_cache.mkdir(parents=True, exist_ok=True)

    public_session = requests.Session()
    public_session.headers.update(
        {"User-Agent": "quant-finance-course-benchmark/1.0"}
    )
    client = AlpacaClient(api_key, api_secret, args)
    try:
        html = fetch_sp500_html(
            public_session, cache_root / "sp500_snapshot.html", args
        )
        constituents = parse_sp500_constituents(html)
        candidates = build_candidates(constituents)
        atomic_write_csv(candidates, cache_root / "candidate_snapshot.csv")
        LOGGER.info("S&P 500候选池：%d只", len(candidates))

        ranking = build_liquidity_ranking(
            client,
            candidates,
            config,
            cache_root / "liquidity_summary.csv",
            args,
        )
        LOGGER.info("满足流动性覆盖要求的股票：%d只", len(ranking))

        schedule = build_nyse_schedule(config.data_start, config.data_end)
        expected_raw, expected_final = expected_session_starts(schedule)
        LOGGER.info(
            "NYSE交易日历：%d天，每股期望%d根30分钟线/%d根60分钟线",
            len(schedule),
            len(expected_raw),
            len(expected_final),
        )

        frames: list[Any] = []
        universe_rows: list[dict[str, Any]] = []
        fallbacks: list[dict[str, str]] = []
        ranked_rows = list(ranking.itertuples(index=False))
        worker_state = threading.local()
        worker_clients: list[AlpacaClient] = []
        worker_clients_lock = threading.Lock()

        def download_candidate(row: Any) -> tuple[Any, str]:
            worker_client = getattr(worker_state, "client", None)
            if worker_client is None:
                worker_client = AlpacaClient(api_key, api_secret, args)
                worker_state.client = worker_client
                with worker_clients_lock:
                    worker_clients.append(worker_client)
            return load_or_download_intraday(
                worker_client,
                str(row.api_symbol),
                str(row.instrument),
                config,
                schedule,
                intraday_cache / f"{row.instrument}.parquet",
                args.force_refresh,
            )

        pending: deque[tuple[Any, Future[tuple[Any, str]]]] = deque()
        next_row = 0
        try:
            with ThreadPoolExecutor(
                max_workers=args.workers,
                thread_name_prefix="alpaca-intraday",
            ) as executor:
                while next_row < min(args.workers, len(ranked_rows)):
                    row = ranked_rows[next_row]
                    pending.append((row, executor.submit(download_candidate, row)))
                    next_row += 1

                while pending and len(frames) < config.top_n:
                    row, future = pending.popleft()
                    LOGGER.info(
                        "下载流动性排名%d：%s，平均日成交额%.2f美元",
                        row.liquidity_rank,
                        row.instrument,
                        row.average_daily_amount,
                    )
                    try:
                        frame, used_symbol = future.result()
                    except Exception as exc:
                        LOGGER.error(
                            "%s小时行情不完整，顺延：%s", row.instrument, exc
                        )
                        fallbacks.append(
                            {"instrument": str(row.instrument), "error": str(exc)}
                        )
                    else:
                        frames.append(frame)
                        universe_rows.append(
                            {
                                "dataset_rank": len(frames),
                                "liquidity_rank": int(row.liquidity_rank),
                                "instrument": str(row.instrument),
                                "alpaca_symbol": used_symbol,
                                "security": row.security,
                                "average_daily_amount": float(
                                    row.average_daily_amount
                                ),
                                "valid_liquidity_days": int(
                                    row.valid_liquidity_days
                                ),
                                "intraday_rows": int(len(frame)),
                                "datetime_min": frame["datetime"].min(),
                                "datetime_max": frame["datetime"].max(),
                            }
                        )

                    if next_row < len(ranked_rows):
                        next_candidate = ranked_rows[next_row]
                        pending.append(
                            (
                                next_candidate,
                                executor.submit(download_candidate, next_candidate),
                            )
                        )
                        next_row += 1

                for _, future in pending:
                    future.cancel()
        finally:
            for worker_client in worker_clients:
                worker_client.close()
    finally:
        client.close()
        public_session.close()

    if len(frames) != config.top_n:
        raise DatasetBuildError(
            f"最终仅得到{len(frames)}只完整股票，未达到Top{config.top_n}"
        )
    dataset = pd.concat(frames, ignore_index=True)[FINAL_COLUMNS]
    dataset = dataset.sort_values(["datetime", "instrument"], ignore_index=True)
    instruments = [str(row["instrument"]) for row in universe_rows]
    validate_combined_dataset(dataset, instruments, expected_final)
    expected_rows = len(expected_final) * config.top_n

    universe = pd.DataFrame(universe_rows).sort_values("dataset_rank")
    early_closes = schedule.loc[
        (schedule["market_close"] - schedule["market_open"])
        == pd.Timedelta(minutes=210),
        "session_date",
    ].astype(str).tolist()
    metadata = {
        "schema_version": 3,
        "created_at": datetime.now(SHANGHAI_TZ).isoformat(),
        "description": (
            f"S&P 500高流动性Top{config.top_n}股票{data_period}年正常时段60分钟行情"
        ),
        "configuration": asdict(config),
        "sources": {
            "constituents": "Wikimedia current S&P 500 snapshot",
            "liquidity": "Alpaca historical SIP split-adjusted 1Day bars",
            "intraday": "Alpaca historical SIP split-adjusted 30Min bars",
            "calendar": "pandas_market_calendars NYSE schedule",
        },
        "survivorship_bias_warning": (
            "候选池是下载时的当前S&P 500成分，历史上已被剔除的股票不会出现。"
        ),
        "liquidity_definition": (
            "流动性期内有效SIP日线 VWAP × volume 美元成交额的算术平均值"
        ),
        "datetime_timezone": "America/New_York local time, timezone-naive",
        "datetime_semantics": "60分钟K线结束边界；每日最后一根可能不足60分钟",
        "amount_definition": "构成该60分钟柱的30分钟SIP VWAP × volume之和",
        "price_adjustment": (
            "Alpaca adjustment=split，同时调整价格和成交量；adjustflag=1"
        ),
        "early_close_dates": early_closes,
        "columns": FINAL_COLUMNS,
        "quality": {
            "rows": int(len(dataset)),
            "expected_rows": int(expected_rows),
            "raw_30min_rows_per_instrument": int(len(expected_raw)),
            "rows_per_instrument": int(len(expected_final)),
            "instruments": int(dataset["instrument"].nunique()),
            "duplicate_keys": int(
                dataset.duplicated(["datetime", "instrument"]).sum()
            ),
            "null_values": int(dataset.isna().sum().sum()),
            "datetime_min": dataset["datetime"].min().isoformat(),
            "datetime_max": dataset["datetime"].max().isoformat(),
        },
        "fallbacks": fallbacks,
        "output": {
            "dataset": str(paths["dataset"]),
            "universe": str(paths["universe"]),
        },
    }
    atomic_write_parquet(dataset, paths["dataset"])
    atomic_write_csv(universe, paths["universe"])
    atomic_write_json(metadata, paths["metadata"])
    try:
        paths["failure"].unlink()
    except FileNotFoundError:
        pass
    except OSError as exc:
        LOGGER.warning("无法清理过期失败记录：%s", exc)
    LOGGER.info("美股数据集已生成：%s", paths["dataset"])
    LOGGER.info("共%d行、%d只股票", len(dataset), config.top_n)
    return paths


def write_failure_record(args: argparse.Namespace, error: Exception) -> None:
    try:
        output_dir = args.output_dir.expanduser().resolve()
        atomic_write_json(
            {
                "failed_at": datetime.now(SHANGHAI_TZ).isoformat(),
                "error_type": type(error).__name__,
                "error": str(error),
                "recovery": "修复后用相同命令重跑，程序会复用成功缓存。",
            },
            output_dir / "us_stock_last_failed_run.json",
        )
    except Exception as exc:
        LOGGER.error("无法写入失败记录：%s", exc)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    try:
        run_download(args)
        return 0
    except KeyboardInterrupt:
        error = DatasetBuildError("用户中断")
        LOGGER.error("用户中断；缓存将保留")
        write_failure_record(args, error)
        return 130
    except Exception as exc:
        LOGGER.error("美股数据集生成失败：%s", exc)
        write_failure_record(args, exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
