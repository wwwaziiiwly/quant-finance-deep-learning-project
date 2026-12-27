#!/usr/bin/env python3
"""构建 Binance 现货 USDT 交易对 Top100 的三年期 4 小时行情数据集。

默认流程：
1. 从 Binance 当前可交易的现货 USDT 交易对构造候选池；
2. 排除稳定币、法币和已知杠杆代币；
3. 按 2021 年平均日 USDT 成交额筛选流动性排名；
4. 下载 2022—2024 年 4 小时 K 线，按排名顺延直至得到 100 个完整币种；
5. 合并为单个 Parquet 长表。

注意：当前交易对列表会产生幸存者偏差，程序会在元数据中明确披露。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import sys
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

try:
    import pandas as pd
except ModuleNotFoundError:
    pd = None  # type: ignore[assignment]

try:
    import requests
except ModuleNotFoundError:
    requests = None  # type: ignore[assignment]


LOGGER = logging.getLogger("crypto_intraday")
SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")
DEFAULT_BASE_URL = "https://data-api.binance.vision"
SUPPORTED_INTERVALS = {
    "1h": 60 * 60 * 1000,
    "2h": 2 * 60 * 60 * 1000,
    "4h": 4 * 60 * 60 * 1000,
    "6h": 6 * 60 * 60 * 1000,
    "8h": 8 * 60 * 60 * 1000,
    "12h": 12 * 60 * 60 * 1000,
}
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

# 与 USDT 直接锚定或属于法币的基础资产不作为风险资产候选。
EXCLUDED_STABLE_OR_FIAT_BASES = {
    "AEUR",
    "AUD",
    "BIDR",
    "BRL",
    "BUSD",
    "DAI",
    "EURI",
    "EUR",
    "FDUSD",
    "GBP",
    "GUSD",
    "IDRT",
    "NGN",
    "PAX",
    "RLUSD",
    "RUB",
    "SUSD",
    "TUSD",
    "TRY",
    "UAH",
    "USDC",
    "USDD",
    "USDE",
    "USDJ",
    "USDP",
    "USDS",
    "USDT",
    "VAI",
    "ZAR",
}

# 使用精确名单，避免把 JUP 等正常代币误判为以 UP 结尾的杠杆代币。
EXCLUDED_LEVERAGED_BASES = {
    "AAVEDOWN",
    "AAVEUP",
    "ADADOWN",
    "ADAUP",
    "BCHDOWN",
    "BCHUP",
    "BNBDOWN",
    "BNBUP",
    "BTCDOWN",
    "BTCUP",
    "DOTDOWN",
    "DOTUP",
    "EOSDOWN",
    "EOSUP",
    "ETHDOWN",
    "ETHUP",
    "FILDOWN",
    "FILUP",
    "LINKDOWN",
    "LINKUP",
    "LTCDOWN",
    "LTCUP",
    "SUSHIDOWN",
    "SUSHIUP",
    "TRXDOWN",
    "TRXUP",
    "UNIDOWN",
    "UNIUP",
    "XRPDOWN",
    "XRPUP",
    "YFIDOWN",
    "YFIUP",
}


class DatasetBuildError(RuntimeError):
    """无法安全生成数据集时抛出的错误。"""


class BinanceAPIError(DatasetBuildError):
    """Binance 公共 API 请求失败。"""


@dataclass(frozen=True)
class CryptoConfig:
    liquidity_start: str
    liquidity_end: str
    data_start: str
    data_end: str
    top_n: int
    min_liquidity_days: int
    interval: str
    quote_asset: str = "USDT"
    filter_version: int = 1
    source: str = "Binance public market-data REST API"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    project_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description=(
            "按历史USDT成交额筛选 Binance 高流动性现货交易对，"
            "并下载完整日内K线数据。"
        )
    )
    parser.add_argument(
        "--liquidity-start",
        default="2021-01-01",
        help="流动性区间起点（含），默认 %(default)s",
    )
    parser.add_argument(
        "--liquidity-end",
        default="2022-01-01",
        help="流动性区间终点（不含），默认 %(default)s",
    )
    parser.add_argument(
        "--data-start",
        default="2022-01-01",
        help="K线区间起点（含），默认 %(default)s",
    )
    parser.add_argument(
        "--data-end",
        default="2025-01-01",
        help="K线区间终点（不含），默认 %(default)s",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=100,
        help="最终币种数量，默认 %(default)s",
    )
    parser.add_argument(
        "--min-liquidity-days",
        type=int,
        default=300,
        help="流动性筛选最少有效日线数，默认 %(default)s",
    )
    parser.add_argument(
        "--interval",
        choices=tuple(SUPPORTED_INTERVALS),
        default="4h",
        help="K线周期，默认 %(default)s",
    )
    parser.add_argument(
        "--base-url",
        default=DEFAULT_BASE_URL,
        help="Binance市场数据API地址，默认 %(default)s",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=project_dir / "data",
        help="输出目录，默认脚本同级 data/",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=5,
        help="单个HTTP请求最大尝试次数，默认 %(default)s",
    )
    parser.add_argument(
        "--retry-wait",
        type=float,
        default=1.0,
        help="首次重试等待秒数，随后指数递增，默认 %(default)s",
    )
    parser.add_argument(
        "--request-delay",
        type=float,
        default=0.03,
        help="成功请求后的间隔秒数，默认 %(default)s",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=20.0,
        help="HTTP请求超时秒数，默认 %(default)s",
    )
    parser.add_argument(
        "--force-refresh",
        action="store_true",
        help="忽略缓存并重新请求全部数据",
    )
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default="INFO",
        help="日志级别，默认 %(default)s",
    )
    return parser.parse_args(argv)


def require_dependencies() -> None:
    missing: list[str] = []
    if pd is None:
        missing.append("pandas")
    if requests is None:
        missing.append("requests")
    try:
        import pyarrow  # noqa: F401
    except ModuleNotFoundError:
        missing.append("pyarrow")
    if missing:
        raise DatasetBuildError(
            "缺少依赖："
            + ", ".join(missing)
            + "。请执行 `python -m pip install -r requirements_crypto_intraday.txt`。"
        )


def parse_utc_midnight(value: str, field_name: str) -> datetime:
    try:
        parsed = datetime.strptime(value, "%Y-%m-%d")
    except ValueError as exc:
        raise DatasetBuildError(
            f"{field_name} 必须是 YYYY-MM-DD 格式，实际为 {value!r}"
        ) from exc
    return parsed.replace(tzinfo=timezone.utc)


def to_milliseconds(value: datetime) -> int:
    return int(value.timestamp() * 1000)


def build_config(args: argparse.Namespace) -> CryptoConfig:
    liquidity_start = parse_utc_midnight(args.liquidity_start, "liquidity_start")
    liquidity_end = parse_utc_midnight(args.liquidity_end, "liquidity_end")
    data_start = parse_utc_midnight(args.data_start, "data_start")
    data_end = parse_utc_midnight(args.data_end, "data_end")
    if liquidity_start >= liquidity_end:
        raise DatasetBuildError("流动性区间起点必须早于终点")
    if data_start >= data_end:
        raise DatasetBuildError("行情区间起点必须早于终点")
    if liquidity_end > data_start:
        raise DatasetBuildError("流动性筛选期不能与行情期重叠，以避免未来信息泄漏")
    if args.top_n <= 0:
        raise DatasetBuildError("top_n 必须大于0")
    if args.min_liquidity_days <= 0:
        raise DatasetBuildError("min_liquidity_days 必须大于0")
    if args.retries <= 0 or args.timeout <= 0:
        raise DatasetBuildError("retries 和 timeout 必须大于0")
    if args.retry_wait < 0 or args.request_delay < 0:
        raise DatasetBuildError("等待时间不能为负数")
    interval_ms = SUPPORTED_INTERVALS[args.interval]
    if (to_milliseconds(data_end) - to_milliseconds(data_start)) % interval_ms:
        raise DatasetBuildError("行情区间长度必须能被K线周期整除")
    return CryptoConfig(
        liquidity_start=args.liquidity_start,
        liquidity_end=args.liquidity_end,
        data_start=args.data_start,
        data_end=args.data_end,
        top_n=args.top_n,
        min_liquidity_days=args.min_liquidity_days,
        interval=args.interval,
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


class BinanceClient:
    def __init__(
        self,
        base_url: str,
        retries: int,
        retry_wait: float,
        request_delay: float,
        timeout: float,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.retries = retries
        self.retry_wait = retry_wait
        self.request_delay = request_delay
        self.timeout = timeout
        self.session = requests.Session()
        self.session.headers.update(
            {"User-Agent": "quant-finance-course-benchmark/1.0"}
        )

    def close(self) -> None:
        self.session.close()

    def __enter__(self) -> "BinanceClient":
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self.close()

    @staticmethod
    def _retry_after_seconds(response: Any) -> float | None:
        value = response.headers.get("Retry-After")
        if not value:
            return None
        try:
            return max(0.0, float(value))
        except ValueError:
            try:
                retry_at = parsedate_to_datetime(value)
                if retry_at.tzinfo is None:
                    retry_at = retry_at.replace(tzinfo=timezone.utc)
                return max(0.0, (retry_at - datetime.now(timezone.utc)).total_seconds())
            except (TypeError, ValueError):
                return None

    def get_json(
        self,
        path: str,
        params: dict[str, Any] | None,
        label: str,
    ) -> Any:
        url = f"{self.base_url}{path}"
        last_error: Exception | None = None
        for attempt in range(1, self.retries + 1):
            try:
                response = self.session.get(url, params=params, timeout=self.timeout)
                if response.status_code in {418, 429} or response.status_code >= 500:
                    retry_after = self._retry_after_seconds(response)
                    raise BinanceAPIError(
                        f"HTTP {response.status_code}; retry_after={retry_after}"
                    )
                response.raise_for_status()
                payload = response.json()
                if isinstance(payload, dict) and int(payload.get("code", 0)) < 0:
                    raise BinanceAPIError(
                        f"Binance {payload.get('code')}: {payload.get('msg', '')}"
                    )
                if self.request_delay:
                    time.sleep(self.request_delay)
                return payload
            except Exception as exc:
                last_error = exc
                if attempt >= self.retries:
                    break
                retry_after = None
                response_obj = locals().get("response")
                if response_obj is not None:
                    retry_after = self._retry_after_seconds(response_obj)
                wait = (
                    retry_after
                    if retry_after is not None
                    else self.retry_wait * (2 ** (attempt - 1))
                )
                LOGGER.warning(
                    "%s 第%d/%d次失败，%.1f秒后重试：%s",
                    label,
                    attempt,
                    self.retries,
                    wait,
                    exc,
                )
                time.sleep(wait)
        raise BinanceAPIError(f"{label} 在重试后仍失败：{last_error}")


def is_spot_symbol(symbol_info: dict[str, Any]) -> bool:
    if symbol_info.get("isSpotTradingAllowed") is True:
        return True
    permissions = set(symbol_info.get("permissions") or [])
    for permission_set in symbol_info.get("permissionSets") or []:
        permissions.update(permission_set)
    return "SPOT" in permissions


def filter_exchange_symbols(payload: dict[str, Any]) -> Any:
    symbols = payload.get("symbols")
    if not isinstance(symbols, list):
        raise DatasetBuildError("exchangeInfo 缺少 symbols 列表")
    rows: list[dict[str, str]] = []
    for info in symbols:
        if not isinstance(info, dict):
            continue
        symbol = str(info.get("symbol", "")).upper()
        base = str(info.get("baseAsset", "")).upper()
        quote = str(info.get("quoteAsset", "")).upper()
        if (
            not symbol
            or not base
            or quote != "USDT"
            or info.get("status") != "TRADING"
            or not is_spot_symbol(info)
            or base in EXCLUDED_STABLE_OR_FIAT_BASES
            or base in EXCLUDED_LEVERAGED_BASES
            or base.endswith("BULL")
            or base.endswith("BEAR")
        ):
            continue
        rows.append(
            {
                "instrument": symbol,
                "base_asset": base,
                "quote_asset": quote,
                "status": "TRADING",
            }
        )
    result = pd.DataFrame(rows)
    if result.empty:
        raise DatasetBuildError("过滤后没有可用的 Binance USDT 现货交易对")
    result = result.drop_duplicates("instrument").sort_values("instrument")
    return result.reset_index(drop=True)


def load_candidates(
    client: BinanceClient,
    cache_file: Path,
    force_refresh: bool,
) -> Any:
    payload: dict[str, Any]
    if cache_file.exists() and not force_refresh:
        try:
            payload = json.loads(cache_file.read_text(encoding="utf-8"))
            return filter_exchange_symbols(payload)
        except Exception as exc:
            LOGGER.warning("交易对缓存无效，将重新下载：%s", exc)
    payload = client.get_json("/api/v3/exchangeInfo", None, "查询交易对列表")
    if not isinstance(payload, dict):
        raise DatasetBuildError("exchangeInfo 返回类型异常")
    candidates = filter_exchange_symbols(payload)
    atomic_write_json(payload, cache_file)
    return candidates


def fetch_klines(
    client: BinanceClient,
    symbol: str,
    interval: str,
    start_ms: int,
    end_ms: int,
) -> list[list[Any]]:
    """按 Binance 1000 根上限分页，返回 [start_ms, end_ms) 内的K线。"""

    if interval not in SUPPORTED_INTERVALS and interval != "1d":
        raise DatasetBuildError(f"不支持的K线周期：{interval}")
    interval_ms = (
        24 * 60 * 60 * 1000 if interval == "1d" else SUPPORTED_INTERVALS[interval]
    )
    cursor = start_ms
    all_rows: list[list[Any]] = []
    while cursor < end_ms:
        page = client.get_json(
            "/api/v3/klines",
            {
                "symbol": symbol,
                "interval": interval,
                "startTime": cursor,
                "endTime": end_ms - 1,
                "limit": 1000,
            },
            f"查询 {symbol} {interval} K线",
        )
        if not isinstance(page, list):
            raise DatasetBuildError(f"{symbol} K线返回类型异常")
        if not page:
            break
        valid_page: list[list[Any]] = []
        for row in page:
            if not isinstance(row, list) or len(row) < 12:
                raise DatasetBuildError(f"{symbol} K线字段数量异常")
            open_time = int(row[0])
            if start_ms <= open_time < end_ms:
                valid_page.append(row)
        if not valid_page:
            raise DatasetBuildError(f"{symbol} K线分页未返回请求区间内的数据")
        first_open = int(valid_page[0][0])
        last_open = int(valid_page[-1][0])
        if first_open < cursor or last_open < first_open:
            raise DatasetBuildError(f"{symbol} K线分页时间顺序异常")
        all_rows.extend(valid_page)
        next_cursor = last_open + interval_ms
        if next_cursor <= cursor:
            raise DatasetBuildError(f"{symbol} K线分页游标未前进")
        cursor = next_cursor
        if len(page) < 1000:
            break

    all_rows.sort(key=lambda row: int(row[0]))
    open_times = [int(row[0]) for row in all_rows]
    if len(open_times) != len(set(open_times)):
        raise DatasetBuildError(f"{symbol} K线分页产生重复时间戳")
    return all_rows


def summarize_liquidity(
    rows: list[list[Any]],
    candidate: Any,
    minimum_days: int,
) -> dict[str, Any]:
    quote_volumes: list[float] = []
    for row in rows:
        try:
            quote_volume = float(row[7])
        except (IndexError, TypeError, ValueError) as exc:
            raise DatasetBuildError(
                f"{candidate.instrument} 日K线 quote asset volume 无法解析"
            ) from exc
        if quote_volume > 0:
            quote_volumes.append(quote_volume)
    valid_days = len(quote_volumes)
    average = sum(quote_volumes) / valid_days if valid_days else None
    return {
        "instrument": candidate.instrument,
        "base_asset": candidate.base_asset,
        "quote_asset": candidate.quote_asset,
        "valid_liquidity_days": valid_days,
        "average_daily_amount": average,
        "eligible": bool(valid_days >= minimum_days and average is not None),
    }


def get_liquidity_summary(
    client: BinanceClient,
    candidate: Any,
    config: CryptoConfig,
    cache_file: Path,
    force_refresh: bool,
) -> dict[str, Any]:
    if cache_file.exists() and not force_refresh:
        try:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            required = {
                "instrument",
                "base_asset",
                "quote_asset",
                "valid_liquidity_days",
                "average_daily_amount",
                "eligible",
            }
            if not required.issubset(cached):
                raise ValueError("缓存字段不完整")
            if cached["instrument"] != candidate.instrument:
                raise ValueError("缓存交易对不匹配")
            return cached
        except Exception as exc:
            LOGGER.warning("%s 流动性缓存无效，将重新下载：%s", candidate.instrument, exc)

    rows = fetch_klines(
        client,
        candidate.instrument,
        "1d",
        to_milliseconds(parse_utc_midnight(config.liquidity_start, "liquidity_start")),
        to_milliseconds(parse_utc_midnight(config.liquidity_end, "liquidity_end")),
    )
    summary = summarize_liquidity(rows, candidate, config.min_liquidity_days)
    atomic_write_json(summary, cache_file)
    return summary


def rank_candidates(
    client: BinanceClient,
    candidates: Any,
    config: CryptoConfig,
    cache_dir: Path,
    force_refresh: bool,
) -> Any:
    summaries: list[dict[str, Any]] = []
    failures: list[tuple[str, str]] = []
    total = len(candidates)
    for index, candidate in enumerate(candidates.itertuples(index=False), start=1):
        if index == 1 or index % 20 == 0 or index == total:
            LOGGER.info("流动性筛选进度 %d/%d", index, total)
        try:
            summaries.append(
                get_liquidity_summary(
                    client,
                    candidate,
                    config,
                    cache_dir / f"{candidate.instrument}.json",
                    force_refresh,
                )
            )
        except Exception as exc:
            LOGGER.error("%s 流动性查询失败：%s", candidate.instrument, exc)
            failures.append((candidate.instrument, str(exc)))
    if failures:
        examples = ", ".join(symbol for symbol, _ in failures[:10])
        raise DatasetBuildError(
            f"有 {len(failures)} 个候选交易对的流动性查询失败（{examples}）。"
            "为保证排名严格，本轮停止；保留缓存后重跑即可。"
        )
    ranking = pd.DataFrame(summaries)
    if ranking.empty:
        raise DatasetBuildError("没有取得任何流动性数据")
    ranking = ranking.loc[ranking["eligible"]].copy()
    ranking["average_daily_amount"] = pd.to_numeric(
        ranking["average_daily_amount"], errors="coerce"
    )
    ranking = ranking.dropna(subset=["average_daily_amount"])
    ranking = ranking.sort_values(
        ["average_daily_amount", "instrument"],
        ascending=[False, True],
        kind="mergesort",
    ).reset_index(drop=True)
    ranking.insert(0, "liquidity_rank", range(1, len(ranking) + 1))
    if len(ranking) < config.top_n:
        raise DatasetBuildError(
            f"满足覆盖要求的交易对只有 {len(ranking)} 个，少于Top{config.top_n}"
        )
    return ranking


def normalize_intraday_klines(
    rows: list[list[Any]],
    symbol: str,
    config: CryptoConfig,
) -> Any:
    interval_ms = SUPPORTED_INTERVALS[config.interval]
    start_ms = to_milliseconds(parse_utc_midnight(config.data_start, "data_start"))
    end_ms = to_milliseconds(parse_utc_midnight(config.data_end, "data_end"))
    expected_open_times = list(range(start_ms, end_ms, interval_ms))
    actual_open_times = [int(row[0]) for row in rows]
    if actual_open_times != expected_open_times:
        actual_set = set(actual_open_times)
        missing = [value for value in expected_open_times if value not in actual_set]
        extra = [value for value in actual_open_times if value not in set(expected_open_times)]
        missing_text = [
            datetime.fromtimestamp(value / 1000, tz=timezone.utc).isoformat()
            for value in missing[:3]
        ]
        raise DatasetBuildError(
            f"{symbol} {config.interval} K线不完整：实际 {len(actual_open_times)}，"
            f"期望 {len(expected_open_times)}，缺失示例 {missing_text}，额外 {len(extra)}"
        )

    frame = pd.DataFrame(
        {
            "open_time_ms": actual_open_times,
            "open": [row[1] for row in rows],
            "high": [row[2] for row in rows],
            "low": [row[3] for row in rows],
            "close": [row[4] for row in rows],
            "volume": [row[5] for row in rows],
            "amount": [row[7] for row in rows],
        }
    )
    for column in ["open", "high", "low", "close", "volume", "amount"]:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if frame[["open", "high", "low", "close", "volume", "amount"]].isna().any().any():
        raise DatasetBuildError(f"{symbol} K线包含无法解析的数值")

    # 与A股数据一致，datetime 表示K线结束边界；保存为无时区UTC时间。
    frame["datetime"] = pd.to_datetime(
        frame["open_time_ms"] + interval_ms,
        unit="ms",
        utc=True,
    ).dt.tz_convert(None)
    frame["instrument"] = symbol
    frame["adjustflag"] = 0
    result = frame[FINAL_COLUMNS].copy()
    result["instrument"] = result["instrument"].astype("string")
    result["adjustflag"] = result["adjustflag"].astype("int8")
    validate_intraday_frame(result, symbol, config)
    return result


def validate_intraday_frame(
    frame: Any,
    expected_symbol: str | None,
    config: CryptoConfig,
) -> None:
    missing_columns = set(FINAL_COLUMNS).difference(frame.columns)
    if missing_columns:
        raise DatasetBuildError(f"标准行情缺少字段：{sorted(missing_columns)}")
    if frame.empty:
        raise DatasetBuildError("标准行情为空")
    if frame[FINAL_COLUMNS].isna().any().any():
        raise DatasetBuildError("标准行情存在空值")
    if not pd.api.types.is_datetime64_any_dtype(frame["datetime"]):
        raise DatasetBuildError("datetime 不是时间类型")
    if frame.duplicated(["datetime", "instrument"]).any():
        raise DatasetBuildError("存在重复的 datetime + instrument")
    if expected_symbol is not None:
        symbols = frame["instrument"].astype(str).unique().tolist()
        if symbols != [expected_symbol]:
            raise DatasetBuildError(
                f"缓存交易对不匹配，期望 {expected_symbol}，实际 {symbols}"
            )
    if set(pd.to_numeric(frame["adjustflag"], errors="coerce").dropna().astype(int)) != {0}:
        raise DatasetBuildError("加密货币 adjustflag 必须恒为0")
    if (frame[["open", "high", "low", "close"]] <= 0).any().any():
        raise DatasetBuildError("OHLC必须为正数")
    if (frame[["volume", "amount"]] < 0).any().any():
        raise DatasetBuildError("成交量和成交额不能为负数")
    if (
        (frame["low"] > frame[["open", "close", "high"]].min(axis=1)).any()
        or (frame["high"] < frame[["open", "close", "low"]].max(axis=1)).any()
    ):
        raise DatasetBuildError("OHLC高低价关系异常")

    interval_ms = SUPPORTED_INTERVALS[config.interval]
    start_ms = to_milliseconds(parse_utc_midnight(config.data_start, "data_start"))
    end_ms = to_milliseconds(parse_utc_midnight(config.data_end, "data_end"))
    expected_count = (end_ms - start_ms) // interval_ms
    if expected_symbol is not None and len(frame) != expected_count:
        raise DatasetBuildError(
            f"{expected_symbol} K线数量为 {len(frame)}，期望 {expected_count}"
        )
    for symbol, group in frame.groupby("instrument", sort=False):
        ordered = group.sort_values("datetime")["datetime"]
        if len(ordered) != expected_count:
            raise DatasetBuildError(
                f"{symbol} K线数量为 {len(ordered)}，期望 {expected_count}"
            )
        differences = ordered.diff().dropna()
        expected_delta = pd.Timedelta(milliseconds=interval_ms)
        if not bool((differences == expected_delta).all()):
            raise DatasetBuildError(f"{symbol} K线时间不连续")
        expected_first = pd.Timestamp(config.data_start) + expected_delta
        expected_last = pd.Timestamp(config.data_end)
        if ordered.iloc[0] != expected_first or ordered.iloc[-1] != expected_last:
            raise DatasetBuildError(f"{symbol} K线起止边界不正确")


def load_or_download_intraday(
    client: BinanceClient,
    symbol: str,
    config: CryptoConfig,
    cache_file: Path,
    force_refresh: bool,
) -> Any:
    if cache_file.exists() and not force_refresh:
        try:
            cached = pd.read_parquet(cache_file)
            validate_intraday_frame(cached, symbol, config)
            return cached[FINAL_COLUMNS]
        except Exception as exc:
            LOGGER.warning("%s 行情缓存无效，将重新下载：%s", symbol, exc)
    rows = fetch_klines(
        client,
        symbol,
        config.interval,
        to_milliseconds(parse_utc_midnight(config.data_start, "data_start")),
        to_milliseconds(parse_utc_midnight(config.data_end, "data_end")),
    )
    frame = normalize_intraday_klines(rows, symbol, config)
    atomic_write_parquet(frame, cache_file)
    return frame


def config_hash(config: CryptoConfig) -> str:
    payload = json.dumps(asdict(config), sort_keys=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:12]


def period_label(config: CryptoConfig) -> str:
    start = parse_utc_midnight(config.data_start, "data_start")
    end = parse_utc_midnight(config.data_end, "data_end")
    if (
        start.month == 1
        and start.day == 1
        and end.month == 1
        and end.day == 1
        and end.year == start.year + 1
    ):
        return str(start.year)
    return f"{start:%Y%m%d}_{end:%Y%m%d}"


def output_paths(output_dir: Path, config: CryptoConfig) -> dict[str, Path]:
    stem = f"crypto_{config.interval}_top{config.top_n}_{period_label(config)}"
    return {
        "dataset": output_dir / f"{stem}.parquet",
        "universe": output_dir / f"{stem}_universe.csv",
        "metadata": output_dir / f"{stem}_metadata.json",
        "failure": output_dir / "crypto_last_failed_run.json",
    }


def run_download(args: argparse.Namespace) -> dict[str, Path]:
    require_dependencies()
    config = build_config(args)
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = output_paths(output_dir, config)
    cache_root = (
        output_dir
        / "_cache"
        / f"crypto_{config.interval}_top{config.top_n}_{period_label(config)}_{config_hash(config)}"
    )
    liquidity_cache = cache_root / "liquidity"
    intraday_cache = cache_root / "intraday"
    liquidity_cache.mkdir(parents=True, exist_ok=True)
    intraday_cache.mkdir(parents=True, exist_ok=True)

    LOGGER.info(
        "目标：Binance USDT现货流动性前%d，%s，%s至%s（右开）",
        config.top_n,
        config.interval,
        config.data_start,
        config.data_end,
    )

    successful_frames: list[Any] = []
    universe_rows: list[dict[str, Any]] = []
    fallbacks: list[dict[str, str]] = []
    with BinanceClient(
        base_url=args.base_url,
        retries=args.retries,
        retry_wait=args.retry_wait,
        request_delay=args.request_delay,
        timeout=args.timeout,
    ) as client:
        candidates = load_candidates(
            client,
            cache_root / "exchange_info.json",
            args.force_refresh,
        )
        LOGGER.info("过滤后候选交易对：%d 个", len(candidates))
        ranking = rank_candidates(
            client,
            candidates,
            config,
            liquidity_cache,
            args.force_refresh,
        )
        LOGGER.info(
            "满足%s至%s流动性覆盖要求的交易对：%d 个",
            config.liquidity_start,
            config.liquidity_end,
            len(ranking),
        )

        for row in ranking.itertuples(index=False):
            if len(successful_frames) >= config.top_n:
                break
            LOGGER.info(
                "下载流动性排名%d：%s，平均日成交额 %.2f USDT",
                row.liquidity_rank,
                row.instrument,
                row.average_daily_amount,
            )
            try:
                frame = load_or_download_intraday(
                    client,
                    row.instrument,
                    config,
                    intraday_cache / f"{row.instrument}.parquet",
                    args.force_refresh,
                )
            except Exception as exc:
                LOGGER.error("%s 行情不完整，顺延下一交易对：%s", row.instrument, exc)
                fallbacks.append(
                    {
                        "instrument": row.instrument,
                        "stage": "intraday",
                        "error": str(exc),
                    }
                )
                continue
            successful_frames.append(frame)
            universe_rows.append(
                {
                    "dataset_rank": len(successful_frames),
                    "liquidity_rank": int(row.liquidity_rank),
                    "instrument": row.instrument,
                    "base_asset": row.base_asset,
                    "quote_asset": row.quote_asset,
                    "average_daily_amount": float(row.average_daily_amount),
                    "valid_liquidity_days": int(row.valid_liquidity_days),
                    "intraday_rows": int(len(frame)),
                    "datetime_min": frame["datetime"].min(),
                    "datetime_max": frame["datetime"].max(),
                }
            )

    if len(successful_frames) != config.top_n:
        raise DatasetBuildError(
            f"最终仅得到 {len(successful_frames)} 个完整交易对，"
            f"未达到Top{config.top_n}；保留缓存后重跑即可继续。"
        )

    dataset = pd.concat(successful_frames, ignore_index=True)
    dataset = dataset[FINAL_COLUMNS].sort_values(
        ["datetime", "instrument"], ignore_index=True
    )
    validate_intraday_frame(dataset, None, config)
    if dataset["instrument"].nunique() != config.top_n:
        raise DatasetBuildError("合并后的交易对数量不正确")

    interval_ms = SUPPORTED_INTERVALS[config.interval]
    start_ms = to_milliseconds(parse_utc_midnight(config.data_start, "data_start"))
    end_ms = to_milliseconds(parse_utc_midnight(config.data_end, "data_end"))
    rows_per_symbol = (end_ms - start_ms) // interval_ms
    expected_rows = rows_per_symbol * config.top_n
    if len(dataset) != expected_rows:
        raise DatasetBuildError(
            f"合并数据共 {len(dataset)} 行，期望 {expected_rows} 行"
        )

    universe = pd.DataFrame(universe_rows).sort_values("dataset_rank")
    quality = {
        "rows": int(len(dataset)),
        "expected_rows": int(expected_rows),
        "rows_per_instrument": int(rows_per_symbol),
        "instruments": int(dataset["instrument"].nunique()),
        "duplicate_keys": int(
            dataset.duplicated(["datetime", "instrument"]).sum()
        ),
        "null_values": int(dataset.isna().sum().sum()),
        "zero_volume_rows": int((dataset["volume"] == 0).sum()),
        "datetime_min": dataset["datetime"].min().isoformat(),
        "datetime_max": dataset["datetime"].max().isoformat(),
    }
    metadata = {
        "schema_version": 1,
        "created_at": datetime.now(SHANGHAI_TZ).isoformat(),
        "description": (
            f"Binance高流动性USDT现货交易对{config.interval}行情长表"
        ),
        "configuration": asdict(config),
        "api_base_url": args.base_url,
        "liquidity_definition": (
            f"{config.liquidity_start}至{config.liquidity_end}（右开）的有效日K线 "
            "quote asset volume（USDT成交额）算术平均值"
        ),
        "candidate_definition": (
            "下载时仍为TRADING状态且允许SPOT的USDT交易对，排除稳定币、法币和已知杠杆代币"
        ),
        "survivorship_bias_warning": (
            "候选池来自下载时的当前exchangeInfo；行情期后退市的交易对不会出现，存在幸存者偏差。"
        ),
        "datetime_timezone": "UTC, stored as timezone-naive",
        "datetime_semantics": (
            f"{config.interval} K线结束边界；底层开盘区间为"
            f"[{config.data_start}, {config.data_end})"
        ),
        "amount_definition": "Binance原始K线字段 quote asset volume，单位USDT",
        "volume_definition": "Binance原始K线字段 base asset volume",
        "price_adjustment": "不适用；adjustflag=0仅为与A股字段对齐",
        "columns": FINAL_COLUMNS,
        "quality": quality,
        "fallbacks": fallbacks,
        "output": {
            "dataset": str(paths["dataset"]),
            "universe": str(paths["universe"]),
        },
    }

    atomic_write_parquet(dataset, paths["dataset"])
    atomic_write_csv(universe, paths["universe"])
    atomic_write_json(metadata, paths["metadata"])
    LOGGER.info("数据集已生成：%s", paths["dataset"])
    LOGGER.info("共%d行、%d个交易对", len(dataset), config.top_n)
    return paths


def write_failure_record(args: argparse.Namespace, error: Exception) -> None:
    try:
        output_dir = args.output_dir.expanduser().resolve()
        output_dir.mkdir(parents=True, exist_ok=True)
        payload = {
            "failed_at": datetime.now(SHANGHAI_TZ).isoformat(),
            "error_type": type(error).__name__,
            "error": str(error),
            "arguments": {
                key: str(value) if isinstance(value, Path) else value
                for key, value in vars(args).items()
            },
            "recovery": "修复问题后用相同命令重跑，程序会复用有效缓存。",
        }
        atomic_write_json(payload, output_dir / "crypto_last_failed_run.json")
    except Exception as record_error:
        LOGGER.error("无法写入失败记录：%s", record_error)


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
        LOGGER.error("用户中断；已下载缓存会保留")
        write_failure_record(args, error)
        return 130
    except Exception as exc:
        LOGGER.error("加密货币数据集生成失败：%s", exc)
        write_failure_record(args, exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
