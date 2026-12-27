#!/usr/bin/env python3
"""下载沪深300中高流动性股票的 Baostock 日内 K 线数据。

默认使用 2021 年平均日成交额筛选 2021-12-31 沪深300成分股中的
前 100 只股票，并下载 2022—2024 三年60分钟前复权行情，最终合并为
一个 Parquet 长表。

日频数据只用于股票池筛选；最终行情全部来自 Baostock 分钟接口。
"""

from __future__ import annotations

import argparse
import calendar
import hashlib
import json
import logging
import os
import sys
import time
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Iterable
from zoneinfo import ZoneInfo

try:
    import pandas as pd
except ModuleNotFoundError:
    pd = None  # type: ignore[assignment]

try:
    import baostock as bs
except ModuleNotFoundError:
    bs = None  # type: ignore[assignment]


LOGGER = logging.getLogger("a_share_intraday")
SHANGHAI_TZ = ZoneInfo("Asia/Shanghai")
SUPPORTED_FREQUENCIES = (5, 15, 30, 60)
EXPECTED_BARS_PER_FULL_DAY = {5: 48, 15: 16, 30: 8, 60: 4}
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


class DatasetBuildError(RuntimeError):
    """数据集无法安全生成时抛出的错误。"""


class BaoStockQueryError(DatasetBuildError):
    """Baostock 查询失败。"""


@dataclass(frozen=True)
class DownloadConfig:
    constituent_date: str
    liquidity_start: str
    liquidity_end: str
    data_start: str
    data_end: str
    top_n: int
    min_trading_days: int
    frequency: int
    adjustflag: str = "2"
    source: str = "Baostock"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    project_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        description=(
            "按历史平均日成交额筛选沪深300高流动性股票，并下载真实日内行情。"
        )
    )
    parser.add_argument(
        "--constituent-date",
        default="2021-12-31",
        help="沪深300历史成分股基准日，默认 %(default)s",
    )
    parser.add_argument(
        "--liquidity-start",
        default="2021-01-01",
        help="流动性计算起始日，默认 %(default)s",
    )
    parser.add_argument(
        "--liquidity-end",
        default="2021-12-31",
        help="流动性计算结束日，默认 %(default)s",
    )
    parser.add_argument(
        "--data-start",
        default="2022-01-01",
        help="日内行情起始日，默认 %(default)s",
    )
    parser.add_argument(
        "--data-end",
        default="2024-12-31",
        help="日内行情结束日，默认 %(default)s",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=100,
        help="最终股票数量，默认 %(default)s",
    )
    parser.add_argument(
        "--min-trading-days",
        type=int,
        default=120,
        help="流动性筛选所需最少有效交易日，默认 %(default)s",
    )
    parser.add_argument(
        "--frequency",
        type=int,
        choices=SUPPORTED_FREQUENCIES,
        default=60,
        help="分钟周期，可选 5/15/30/60，默认 %(default)s",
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
        default=3,
        help="单次查询最大尝试次数，默认 %(default)s",
    )
    parser.add_argument(
        "--retry-wait",
        type=float,
        default=2.0,
        help="首次重试等待秒数，之后指数递增，默认 %(default)s",
    )
    parser.add_argument(
        "--request-delay",
        type=float,
        default=0.15,
        help="成功请求后的间隔秒数，默认 %(default)s",
    )
    parser.add_argument(
        "--force-refresh",
        action="store_true",
        help="忽略现有缓存并重新请求全部数据",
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
    if bs is None:
        missing.append("baostock")
    try:
        import pyarrow  # noqa: F401
    except ModuleNotFoundError:
        missing.append("pyarrow")
    if missing:
        names = ", ".join(missing)
        raise DatasetBuildError(
            f"缺少依赖：{names}。请先执行 "
            "`python -m pip install -r requirements_intraday.txt`。"
        )


def parse_iso_date(value: str, field_name: str) -> date:
    try:
        return datetime.strptime(value, "%Y-%m-%d").date()
    except ValueError as exc:
        raise DatasetBuildError(
            f"{field_name} 必须是 YYYY-MM-DD 格式，实际为 {value!r}"
        ) from exc


def build_config(args: argparse.Namespace) -> DownloadConfig:
    constituent_date = parse_iso_date(args.constituent_date, "constituent_date")
    liquidity_start = parse_iso_date(args.liquidity_start, "liquidity_start")
    liquidity_end = parse_iso_date(args.liquidity_end, "liquidity_end")
    data_start = parse_iso_date(args.data_start, "data_start")
    data_end = parse_iso_date(args.data_end, "data_end")

    if liquidity_start > liquidity_end:
        raise DatasetBuildError("流动性起始日不能晚于结束日")
    if data_start > data_end:
        raise DatasetBuildError("行情起始日不能晚于结束日")
    if liquidity_end >= data_start:
        raise DatasetBuildError(
            "流动性筛选期必须早于行情期，以避免使用未来数据选择股票"
        )
    if constituent_date > liquidity_end:
        raise DatasetBuildError("成分股基准日不能晚于流动性筛选结束日")
    if args.top_n <= 0:
        raise DatasetBuildError("top_n 必须大于 0")
    if args.min_trading_days <= 0:
        raise DatasetBuildError("min_trading_days 必须大于 0")
    if args.retries <= 0:
        raise DatasetBuildError("retries 必须大于 0")
    if args.retry_wait < 0 or args.request_delay < 0:
        raise DatasetBuildError("等待时间不能为负数")

    return DownloadConfig(
        constituent_date=constituent_date.isoformat(),
        liquidity_start=liquidity_start.isoformat(),
        liquidity_end=liquidity_end.isoformat(),
        data_start=data_start.isoformat(),
        data_end=data_end.isoformat(),
        top_n=args.top_n,
        min_trading_days=args.min_trading_days,
        frequency=args.frequency,
    )


def canonicalize_code(code: str) -> str:
    value = str(code).strip().lower()
    if "." not in value:
        raise DatasetBuildError(f"无法识别 Baostock 股票代码：{code!r}")
    market, digits = value.split(".", maxsplit=1)
    if market not in {"sh", "sz"} or len(digits) != 6 or not digits.isdigit():
        raise DatasetBuildError(f"无法识别沪深股票代码：{code!r}")
    return f"{market.upper()}{digits}"


def empty_minute_frame() -> Any:
    return pd.DataFrame(
        {
            "datetime": pd.Series(dtype="datetime64[ns]"),
            "instrument": pd.Series(dtype="string"),
            "open": pd.Series(dtype="float64"),
            "high": pd.Series(dtype="float64"),
            "low": pd.Series(dtype="float64"),
            "close": pd.Series(dtype="float64"),
            "volume": pd.Series(dtype="float64"),
            "amount": pd.Series(dtype="float64"),
            "adjustflag": pd.Series(dtype="int8"),
        }
    )


def atomic_write_parquet(frame: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.parent / f".{path.name}.{os.getpid()}.tmp"
    try:
        frame.to_parquet(temporary, index=False)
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


def atomic_write_json(payload: dict[str, Any], path: Path) -> None:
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


def collect_result(result: Any, label: str) -> Any:
    if str(getattr(result, "error_code", "")) != "0":
        raise BaoStockQueryError(
            f"{label} 失败：{getattr(result, 'error_code', '?')} "
            f"{getattr(result, 'error_msg', '')}"
        )
    fields = list(getattr(result, "fields", []))
    rows: list[list[str]] = []
    while result.next():
        rows.append(result.get_row_data())
    if str(getattr(result, "error_code", "")) != "0":
        raise BaoStockQueryError(
            f"{label} 遍历结果时失败：{result.error_code} {result.error_msg}"
        )
    if not fields:
        if rows:
            raise BaoStockQueryError(f"{label} 返回了数据但没有字段名")
        return pd.DataFrame()
    return pd.DataFrame(rows, columns=fields)


class BaoStockSession:
    def __init__(
        self,
        retries: int,
        retry_wait: float,
        request_delay: float,
    ) -> None:
        self.retries = retries
        self.retry_wait = retry_wait
        self.request_delay = request_delay
        self.connected = False

    def __enter__(self) -> "BaoStockSession":
        self._connect()
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        self._disconnect()

    def _connect(self) -> None:
        last_error: Exception | None = None
        for attempt in range(1, self.retries + 1):
            try:
                login_result = bs.login()
                if str(login_result.error_code) != "0":
                    raise BaoStockQueryError(
                        f"登录失败：{login_result.error_code} {login_result.error_msg}"
                    )
                self.connected = True
                return
            except Exception as exc:  # 网络库可能抛出多种底层异常
                last_error = exc
                if attempt < self.retries:
                    wait = self.retry_wait * (2 ** (attempt - 1))
                    LOGGER.warning("Baostock 登录失败，%.1f 秒后重试：%s", wait, exc)
                    time.sleep(wait)
        raise BaoStockQueryError(f"无法登录 Baostock：{last_error}")

    def _disconnect(self) -> None:
        if not self.connected:
            return
        try:
            bs.logout()
        except Exception as exc:  # 登出失败不应覆盖主要结果
            LOGGER.warning("Baostock 登出失败：%s", exc)
        finally:
            self.connected = False

    def _reconnect(self) -> None:
        self._disconnect()
        self._connect()

    def query(self, label: str, operation: Callable[[], Any]) -> Any:
        last_error: Exception | None = None
        for attempt in range(1, self.retries + 1):
            try:
                frame = collect_result(operation(), label)
                if self.request_delay:
                    time.sleep(self.request_delay)
                return frame
            except Exception as exc:
                last_error = exc
                if attempt >= self.retries:
                    break
                wait = self.retry_wait * (2 ** (attempt - 1))
                LOGGER.warning(
                    "%s 第 %d/%d 次失败，%.1f 秒后重试：%s",
                    label,
                    attempt,
                    self.retries,
                    wait,
                    exc,
                )
                time.sleep(wait)
                self._reconnect()
        raise BaoStockQueryError(f"{label} 在重试后仍失败：{last_error}")


def validate_candidate_frame(frame: Any) -> Any:
    required = {"baostock_code", "instrument", "name"}
    missing = required.difference(frame.columns)
    if missing:
        raise DatasetBuildError(f"沪深300缓存缺少字段：{sorted(missing)}")
    result = frame[list(required)].copy()
    result["baostock_code"] = result["baostock_code"].astype(str).str.lower()
    result["instrument"] = result["baostock_code"].map(canonicalize_code)
    result["name"] = result["name"].fillna("").astype(str)
    result = result.drop_duplicates("instrument").sort_values("instrument")
    if len(result) != 300:
        raise DatasetBuildError(
            f"沪深300候选池应为300只，实际为 {len(result)} 只，"
            "疑似查询或缓存不完整"
        )
    return result.reset_index(drop=True)


def load_hs300_candidates(
    session: BaoStockSession,
    config: DownloadConfig,
    cache_file: Path,
    force_refresh: bool,
) -> Any:
    if cache_file.exists() and not force_refresh:
        try:
            cached = pd.read_csv(cache_file, dtype=str)
            return validate_candidate_frame(cached)
        except Exception as exc:
            LOGGER.warning("沪深300缓存无效，将重新下载：%s", exc)

    raw = session.query(
        f"查询 {config.constituent_date} 沪深300成分股",
        lambda: bs.query_hs300_stocks(date=config.constituent_date),
    )
    required = {"code", "code_name"}
    missing = required.difference(raw.columns)
    if missing:
        raise DatasetBuildError(f"沪深300接口缺少字段：{sorted(missing)}")
    candidates = pd.DataFrame(
        {
            "baostock_code": raw["code"].astype(str).str.lower(),
            "instrument": raw["code"].map(canonicalize_code),
            "name": raw["code_name"].fillna("").astype(str),
        }
    )
    candidates = validate_candidate_frame(candidates)
    atomic_write_csv(candidates, cache_file)
    return candidates


def load_trade_calendar(
    session: BaoStockSession,
    config: DownloadConfig,
    cache_file: Path,
    force_refresh: bool,
) -> set[date]:
    """加载行情区间内的交易日，用于识别异常的整月空响应。"""

    raw: Any
    if cache_file.exists() and not force_refresh:
        try:
            raw = pd.read_csv(cache_file, dtype=str)
        except Exception as exc:
            LOGGER.warning("交易日历缓存无效，将重新下载：%s", exc)
            raw = None
    else:
        raw = None

    if raw is None:
        raw = session.query(
            f"查询 {config.data_start} 至 {config.data_end} 交易日历",
            lambda: bs.query_trade_dates(
                start_date=config.data_start,
                end_date=config.data_end,
            ),
        )
        atomic_write_csv(raw, cache_file)

    required = {"calendar_date", "is_trading_day"}
    missing = required.difference(raw.columns)
    if missing:
        raise DatasetBuildError(f"交易日历缺少字段：{sorted(missing)}")
    parsed = pd.to_datetime(raw["calendar_date"], errors="coerce")
    if parsed.isna().any():
        raise DatasetBuildError("交易日历包含无法解析的日期")
    trading_dates = {
        timestamp.date()
        for timestamp, flag in zip(parsed, raw["is_trading_day"].astype(str))
        if flag.strip() == "1"
    }
    if not trading_dates:
        raise DatasetBuildError("行情区间内没有取得任何交易日")
    start = parse_iso_date(config.data_start, "data_start")
    end = parse_iso_date(config.data_end, "data_end")
    if min(trading_dates) < start or max(trading_dates) > end:
        raise DatasetBuildError("交易日历包含请求区间之外的日期")
    return trading_dates


def summarize_liquidity(
    raw: Any,
    baostock_code: str,
    instrument: str,
    name: str,
    min_trading_days: int,
) -> dict[str, Any]:
    required = {"date", "code", "amount", "tradestatus"}
    missing = required.difference(raw.columns)
    if missing:
        raise DatasetBuildError(
            f"{instrument} 日频流动性数据缺少字段：{sorted(missing)}"
        )
    daily = raw.copy()
    daily["amount"] = pd.to_numeric(daily["amount"], errors="coerce")
    status = daily["tradestatus"].astype(str).str.strip()
    valid = daily.loc[(status == "1") & (daily["amount"] > 0), "amount"]
    valid_days = int(valid.notna().sum())
    average_amount = float(valid.mean()) if valid_days else None
    return {
        "baostock_code": baostock_code,
        "instrument": instrument,
        "name": name,
        "valid_trading_days": valid_days,
        "average_daily_amount": average_amount,
        "eligible": bool(valid_days >= min_trading_days and average_amount is not None),
    }


def get_liquidity_summary(
    session: BaoStockSession,
    candidate: Any,
    config: DownloadConfig,
    cache_file: Path,
    force_refresh: bool,
) -> dict[str, Any]:
    if cache_file.exists() and not force_refresh:
        try:
            cached = json.loads(cache_file.read_text(encoding="utf-8"))
            required = {
                "baostock_code",
                "instrument",
                "name",
                "valid_trading_days",
                "average_daily_amount",
                "eligible",
            }
            if not required.issubset(cached):
                raise ValueError("缓存字段不完整")
            if cached["instrument"] != candidate.instrument:
                raise ValueError("缓存股票代码不匹配")
            return cached
        except Exception as exc:
            LOGGER.warning("%s 流动性缓存无效，将重新下载：%s", candidate.instrument, exc)

    raw = session.query(
        f"查询 {candidate.instrument} 日频成交额",
        lambda: bs.query_history_k_data_plus(
            candidate.baostock_code,
            "date,code,amount,tradestatus",
            start_date=config.liquidity_start,
            end_date=config.liquidity_end,
            frequency="d",
            adjustflag="3",
        ),
    )
    summary = summarize_liquidity(
        raw,
        baostock_code=candidate.baostock_code,
        instrument=candidate.instrument,
        name=candidate.name,
        min_trading_days=config.min_trading_days,
    )
    atomic_write_json(summary, cache_file)
    return summary


def rank_candidates(
    session: BaoStockSession,
    candidates: Any,
    config: DownloadConfig,
    cache_dir: Path,
    force_refresh: bool,
) -> tuple[Any, list[dict[str, str]]]:
    summaries: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    total = len(candidates)
    for index, candidate in enumerate(candidates.itertuples(index=False), start=1):
        LOGGER.info("流动性筛选 %d/%d：%s", index, total, candidate.instrument)
        cache_file = cache_dir / f"{candidate.instrument}.json"
        try:
            summaries.append(
                get_liquidity_summary(
                    session, candidate, config, cache_file, force_refresh
                )
            )
        except Exception as exc:
            LOGGER.error("%s 流动性查询失败：%s", candidate.instrument, exc)
            failures.append(
                {
                    "stage": "liquidity",
                    "instrument": candidate.instrument,
                    "error": str(exc),
                }
            )

    ranking = pd.DataFrame(summaries)
    if failures:
        failed_codes = ", ".join(item["instrument"] for item in failures[:10])
        raise DatasetBuildError(
            f"有 {len(failures)} 只沪深300候选股的流动性查询失败（{failed_codes}）。"
            "为保证确实选出最高流动性股票，本轮停止；保留缓存后重跑即可继续。"
        )
    if ranking.empty:
        raise DatasetBuildError("没有取得任何可用的流动性数据")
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
            f"满足条件的股票只有 {len(ranking)} 只，少于要求的 {config.top_n} 只"
        )
    return ranking, failures


def iter_month_ranges(start: date, end: date) -> Iterable[tuple[date, date]]:
    current = start
    while current <= end:
        last_day = calendar.monthrange(current.year, current.month)[1]
        month_end = date(current.year, current.month, last_day)
        query_end = min(month_end, end)
        yield current, query_end
        current = query_end + timedelta(days=1)


def normalize_minute_frame(
    raw: Any,
    expected_baostock_code: str,
    start: date,
    end: date,
    expected_adjustflag: str = "2",
) -> Any:
    if raw.empty:
        return empty_minute_frame()
    required = {
        "date",
        "time",
        "code",
        "open",
        "high",
        "low",
        "close",
        "volume",
        "amount",
        "adjustflag",
    }
    missing = required.difference(raw.columns)
    if missing:
        raise DatasetBuildError(f"分钟行情缺少字段：{sorted(missing)}")

    frame = raw.copy()
    time_text = frame["time"].astype(str).str.strip()
    valid_time = time_text.str.fullmatch(r"\d{14,17}")
    if not bool(valid_time.all()):
        examples = time_text.loc[~valid_time].head(3).tolist()
        raise DatasetBuildError(f"分钟时间格式异常，例如：{examples}")
    frame["datetime"] = pd.to_datetime(
        time_text.str.slice(0, 14), format="%Y%m%d%H%M%S", errors="coerce"
    )
    source_dates = pd.to_datetime(frame["date"], errors="coerce").dt.normalize()
    if frame["datetime"].isna().any() or source_dates.isna().any():
        raise DatasetBuildError("分钟行情包含无法解析的日期或时间")
    if not bool((frame["datetime"].dt.normalize() == source_dates).all()):
        raise DatasetBuildError("分钟行情的 date 与 time 字段日期不一致")

    expected_code = expected_baostock_code.lower()
    returned_codes = frame["code"].astype(str).str.lower().unique().tolist()
    if returned_codes != [expected_code]:
        raise DatasetBuildError(
            f"分钟行情股票代码不匹配，期望 {expected_code}，实际 {returned_codes}"
        )
    frame["instrument"] = canonicalize_code(expected_code)

    numeric_columns = ["open", "high", "low", "close", "volume", "amount"]
    for column in numeric_columns:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if frame[numeric_columns].isna().any().any():
        bad = frame.loc[frame[numeric_columns].isna().any(axis=1)].head(3)
        raise DatasetBuildError(
            "分钟行情存在空或非数值字段："
            + bad[["date", "time", "code"]].to_dict("records").__repr__()
        )
    frame["adjustflag"] = pd.to_numeric(frame["adjustflag"], errors="coerce")
    if frame["adjustflag"].isna().any():
        raise DatasetBuildError("分钟行情 adjustflag 无法解析")
    frame["adjustflag"] = frame["adjustflag"].astype("int8")
    adjustflags = frame["adjustflag"].unique().tolist()
    if adjustflags != [int(expected_adjustflag)]:
        raise DatasetBuildError(
            f"复权标记不匹配，期望 {expected_adjustflag}，实际 {adjustflags}"
        )

    result = frame[FINAL_COLUMNS].copy()
    result["instrument"] = result["instrument"].astype("string")
    validate_normalized_frame(result, result["instrument"].iloc[0], start, end)
    return result.sort_values(["datetime", "instrument"]).reset_index(drop=True)


def validate_normalized_frame(
    frame: Any,
    expected_instrument: str | None,
    start: date,
    end: date,
    expected_adjustflag: str | None = None,
) -> None:
    missing = set(FINAL_COLUMNS).difference(frame.columns)
    if missing:
        raise DatasetBuildError(f"标准行情缺少字段：{sorted(missing)}")
    if frame.empty:
        return
    if frame[FINAL_COLUMNS].isna().any().any():
        raise DatasetBuildError("标准行情存在必需字段空值")
    if not pd.api.types.is_datetime64_any_dtype(frame["datetime"]):
        raise DatasetBuildError("datetime 字段不是时间类型")
    if expected_instrument is not None:
        instruments = frame["instrument"].astype(str).unique().tolist()
        if instruments != [expected_instrument]:
            raise DatasetBuildError(
                f"缓存股票代码不匹配，期望 {expected_instrument}，实际 {instruments}"
            )
    if frame.duplicated(["datetime", "instrument"]).any():
        raise DatasetBuildError("行情存在重复的 datetime + instrument")
    if expected_adjustflag is not None:
        flags = pd.to_numeric(frame["adjustflag"], errors="coerce")
        if flags.isna().any() or set(flags.astype(int)) != {int(expected_adjustflag)}:
            raise DatasetBuildError(
                f"行情复权标记不匹配，期望 adjustflag={expected_adjustflag}"
            )

    lower = pd.Timestamp(start)
    upper = pd.Timestamp(end) + pd.Timedelta(days=1)
    if frame["datetime"].min() < lower or frame["datetime"].max() >= upper:
        raise DatasetBuildError("行情时间超出请求区间")

    minutes = frame["datetime"].dt.hour * 60 + frame["datetime"].dt.minute
    in_session = minutes.between(570, 690) | minutes.between(780, 900)
    if not bool(in_session.all()):
        invalid = frame.loc[~in_session, "datetime"].head(3).astype(str).tolist()
        raise DatasetBuildError(f"存在非A股连续交易时段记录，例如：{invalid}")
    if not bool((frame["datetime"].dt.second == 0).all()):
        raise DatasetBuildError("分钟K线时间戳包含非零秒数")

    if (frame[["open", "high", "low", "close"]] <= 0).any().any():
        raise DatasetBuildError("OHLC 价格必须为正数")
    if (frame[["volume", "amount"]] < 0).any().any():
        raise DatasetBuildError("成交量或成交额不能为负数")
    if (
        (frame["low"] > frame[["open", "close", "high"]].min(axis=1)).any()
        or (frame["high"] < frame[["open", "close", "low"]].max(axis=1)).any()
    ):
        raise DatasetBuildError("OHLC 高低价关系不合理")


def load_or_download_month(
    session: BaoStockSession,
    baostock_code: str,
    instrument: str,
    config: DownloadConfig,
    month_start: date,
    month_end: date,
    cache_file: Path,
    force_refresh: bool,
    has_trading_days: bool,
) -> Any:
    if cache_file.exists() and not force_refresh:
        try:
            cached = pd.read_parquet(cache_file)
            validate_normalized_frame(
                cached,
                instrument,
                month_start,
                month_end,
                expected_adjustflag=config.adjustflag,
            )
            if cached.empty and has_trading_days:
                raise DatasetBuildError("包含交易日的月份缓存为空")
            return cached[FINAL_COLUMNS]
        except Exception as exc:
            LOGGER.warning("%s 缓存无效，将重新下载：%s", cache_file.name, exc)

    raw = session.query(
        f"查询 {instrument} {month_start:%Y-%m} {config.frequency}分钟行情",
        lambda: bs.query_history_k_data_plus(
            baostock_code,
            "date,time,code,open,high,low,close,volume,amount,adjustflag",
            start_date=month_start.isoformat(),
            end_date=month_end.isoformat(),
            frequency=str(config.frequency),
            adjustflag=config.adjustflag,
        ),
    )
    normalized = normalize_minute_frame(
        raw,
        baostock_code,
        month_start,
        month_end,
        expected_adjustflag=config.adjustflag,
    )
    if normalized.empty and has_trading_days:
        raise DatasetBuildError(
            f"{instrument} 的 {month_start:%Y-%m} 包含交易日但接口返回空数据"
        )
    atomic_write_parquet(normalized, cache_file)
    return normalized


def validate_period_coverage(
    frame: Any,
    instrument: str,
    start: date,
    end: date,
    trading_dates: set[date],
) -> None:
    """确认每个包含市场交易日的月份都取得了该股票的日内记录。"""

    observed_dates = set(frame["datetime"].dt.date) if not frame.empty else set()
    unexpected_dates = observed_dates.difference(trading_dates)
    if unexpected_dates:
        examples = sorted(unexpected_dates)[:3]
        raise DatasetBuildError(
            f"{instrument} 行情包含交易日历之外的日期，例如：{examples}"
        )

    missing_months: list[str] = []
    for month_start, month_end in iter_month_ranges(start, end):
        market_has_trading_days = any(
            month_start <= trading_day <= month_end
            for trading_day in trading_dates
        )
        stock_has_records = any(
            month_start <= observed_date <= month_end
            for observed_date in observed_dates
        )
        if market_has_trading_days and not stock_has_records:
            missing_months.append(f"{month_start:%Y-%m}")
    if missing_months:
        raise DatasetBuildError(
            f"{instrument} 以下含交易日月份没有日内数据："
            + ", ".join(missing_months)
        )


def load_or_download_period(
    session: BaoStockSession,
    baostock_code: str,
    instrument: str,
    config: DownloadConfig,
    start: date,
    end: date,
    cache_file: Path,
    force_refresh: bool,
    trading_dates: set[date],
) -> Any:
    """一次请求完整行情区间，并依靠 Baostock 自动分页取得全部记录。"""

    if cache_file.exists() and not force_refresh:
        try:
            cached = pd.read_parquet(cache_file)
            validate_normalized_frame(
                cached,
                instrument,
                start,
                end,
                expected_adjustflag=config.adjustflag,
            )
            validate_period_coverage(
                cached, instrument, start, end, trading_dates
            )
            return cached[FINAL_COLUMNS]
        except Exception as exc:
            LOGGER.warning("%s 缓存无效，将重新下载：%s", cache_file.name, exc)

    raw = session.query(
        (
            f"查询 {instrument} {start:%Y-%m-%d} 至 {end:%Y-%m-%d} "
            f"{config.frequency}分钟行情"
        ),
        lambda: bs.query_history_k_data_plus(
            baostock_code,
            "date,time,code,open,high,low,close,volume,amount,adjustflag",
            start_date=start.isoformat(),
            end_date=end.isoformat(),
            frequency=str(config.frequency),
            adjustflag=config.adjustflag,
        ),
    )
    normalized = normalize_minute_frame(
        raw,
        baostock_code,
        start,
        end,
        expected_adjustflag=config.adjustflag,
    )
    if normalized.empty:
        raise DatasetBuildError(f"{instrument} 在行情期内没有日内数据")
    validate_period_coverage(
        normalized, instrument, start, end, trading_dates
    )
    atomic_write_parquet(normalized, cache_file)
    return normalized


def download_stock_intraday(
    session: BaoStockSession,
    ranking_row: Any,
    config: DownloadConfig,
    cache_dir: Path,
    force_refresh: bool,
    trading_dates: set[date],
) -> Any:
    start = parse_iso_date(config.data_start, "data_start")
    end = parse_iso_date(config.data_end, "data_end")
    cache_file = (
        cache_dir
        / ranking_row.instrument
        / f"{start:%Y%m%d}_{end:%Y%m%d}.parquet"
    )
    combined = load_or_download_period(
        session=session,
        baostock_code=ranking_row.baostock_code,
        instrument=ranking_row.instrument,
        config=config,
        start=start,
        end=end,
        cache_file=cache_file,
        force_refresh=force_refresh,
        trading_dates=trading_dates,
    )
    combined = combined.sort_values(["datetime", "instrument"]).reset_index(drop=True)
    validate_normalized_frame(
        combined,
        ranking_row.instrument,
        start,
        end,
        expected_adjustflag=config.adjustflag,
    )
    return combined


def config_cache_key(config: DownloadConfig) -> str:
    cache_config = asdict(config)
    # top_n 只决定最终截取多少只股票，不改变候选池、流动性或行情请求。
    # 将其排除后，调整目标数量时可安全复用已经完成的下载缓存。
    cache_config.pop("top_n", None)
    encoded = json.dumps(cache_config, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:12]


def period_label(config: DownloadConfig) -> str:
    start = parse_iso_date(config.data_start, "data_start")
    end = parse_iso_date(config.data_end, "data_end")
    if start.year == end.year and start.month == 1 and start.day == 1 and end.month == 12 and end.day == 31:
        return str(start.year)
    return f"{start:%Y%m%d}_{end:%Y%m%d}"


def output_paths(output_dir: Path, config: DownloadConfig) -> dict[str, Path]:
    label = period_label(config)
    stem = f"a_share_{config.frequency}min_top{config.top_n}_{label}"
    return {
        "dataset": output_dir / f"{stem}.parquet",
        "universe": output_dir / (
            f"top{config.top_n}_universe_{config.frequency}min_{label}.csv"
        ),
        "metadata": output_dir / (
            f"run_metadata_{config.frequency}min_top{config.top_n}_{label}.json"
        ),
        "failure": output_dir / "last_failed_run.json",
    }


def build_quality_summary(dataset: Any, config: DownloadConfig) -> dict[str, Any]:
    counts = (
        dataset.assign(trading_date=dataset["datetime"].dt.date)
        .groupby(["instrument", "trading_date"], observed=True)
        .size()
    )
    expected = EXPECTED_BARS_PER_FULL_DAY[config.frequency]
    return {
        "rows": int(len(dataset)),
        "instruments": int(dataset["instrument"].nunique()),
        "datetime_min": dataset["datetime"].min().isoformat(),
        "datetime_max": dataset["datetime"].max().isoformat(),
        "duplicate_keys": int(
            dataset.duplicated(["datetime", "instrument"]).sum()
        ),
        "expected_bars_per_full_day": expected,
        "instrument_days": int(len(counts)),
        "complete_instrument_days": int((counts == expected).sum()),
        "short_instrument_days": int((counts < expected).sum()),
        "overfull_instrument_days": int((counts > expected).sum()),
    }


def run_download(args: argparse.Namespace) -> dict[str, Path]:
    require_dependencies()
    config = build_config(args)
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = output_paths(output_dir, config)

    cache_root = output_dir / "_cache" / config_cache_key(config)
    candidates_cache = cache_root / "hs300_candidates.csv"
    calendar_cache = cache_root / "trade_calendar.csv"
    liquidity_cache = cache_root / "liquidity"
    intraday_cache = cache_root / "intraday"
    liquidity_cache.mkdir(parents=True, exist_ok=True)
    intraday_cache.mkdir(parents=True, exist_ok=True)

    LOGGER.info(
        "目标：沪深300流动性前%d只，%d分钟，%s 至 %s",
        config.top_n,
        config.frequency,
        config.data_start,
        config.data_end,
    )

    all_failures: list[dict[str, str]] = []
    successful_frames: list[Any] = []
    universe_rows: list[dict[str, Any]] = []

    with BaoStockSession(
        retries=args.retries,
        retry_wait=args.retry_wait,
        request_delay=args.request_delay,
    ) as session:
        candidates = load_hs300_candidates(
            session, config, candidates_cache, args.force_refresh
        )
        LOGGER.info("取得沪深300候选股 %d 只", len(candidates))
        trading_dates = load_trade_calendar(
            session, config, calendar_cache, args.force_refresh
        )
        LOGGER.info("行情区间包含 %d 个交易日", len(trading_dates))
        ranking, liquidity_failures = rank_candidates(
            session,
            candidates,
            config,
            liquidity_cache,
            args.force_refresh,
        )
        all_failures.extend(liquidity_failures)

        for row in ranking.itertuples(index=False):
            if len(successful_frames) >= config.top_n:
                break
            LOGGER.info(
                "下载候选排名 %d：%s %s",
                row.liquidity_rank,
                row.instrument,
                row.name,
            )
            try:
                stock_frame = download_stock_intraday(
                    session,
                    row,
                    config,
                    intraday_cache,
                    args.force_refresh,
                    trading_dates,
                )
            except Exception as exc:
                LOGGER.error("%s 日内行情下载失败：%s", row.instrument, exc)
                all_failures.append(
                    {
                        "stage": "intraday",
                        "instrument": row.instrument,
                        "error": str(exc),
                    }
                )
                continue

            successful_frames.append(stock_frame)
            universe_rows.append(
                {
                    "dataset_rank": len(successful_frames),
                    "liquidity_rank": int(row.liquidity_rank),
                    "instrument": row.instrument,
                    "baostock_code": row.baostock_code,
                    "name": row.name,
                    "average_daily_amount": float(row.average_daily_amount),
                    "valid_trading_days": int(row.valid_trading_days),
                    "intraday_rows": int(len(stock_frame)),
                    "datetime_min": stock_frame["datetime"].min(),
                    "datetime_max": stock_frame["datetime"].max(),
                }
            )

    if len(successful_frames) != config.top_n:
        raise DatasetBuildError(
            f"最终仅取得 {len(successful_frames)} 只股票，未达到 {config.top_n} 只；"
            "保留缓存后重新运行即可继续。"
        )

    dataset = pd.concat(successful_frames, ignore_index=True)
    dataset = dataset[FINAL_COLUMNS].sort_values(
        ["datetime", "instrument"], ignore_index=True
    )
    start = parse_iso_date(config.data_start, "data_start")
    end = parse_iso_date(config.data_end, "data_end")
    validate_normalized_frame(
        dataset,
        None,
        start,
        end,
        expected_adjustflag=config.adjustflag,
    )
    instrument_count = int(dataset["instrument"].nunique())
    if instrument_count != config.top_n:
        raise DatasetBuildError(
            f"合并后只有 {instrument_count} 只股票，期望 {config.top_n} 只"
        )

    universe = pd.DataFrame(universe_rows).sort_values("dataset_rank")
    quality = build_quality_summary(dataset, config)
    if quality["overfull_instrument_days"]:
        raise DatasetBuildError(
            "存在单日K线数量超过理论值的股票，请检查缓存或源数据"
        )
    if quality["short_instrument_days"]:
        LOGGER.warning(
            "有 %d 个股票交易日少于理论 %d 根K线，通常由停牌或不完整交易日造成",
            quality["short_instrument_days"],
            quality["expected_bars_per_full_day"],
        )

    metadata = {
        "schema_version": 1,
        "created_at": datetime.now(SHANGHAI_TZ).isoformat(),
        "description": "沪深300高流动性股票日内行情长表",
        "configuration": asdict(config),
        "liquidity_definition": (
            "筛选期内 tradestatus=1 且 amount>0 的有效交易日平均成交额"
        ),
        "price_adjustment": "前复权（Baostock adjustflag=2）",
        "datetime_timezone": "Asia/Shanghai local time, timezone-naive",
        "columns": FINAL_COLUMNS,
        "quality": quality,
        "failures_and_fallbacks": all_failures,
        "output": {
            "dataset": str(paths["dataset"]),
            "universe": str(paths["universe"]),
        },
    }

    atomic_write_parquet(dataset, paths["dataset"])
    atomic_write_csv(universe, paths["universe"])
    atomic_write_json(metadata, paths["metadata"])
    if paths["failure"].exists():
        paths["failure"].unlink()
    LOGGER.info("数据集已生成：%s", paths["dataset"])
    LOGGER.info("形状：%d 行，%d 只股票", len(dataset), instrument_count)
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
            "recovery": "修复问题后使用相同命令重跑，程序会复用有效缓存。",
        }
        atomic_write_json(payload, output_dir / "last_failed_run.json")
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
        LOGGER.error("用户中断下载；已有缓存将保留")
        write_failure_record(args, DatasetBuildError("用户中断"))
        return 130
    except Exception as exc:
        LOGGER.error("数据集生成失败：%s", exc)
        write_failure_record(args, exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
