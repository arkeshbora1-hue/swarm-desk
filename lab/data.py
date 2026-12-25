"""Historical bars and funding from Binance's public JSON API. Read-only: no keys, no orders.

The cache holds one file per series and UTC year in data/lab/. A file is written only after
its whole year (or the closed part of the current year) has arrived, and is swapped in
atomically, so parallel processes can share it without locks: every version is complete up to
its own "complete_to". Asking for more years adds files; asking for later bars of the current
year downloads that year again.

    python -m lab.data        # fill the cache for every coin and print the quality checks
"""
from __future__ import annotations

import http.client
import json
import math
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import warnings
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

from market import Candle

SYMBOLS = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT")
INTERVALS = {"4h": 4 * 3600, "1d": 86400}
CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "lab"
SPOT_URL = "https://api.binance.com/api/v3/klines"
FUNDING_URL = "https://fapi.binance.com/fapi/v1/fundingRate"
USER_AGENT = "trading-lab/1.0"
FORMAT = 1
PAGE = 1000               # the most rows either endpoint returns at once
TIMEOUT_S = 20
TRIES = 5
MAX_WAIT_S = 120          # a longer ban than this is reported instead of waited out
HOUR = 3600
DAY = 86400
BAR_SETTLE_S = 10         # leave the exchange time to publish a bar that has just closed
FUNDING_SETTLE_S = 60


class DataError(Exception):
    """Data could not be downloaded, or was unusable. Nothing is filled in."""


# ---- public functions ----

def load(symbol, interval, start, end) -> list[Candle]:
    """Closed bars with start <= t < end, oldest first. Missing or bad bars are left out."""
    step = _step(interval)
    first, last = _range(start, end)
    bars = {row[0]: row for row in _series(symbol, interval, step, first, last) if _good(row)}
    return [Candle(t / 1000, *bars[t][1:]) for t in sorted(bars)]


def funding(symbol, start, end) -> list[tuple[float, float]]:
    """Perpetual funding as (t, rate), start <= t < end, oldest first.

    t is the exact settlement time, often some milliseconds after the hour. A rate may be
    used only for decisions made at or after its t.
    """
    first, last = _range(start, end)
    rates = {row[0]: row[1] for row in _series(symbol, "funding", HOUR, first, last)}
    return [(t / 1000, rates[t]) for t in sorted(rates)]


def quality(symbol, interval, start, end) -> dict:
    """Counts of what is wrong with a range. Times are epoch seconds of bar opens.

    missing counts expected bars that load() does not return, so a bad bar is also missing.
    gaps lists each run of them as (first missing t, number of bars).
    """
    step = _step(interval)
    first, last = _range(start, end)
    rows = _series(symbol, interval, step, first, last)
    times = [row[0] for row in rows]
    good = {row[0] for row in rows if _good(row)}
    stop = min(last, _closed_until(step, BAR_SETTLE_S))
    expected = range(math.ceil(first / step) * step, math.ceil(stop / step) * step, step)
    gaps = []
    for t in expected:
        if t * 1000 in good:
            continue
        if gaps and gaps[-1][0] + gaps[-1][1] * step == t:
            gaps[-1] = (gaps[-1][0], gaps[-1][1] + 1)
        else:
            gaps.append((t, 1))
    result = {
        "symbol": symbol, "interval": interval, "start": first, "end": last,
        "expected": len(expected), "bars": len(good),
        "first": min(good) / 1000 if good else None,
        "last": max(good) / 1000 if good else None,
        "missing": sum(n for _, n in gaps), "gaps": gaps,
        "duplicates": len(times) - len(set(times)),
        "bad_bars": sum(not _good(row) for row in rows),
        "misaligned": sum(t % (step * 1000) != 0 for t in set(times)),
        "zero_volume": len({row[0] for row in rows if _good(row) and row[5] == 0}),
    }
    result["ok"] = bool(good) and not any(
        result[k] for k in ("missing", "duplicates", "bad_bars", "misaligned", "zero_volume"))
    return result


# ---- arguments ----

def _step(interval):
    if interval not in INTERVALS:
        raise ValueError(f"interval must be one of {', '.join(INTERVALS)}, not {interval!r}")
    return INTERVALS[interval]


def _epoch(x):
    if isinstance(x, str):
        return datetime.strptime(x, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp()
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
        raise ValueError(f"expected 'YYYY-MM-DD' or epoch seconds, not {x!r}")
    if x > 1e11:
        raise ValueError(f"{x!r} looks like milliseconds; pass epoch seconds")
    return x


def _range(start, end):
    start, end = _epoch(start), _epoch(end)
    if start <= 0 or end <= start:
        raise ValueError("start must be after 1970 and before end")
    return start, end


def _good(row):
    _, o, h, l, c, v = row
    return l > 0 and v >= 0 and l <= min(o, c) and max(o, c) <= h


# ---- cache ----

def _now():
    return time.time()


def _closed_until(step, settle):
    return math.floor((_now() - settle) / step) * step


def _year_start(year):
    return int(datetime(year, 1, 1, tzinfo=timezone.utc).timestamp())


def _series(symbol, kind, step, start, end):
    """Cached rows [ms, ...] with start <= t < end, downloading the years that are not there."""
    if not isinstance(symbol, str) or not re.fullmatch(r"[A-Z0-9]{2,20}", symbol):
        raise ValueError(f"bad symbol {symbol!r}")
    settle = FUNDING_SETTLE_S if kind == "funding" else BAR_SETTLE_S
    closed = _closed_until(step, settle)
    rows = []
    year = datetime.fromtimestamp(start, timezone.utc).year
    while _year_start(year) < min(end, closed):
        needed = min(_year_start(year + 1), math.ceil(end / step) * step, closed)
        path = CACHE_DIR / f"{symbol}_{kind}_{year}.json"
        saved = _read(path, symbol, kind, year)
        if saved is None or saved["complete_to"] < needed:
            saved = _download(symbol, kind, step, year, settle)
            _write(path, saved)
        rows += saved["rows"]
        year += 1
    return [row for row in rows if start * 1000 <= row[0] < end * 1000]


def _patiently(action):
    """Windows refuses to open or replace a file for a moment while another process has it."""
    for attempt in range(50):
        try:
            return action()
        except PermissionError:
            if attempt == 49:
                raise
            time.sleep(0.05)


def _read(path, symbol, kind, year):
    """The saved year, or None if it is absent, damaged or not what its name says."""
    try:
        saved = json.loads(_patiently(path.read_bytes))
        width = 2 if kind == "funding" else 6
        sound = (
            [saved[k] for k in ("format", "symbol", "kind", "year")] == [FORMAT, symbol, kind, year]
            and saved["count"] == len(saved["rows"])
            and isinstance(saved["complete_to"], (int, float))
            and all(len(r) == width and all(type(x) in (int, float) and math.isfinite(x) for x in r)
                    for r in saved["rows"]))
    except (OSError, ValueError, KeyError, TypeError, RecursionError):
        return None
    return saved if sound else None


def _write(path, saved):
    temp = path.with_name(f"{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(temp, "w", encoding="utf-8") as f:
            json.dump(saved, f, separators=(",", ":"), allow_nan=False)
            f.flush()
            os.fsync(f.fileno())
        _patiently(lambda: os.replace(temp, path))
    except OSError as e:      # the data is good, only the cache is not
        warnings.warn(f"could not save {path.name}: {e}")
        try:
            temp.unlink(missing_ok=True)
        except OSError:
            pass


# ---- download ----

def _download(symbol, kind, step, year, settle):
    """One whole UTC year, or its closed part. Raises DataError rather than return a part."""
    begin, stop = _year_start(year) * 1000, _year_start(year + 1) * 1000
    is_funding = kind == "funding"
    rows, cursor, server = [], begin, None
    while cursor < stop:
        params = {"symbol": symbol, "startTime": cursor, "endTime": stop - 1, "limit": PAGE}
        if not is_funding:
            params["interval"] = kind
        page, now = _get_json(FUNDING_URL if is_funding else SPOT_URL, params)
        # The earliest clock counts: a bar closed at the first page is closed at every page.
        server = now if server is None else min(server, now)
        if not isinstance(page, list):
            raise DataError(f"Binance sent no list of rows for {symbol} {kind} {year}")
        if not page:
            break
        parsed = [_parse_funding(r, symbol) if is_funding else _parse_bar(r) for r in page]
        times = [r[0] for r in parsed]
        if times != sorted(times) or times[0] < cursor or times[-1] >= stop:
            raise DataError(f"Binance sent rows out of order or range for {symbol} {kind} {year}")
        rows += parsed
        # A short page is not taken as the end; only an empty one or the end of the year is.
        cursor = times[-1] + 1 if is_funding else max(times[-1] + 1, (times[-1] // 1000 + step) * 1000)
    if is_funding:
        rows = [r for r in rows if r[0] <= server * 1000]
    else:
        rows = [r for r in rows if r[0] + step * 1000 <= server * 1000]
    complete_to = min(stop // 1000, math.floor((server - settle) / step) * step)
    if not is_funding and server < stop / 1000 + DAY:
        # Bars at the live end may only be late, so do not record them as missing for good.
        complete_to = min(complete_to, rows[-1][0] // 1000 + step if rows else begin // 1000)
    return {"format": FORMAT, "symbol": symbol, "kind": kind, "year": year,
            "complete_to": complete_to, "count": len(rows), "rows": rows}


def _finite(x):
    x = float(x)
    if not math.isfinite(x):
        raise ValueError("not finite")
    return x


def _parse_bar(row):
    try:
        return [int(row[0]), *(_finite(x) for x in row[1:6])] if len(row) >= 6 else _unusable(row)
    except (TypeError, ValueError, KeyError, OverflowError):
        _unusable(row)


def _parse_funding(row, symbol):
    try:
        if row["symbol"] != symbol:
            _unusable(row)
        return [int(row["fundingTime"]), _finite(row["fundingRate"])]
    except (TypeError, ValueError, KeyError, OverflowError):
        _unusable(row)


def _unusable(row):
    raise DataError("Binance sent an unreadable row")


def _get_json(url, params):
    """(payload, exchange time). Waits out rate limits and retries passing failures."""
    host = urllib.parse.urlsplit(url).hostname
    request = urllib.request.Request(url + "?" + urllib.parse.urlencode(params),
                                     headers={"User-Agent": USER_AGENT})
    for attempt in range(1, TRIES + 1):
        cause = None
        wait = 2 ** (attempt - 1)
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:
                return json.loads(response.read()), _server_time(response.headers)
        except urllib.error.HTTPError as e:
            cause, problem = e, f"{host} returned HTTP {e.code}"
            limited = e.code in (418, 429)
            if limited:
                wait = _retry_after(e.headers)
                problem += f" (rate limited, wait {wait:.0f} s)"
            e.close()
            if not limited and e.code < 500:
                if e.code in (403, 451):
                    problem += " (this network or country is refused)"
                raise DataError(problem) from e
        except (OSError, http.client.HTTPException) as e:      # includes URLError, timeouts
            cause, problem = e, f"cannot reach {host}: {getattr(e, 'reason', None) or type(e).__name__}"
        except (ValueError, RecursionError) as e:
            cause, problem = e, f"{host} sent unreadable data"
        if attempt == TRIES or wait > MAX_WAIT_S:
            raise DataError(problem) from cause
        time.sleep(wait)


def _retry_after(headers):
    try:
        wait = float(headers["Retry-After"])
        return max(1.0, wait) if math.isfinite(wait) else 60.0
    except (TypeError, ValueError, KeyError):
        return 60.0


def _server_time(headers):
    """The exchange's clock, so a wrong PC clock cannot make an open bar look closed."""
    try:
        return parsedate_to_datetime(headers["Date"]).timestamp()
    except (TypeError, ValueError, KeyError):
        return _now()


# ---- fill the cache ----

def main(start="2021-01-01", end="2026-12-25"):
    """Prints counts and dates only: no prices, rates or returns."""
    def day(t):
        return datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%d %H:%M") if t else "-"
    for symbol in SYMBOLS:
        for interval in INTERVALS:
            q = quality(symbol, interval, start, end)
            print(symbol, interval, *(f"{k}={q[k]}" for k in (
                "bars", "expected", "missing", "duplicates", "bad_bars", "misaligned",
                "zero_volume")), "first", day(q["first"]), "last", day(q["last"]), flush=True)
            for t, n in q["gaps"]:
                print("   gap", day(t), "bars", n)
        rates = funding(symbol, start, end)
        times = [t for t, _ in rates]
        steps = {}
        for a, b in zip(times, times[1:]):
            hours = round((b - a) / HOUR, 2)
            steps[hours] = steps.get(hours, 0) + 1
        print(symbol, "funding", len(rates), "first", day(times[0] if times else None), "last",
              day(times[-1] if times else None), "hours between:", steps, flush=True)


if __name__ == "__main__":
    main()
