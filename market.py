"""Live market data from Binance's public REST API. Read-only: no keys, no orders."""
from __future__ import annotations

import http.client
import json
import math
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from email.utils import parsedate_to_datetime

BASE_URL = "https://api.binance.com/api/v3/"
USER_AGENT = "paper-dashboard/1.0"
TIMEOUT_S = 5
STALE_AFTER_S = 10        # connected turns False past this age
MAX_BACKOFF_S = 30
MAX_BARS = 500
BAR_S = 60
SETTLE_S = 2              # wait this long after a minute ends before asking for its bar
TRIES_PER_BAR = 3         # if the exchange has not published the bar yet


class MarketError(Exception):
    """A request failed or returned something unusable."""

    def __init__(self, message, retry_after=0.0):
        super().__init__(message)
        self.retry_after = retry_after


@dataclass(frozen=True)
class Candle:
    t: float
    o: float
    h: float
    l: float
    c: float
    v: float


@dataclass(frozen=True)
class Quote:
    symbol: str
    bid: float
    ask: float
    ts: float

    @property
    def mid(self) -> float:
        return (self.bid + self.ask) / 2


# ---- requests and parsing ----

def _get_json(path, params):
    """Return (payload, exchange time). Every failure becomes a MarketError."""
    url = BASE_URL + path + "?" + urllib.parse.urlencode(params)
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_S) as response:
            return json.loads(response.read()), _server_time(response.headers)
    except urllib.error.HTTPError as e:
        wait = 0.0
        if e.code in (418, 429):    # rate limited: the exchange says how long to stay away
            wait = _number(e.headers.get("Retry-After") if e.headers else None) or MAX_BACKOFF_S
        e.close()
        raise MarketError(f"Binance returned HTTP {e.code}", wait) from e
    except urllib.error.URLError as e:
        raise MarketError(f"Cannot reach Binance: {e.reason}") from e
    except (OSError, http.client.HTTPException) as e:
        raise MarketError(f"Cannot reach Binance: {type(e).__name__}") from e
    except (ValueError, RecursionError) as e:
        raise MarketError("Binance returned unreadable data") from e


def _server_time(headers):
    """The exchange's clock, so a wrong PC clock cannot make an open bar look closed."""
    try:
        return parsedate_to_datetime(headers["Date"]).timestamp()
    except (TypeError, ValueError, KeyError):
        return time.time()


def _number(x):
    """float(x) if it is a finite number, else None."""
    try:
        x = float(x)
    except (TypeError, ValueError, OverflowError):
        return None
    return x if math.isfinite(x) else None


def _parse_candle(row):
    if not isinstance(row, list) or len(row) < 6:
        return None
    values = [_number(x) for x in row[:6]]
    if None in values:
        return None
    t, o, h, l, c, v = values
    if t <= 0 or l <= 0 or v < 0 or not (l <= min(o, c) and max(o, c) <= h):
        return None
    return Candle(t / 1000, o, h, l, c, v)


def _parse_quote(row, ts):
    if not isinstance(row, dict):
        return None
    bid, ask = _number(row.get("bidPrice")), _number(row.get("askPrice"))
    if bid is None or ask is None or not 0 < bid <= ask:
        return None
    return Quote(row.get("symbol"), bid, ask, ts)


def fetch_candles(symbol, limit=300) -> list[Candle]:
    """Closed 1-minute bars only, oldest first."""
    if limit < 1:
        raise ValueError("limit must be at least 1")
    # One extra, because the newest row is normally the still-open bar.
    rows, now = _get_json("klines", {"symbol": symbol, "interval": "1m",
                                     "limit": min(limit + 1, 1000)})
    if not isinstance(rows, list):
        raise MarketError(f"Unexpected candle data for {symbol}")
    parsed = {c.t: c for c in map(_parse_candle, rows) if c}
    if rows and not parsed:
        raise MarketError(f"No usable candles for {symbol}")
    return [parsed[t] for t in sorted(parsed) if t + BAR_S <= now][-limit:]


def fetch_quotes(symbols) -> dict[str, Quote]:
    """One batched request. Unusable rows are left out, never guessed."""
    rows, _ = _get_json("ticker/bookTicker",
                        {"symbols": json.dumps(list(symbols), separators=(",", ":"))})
    if not isinstance(rows, list):
        raise MarketError("Unexpected quote data")
    ts = time.time()
    quotes = [q for q in (_parse_quote(r, ts) for r in rows) if q and q.symbol in symbols]
    if not quotes:
        raise MarketError("No usable quotes")
    return {q.symbol: q for q in quotes}


# ---- background feed ----

class MarketFeed:
    """Polls quotes and candles on separate threads, so slow candles never delay prices."""

    def __init__(self, symbols, poll_s=1.5):
        self.symbols = list(symbols)
        self.poll_s = poll_s
        self._lock = threading.Lock()
        self._quotes: dict[str, Quote] = {}
        self._candles: dict[str, list[Candle]] = {s: [] for s in self.symbols}
        self._tries: dict[str, tuple[float, int]] = {}  # symbol -> (bar wanted, attempts)
        self._last_update = None
        self._errors: dict[str, str | None] = {"quotes": None, "candles": None}
        self._quiet_until = 0.0     # monotonic; shared by both threads when rate limited
        self._stop = None
        self._threads: list[threading.Thread] = []

    def start(self):
        if self._stop and not self._stop.is_set():
            return
        # Each run has its own stop event, so a late reply from an old run is discarded.
        self._stop = stop = threading.Event()
        self._threads = [
            threading.Thread(target=self._loop, args=(name, step, stop), daemon=True,
                             name=f"market-{name}")
            for name, step in (("quotes", self._poll_quotes), ("candles", self._poll_candles))]
        for thread in self._threads:
            thread.start()

    def stop(self):
        if self._stop:
            self._stop.set()
        for thread in self._threads:
            if thread is not threading.current_thread():
                thread.join(TIMEOUT_S + 1)
        self._threads = []

    def quotes(self) -> dict[str, Quote]:
        with self._lock:
            return dict(self._quotes)

    def candles(self, symbol) -> list[Candle]:
        with self._lock:
            return list(self._candles.get(symbol, ()))

    def status(self) -> dict:
        with self._lock:
            last = self._last_update
            error = self._errors["quotes"] or self._errors["candles"]
        connected = last is not None and time.time() - last <= STALE_AFTER_S
        if not connected and last is not None and not error:
            error = "No recent prices"
        return {"connected": connected, "last_update": last, "error": error, "source": "Binance"}

    # ---- threads ----
    def _loop(self, name, step, stop):
        failures = 0
        while not stop.is_set():
            quiet = self._quiet_until - time.monotonic()
            if quiet > 0:
                stop.wait(min(quiet, 60))
                continue
            try:
                error = step(stop)
                failures, wait = 0, self.poll_s
            except Exception as e:      # whatever goes wrong, the feed must keep trying
                error = str(e) or type(e).__name__
                failures += 1
                wait = _backoff(self.poll_s, failures)
                retry_after = getattr(e, "retry_after", 0)
                if retry_after:
                    self._quiet_until = max(self._quiet_until, time.monotonic() + retry_after)
            with self._lock:
                if not stop.is_set():
                    self._errors[name] = error
            stop.wait(wait)

    def _poll_quotes(self, stop):
        fresh = fetch_quotes(self.symbols)
        with self._lock:
            if stop.is_set():
                return None
            self._quotes.update(fresh)
            self._last_update = max(q.ts for q in fresh.values())
        missing = [s for s in self.symbols if s not in fresh]
        return f"No usable quote for {', '.join(missing)}" if missing else None

    def _poll_candles(self, stop):
        failure = None
        for symbol in self.symbols:
            if stop.is_set():
                return None
            wanted = _newest_closed_bar(time.time())
            limit = self._bars_needed(symbol, wanted)
            if not limit:
                continue
            try:
                fresh = fetch_candles(symbol, limit)
            except MarketError as e:
                if e.retry_after:
                    raise
                failure = failure or e  # one bad symbol must not hold up the others
                continue
            with self._lock:
                if stop.is_set():
                    return None
                self._candles[symbol] = _merge(self._candles[symbol], fresh)
                bar, tries = self._tries.get(symbol, (None, 0))
                self._tries[symbol] = (wanted, tries + 1 if bar == wanted else 1)
        if failure:
            raise failure
        return None

    def _bars_needed(self, symbol, wanted):
        """How many bars to request: 0 if up to date, else enough to cover every gap."""
        with self._lock:
            bars = self._candles[symbol]
            tried_bar, tries = self._tries.get(symbol, (None, 0))
        if tried_bar == wanted and (tries >= TRIES_PER_BAR or bars and bars[-1].t >= wanted):
            return 0
        if not bars:
            return MAX_BARS
        intact = bars[0].t      # last bar before the first gap
        for bar in bars[1:]:
            if bar.t - intact > BAR_S:
                break
            intact = bar.t
        return max(2, min(MAX_BARS, int((wanted - intact) // BAR_S) + 1))


def _backoff(poll_s, failures):
    return min(MAX_BACKOFF_S, max(poll_s, 0.5) * 2 ** min(failures, 10))


def _newest_closed_bar(now):
    return (now - SETTLE_S) // BAR_S * BAR_S - BAR_S


def _merge(old, new):
    bars = {c.t: c for c in old}
    bars.update((c.t, c) for c in new)
    return [bars[t] for t in sorted(bars)][-MAX_BARS:]
