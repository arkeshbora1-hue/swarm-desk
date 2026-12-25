"""The desk inside a web page (Pyodide). index.html fetches prices and passes them in.

The swarm, broker and rules are the same files the local server runs.
"""
import json
import time

import market
from broker import PaperBroker
from server import SYMBOLS, BadRequest, Desk
from swarm import Swarm


class BrowserFeed(market.MarketFeed):
    """MarketFeed without threads or requests: the page delivers each reply as text."""

    def take_quotes(self, text):
        now = time.time()
        fresh = [q for q in (market._parse_quote(r, now) for r in json.loads(text)) if q]
        fresh = {q.symbol: q for q in fresh if q.symbol in self.symbols}
        if not fresh:
            raise market.MarketError("No usable quotes")
        self._quotes.update(fresh)
        self._last_update, self._errors["quotes"] = now, None

    def wanted(self):
        """[[symbol, how many bars to fetch], ...] for symbols that are behind."""
        need = ((s, self._bars_needed(s, market._newest_closed_bar(time.time()))) for s in self.symbols)
        return json.dumps([[s, min(n + 1, 1000)] for s, n in need if n])

    def take_candles(self, symbol, text, exchange_ms):
        bars = [c for c in map(market._parse_candle, json.loads(text)) if c]
        closed = [c for c in bars if c.t + market.BAR_S <= exchange_ms / 1000]
        wanted = market._newest_closed_bar(time.time())
        self._candles[symbol] = market._merge(self._candles[symbol], closed)
        bar, tries = self._tries.get(symbol, (None, 0))
        self._tries[symbol] = (wanted, tries + 1 if bar == wanted else 1)
        self._errors["candles"] = None

    def ready(self):
        return bool(self._quotes) and all(self._candles.values())

    def failed(self, kind, message):
        self._errors[kind] = message


feed = BrowserFeed(SYMBOLS)
desk = Desk(feed, PaperBroker(), Swarm(SYMBOLS), running=True)


def tick():
    try:
        desk.tick()
    except Exception as e:      # as in Desk.run: never trade on through a fault
        desk.running = False
        desk.say("warn", f"Swarm paused after an internal error: {type(e).__name__}: {e}")


def answer(path, symbol, body):
    """[status, JSON text] for one dashboard request."""
    if path == "/api/state":
        return [200, json.dumps(desk.state(), allow_nan=False)]
    if path == "/api/candles" and symbol in SYMBOLS:
        rows = [[c.t, c.o, c.h, c.l, c.c, c.v] for c in feed.candles(symbol)]
        return [200, json.dumps({"symbol": symbol, "candles": rows})]
    if path == "/api/control":
        try:
            return [200, json.dumps({"ok": True, "message": desk.control(json.loads(body))})]
        except (BadRequest, ValueError) as e:
            return [400, json.dumps({"ok": False, "message": str(e)})]
    return [404, json.dumps({"ok": False, "message": "Not found."})]
