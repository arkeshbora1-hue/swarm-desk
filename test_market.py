import http.client
import io
import json
import threading
import time
import unittest
import urllib.error
from email.message import Message
from email.utils import formatdate
from unittest.mock import patch

import market
from market import Candle, MarketError, MarketFeed, fetch_candles, fetch_quotes

NOW = 1_700_000_040.0 // 60 * 60 + 30   # half way through a minute
OPEN = NOW - 30                         # open time of the still-open bar


class Response(io.BytesIO):
    def __init__(self, payload, now=NOW):
        super().__init__(payload if isinstance(payload, bytes) else json.dumps(payload).encode())
        self.headers = Message()
        self.headers["Date"] = formatdate(now, usegmt=True)


def kline(t, close="100.5"):
    return [int(t * 1000), "100", "101", "99", close, "5", int(t * 1000) + 59_999, "0", 1, "0", "0", "0"]


def book(symbol, bid="100", ask="101"):
    return {"symbol": symbol, "bidPrice": bid, "bidQty": "1", "askPrice": ask, "askQty": "1"}


def net(*a, **k):
    return patch("market.urllib.request.urlopen", *a, **k)


def bar(t):
    return Candle(t, 100, 101, 99, 100.5, 5)


class Fetch(unittest.TestCase):
    def test_open_bar_dropped_and_sorted(self):
        rows = [kline(OPEN), kline(OPEN - 120), kline(OPEN - 60)]
        with net(return_value=Response(rows)):
            self.assertEqual([c.t for c in fetch_candles("BTCUSDT")], [OPEN - 120, OPEN - 60])

    def test_exchange_clock_decides_not_the_pc_clock(self):
        with net(return_value=Response([kline(OPEN - 60), kline(OPEN)])), \
                patch("market.time.time", return_value=NOW + 3600):
            self.assertEqual([c.t for c in fetch_candles("BTCUSDT")], [OPEN - 60])

    def test_newest_row_kept_when_it_is_closed(self):
        with net(return_value=Response([kline(OPEN - 60)])):
            self.assertEqual(len(fetch_candles("BTCUSDT")), 1)

    def test_limit_counts_closed_bars(self):
        rows = [kline(OPEN - 60 * i) for i in range(4, -1, -1)]
        with net(return_value=Response(rows)) as m:
            self.assertEqual([c.t for c in fetch_candles("BTCUSDT", 3)], [OPEN - 180, OPEN - 120, OPEN - 60])
        self.assertIn("limit=4", m.call_args.args[0].full_url)
        self.assertEqual(m.call_args.kwargs["timeout"], market.TIMEOUT_S)

    def test_bad_rows_skipped(self):
        rows = [kline(OPEN - 60), kline(OPEN - 120, "NaN"), kline(OPEN - 180, "-1"),
                kline(OPEN - 240, "500"), ["x"], None, kline(OPEN - 300, None)]
        with net(return_value=Response(rows)):
            self.assertEqual([c.t for c in fetch_candles("BTCUSDT")], [OPEN - 60])

    def test_unusable_payloads_raise_market_error(self):
        for payload in (b"<html>", b"", b"\xff\xfe", {"code": -1}, None, [None], [[1, 2]]):
            with self.subTest(payload=payload), net(return_value=Response(payload)):
                self.assertRaises(MarketError, fetch_candles, "BTCUSDT")
            with self.subTest(quotes=payload), net(return_value=Response(payload)):
                self.assertRaises(MarketError, fetch_quotes, ["BTCUSDT"])

    def test_network_failures_raise_market_error(self):
        for err in (urllib.error.URLError("down"), TimeoutError(), ConnectionResetError(),
                    http.client.IncompleteRead(b"")):
            with self.subTest(err=err), net(side_effect=err):
                self.assertRaises(MarketError, fetch_quotes, ["BTCUSDT"])

    def test_rate_limit_carries_retry_after(self):
        headers = Message()
        headers["Retry-After"] = "120"
        err = urllib.error.HTTPError("u", 429, "slow down", headers, io.BytesIO())
        with net(side_effect=err), self.assertRaises(MarketError) as caught:
            fetch_quotes(["BTCUSDT"])
        self.assertEqual(caught.exception.retry_after, 120)

    def test_quotes_drop_bad_rows(self):
        rows = [book("A"), book("B", "102", "101"), book("C", "0"), book("D", "nan"), book("Z"), 7]
        with net(return_value=Response(rows)):
            quotes = fetch_quotes(["A", "B", "C", "D"])
        self.assertEqual(list(quotes), ["A"])
        self.assertEqual(quotes["A"].mid, 100.5)


class Feed(unittest.TestCase):
    def setUp(self):
        self.feed = MarketFeed(["A", "B"], poll_s=0.01)
        self.addCleanup(self.feed.stop)

    def wait_for(self, check):
        end = time.time() + 5
        while not check():
            self.assertLess(time.time(), end, "timed out")
            time.sleep(0.005)

    def test_status_before_first_quote(self):
        self.assertEqual(self.feed.status(), {"connected": False, "last_update": None,
                                              "error": None, "source": "Binance"})

    def test_goes_stale_after_ten_seconds(self):
        with net(return_value=Response([book("A"), book("B")])), patch("market.time.time", return_value=NOW):
            self.feed._poll_quotes(threading.Event())
        for age, connected in ((9.9, True), (10.1, False)):
            with patch("market.time.time", return_value=NOW + age):
                self.assertIs(self.feed.status()["connected"], connected)

    def test_bad_symbol_keeps_its_old_quote_and_timestamp(self):
        for rows, now in (([book("A"), book("B")], NOW), ([book("A", "50", "51"), book("B", "x")], NOW + 5)):
            with net(return_value=Response(rows)), patch("market.time.time", return_value=now):
                error = self.feed._poll_quotes(threading.Event())
        self.assertEqual((self.feed.quotes()["A"].bid, self.feed.quotes()["B"].bid), (50, 100))
        self.assertEqual(self.feed.quotes()["B"].ts, NOW)
        self.assertIn("B", error)

    def test_returns_copies(self):
        self.feed._candles["A"] = [bar(60)]
        self.feed.candles("A").clear()
        self.feed.quotes()["X"] = 1
        self.assertEqual((len(self.feed.candles("A")), self.feed.quotes()), (1, {}))
        self.assertEqual(self.feed.candles("unknown"), [])

    def test_survives_outage_then_recovers_and_stops(self):
        down = threading.Event()

        def exchange(request, timeout):
            if down.is_set():
                raise urllib.error.URLError("down")
            if "klines" in request.full_url:
                minute = time.time() // 60 * 60
                return Response([kline(minute - 60), kline(minute)], time.time())
            return Response([book("A"), book("B")], time.time())

        with net(side_effect=exchange), patch("market.MAX_BACKOFF_S", 0.05):
            self.feed.start()
            self.feed.start()       # second call does nothing
            self.assertEqual(sum(t.name.startswith("market-") for t in threading.enumerate()), 2)
            self.wait_for(lambda: self.feed.quotes() and self.feed.candles("B"))
            down.set()
            self.wait_for(lambda: self.feed.status()["error"])
            time.sleep(0.05)
            frozen = self.feed.quotes()
            time.sleep(0.1)
            self.assertEqual(self.feed.quotes(), frozen)    # nothing invented
            down.clear()
            self.wait_for(lambda: self.feed.quotes() != frozen and not self.feed.status()["error"])
            threads = list(self.feed._threads)
            self.feed.stop()
        self.assertFalse(any(t.is_alive() for t in threads))

    def test_unexpected_exception_does_not_kill_the_thread(self):
        with patch("market.fetch_quotes", side_effect=RuntimeError("bug")) as m, \
                patch("market.fetch_candles", return_value=[]), patch("market.MAX_BACKOFF_S", 0.02):
            self.feed.start()
            self.wait_for(lambda: m.call_count >= 3)
            self.feed.stop()

    def test_rate_limit_silences_both_threads(self):
        with patch("market.fetch_quotes", side_effect=MarketError("429", 60)) as q, \
                patch("market.fetch_candles", side_effect=MarketError("429", 60)) as c:
            self.feed.start()
            time.sleep(0.2)
            began = time.time()
            self.feed.stop()
        self.assertLessEqual(q.call_count, 1)
        self.assertLessEqual(c.call_count, 1)
        self.assertLess(time.time() - began, 1)

    def test_late_reply_after_stop_is_discarded(self):
        stop = threading.Event()
        stop.set()
        with net(return_value=Response([book("A")])):
            self.feed._poll_quotes(stop)
        self.assertEqual(self.feed.quotes(), {})

    def test_backoff_is_capped(self):
        waits = [market._backoff(1.5, n) for n in range(1, 2000)]
        self.assertEqual((waits[0], waits[1], max(waits)), (3, 6, 30))

    def test_candles_fetched_once_per_minute(self):
        def fetch(symbol, limit):
            return [bar(OPEN - 60)]
        with patch("market.fetch_candles", side_effect=fetch) as m, \
                patch("market.time.time", return_value=NOW) as clock:
            for _ in range(5):
                self.feed._poll_candles(threading.Event())
            self.assertEqual(m.call_count, 2)       # one per symbol
            clock.return_value = OPEN + 61          # new minute, but not settled yet
            self.feed._poll_candles(threading.Event())
            self.assertEqual(m.call_count, 2)
            clock.return_value = OPEN + 63          # bar never appears: bounded retries
            for _ in range(9):
                self.feed._poll_candles(threading.Event())
            self.assertEqual(m.call_count, 2 + 2 * market.TRIES_PER_BAR)

    def test_gap_after_outage_is_filled(self):
        self.feed._candles["A"] = [bar(OPEN - 60 * i) for i in range(30, 20, -1)]
        self.feed._candles["B"] = [bar(OPEN - 180), bar(OPEN - 60)]     # hole in the middle

        def fetch(symbol, limit):
            return [bar(OPEN - 60 * i) for i in range(limit, 0, -1)]
        with patch("market.fetch_candles", side_effect=fetch) as m, patch("market.time.time", return_value=NOW):
            self.feed._poll_candles(threading.Event())
        self.assertLess(m.call_args_list[0].args[1], 30)
        for s, n in (("A", 30), ("B", 3)):
            self.assertEqual([c.t for c in self.feed.candles(s)], [OPEN - 60 * i for i in range(n, 0, -1)])

    def test_history_capped(self):
        self.assertEqual(len(market._merge([bar(60 * i) for i in range(1, 600)], [bar(60 * 600)])), 500)

    def test_one_failing_symbol_does_not_block_the_other(self):
        def fetch(symbol, limit):
            if symbol == "A":
                raise MarketError("bad")
            return [bar(OPEN - 60)]
        with patch("market.fetch_candles", side_effect=fetch), self.assertRaises(MarketError):
            self.feed._poll_candles(threading.Event())
        self.assertEqual(len(self.feed.candles("B")), 1)


if __name__ == "__main__":
    unittest.main()
