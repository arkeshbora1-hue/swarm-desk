import json
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

from broker import PaperBroker
from market import Candle, Quote
from server import SYMBOLS, BadRequest, Desk, make_handler
from swarm import Decision, Swarm


class FakeFeed:
    def __init__(self, clock):
        self.clock, self.price, self.ok = clock, 100.0, True

    def quotes(self):
        return {s: Quote(s, self.price, self.price, self.clock()) for s in SYMBOLS}

    def candles(self, symbol):
        last = self.clock() // 60 * 60 - 60
        return [Candle(last - 60 * i, 100, 101, 99, 100, 5) for i in range(299, -1, -1)]

    def status(self):
        return {"connected": self.ok, "last_update": self.clock(), "error": None, "source": "Fake"}


class ScriptedSwarm(Swarm):
    plan = ("BUY", 0.2)
    calls = 0

    def decide(self, candles, weights):
        self.calls += 1
        action, target = self.plan
        return {s: Decision(s, 0.5, target, action, "scripted", []) for s in candles}


class DeskTest(unittest.TestCase):
    def setUp(self):
        self.now = 1_800_000_030.0
        clock = lambda: self.now
        self.feed = FakeFeed(clock)
        self.swarm = ScriptedSwarm(SYMBOLS)
        self.desk = Desk(self.feed, PaperBroker(clock=clock), self.swarm, clock=clock)

    def held(self):
        return len(self.desk.broker.snapshot()["positions"])

    def test_paused_decides_but_never_trades(self):
        self.desk.tick()
        self.assertEqual(len(self.desk.decisions), 4)
        self.assertEqual(self.held(), 0)

    def test_start_trades_once_per_bar(self):
        self.desk.control({"action": "start"})
        self.desk.tick()
        self.desk.tick()
        self.assertEqual(self.swarm.calls, 1)
        self.assertGreater(self.held(), 0)
        self.now += 60
        self.desk.tick()
        self.assertEqual(self.swarm.calls, 2)

    def test_hold_places_no_order(self):
        self.swarm.plan = ("HOLD", 0.0)
        self.desk.control({"action": "order", "symbol": "BTCUSDT", "side": "BUY", "usd": 5000})
        self.desk.control({"action": "start"})
        self.desk.tick()
        self.assertEqual(self.held(), 1)

    def test_no_trading_when_feed_lost(self):
        self.desk.control({"action": "start"})
        self.feed.ok = False
        self.desk.tick()
        self.assertEqual(self.held(), 0)

    def test_crash_halts_sells_and_blocks_start(self):
        self.desk.control({"action": "start"})
        self.desk.tick()
        self.feed.price = 80.0
        self.now += 2
        self.desk.tick()
        self.assertTrue(self.desk.broker.snapshot()["halted"])
        self.assertFalse(self.desk.running)
        self.assertEqual(self.held(), 0)
        with self.assertRaises(BadRequest):
            self.desk.control({"action": "start"})
        self.desk.control({"action": "resume"})
        self.now += 2
        self.desk.tick()
        self.assertFalse(self.desk.broker.snapshot()["halted"])

    def test_bad_orders_rejected(self):
        for usd in (0, -5, float("nan"), float("inf"), True, "100", None):
            with self.assertRaises(BadRequest):
                self.desk.control({"action": "order", "symbol": "BTCUSDT", "side": "BUY", "usd": usd})
        self.assertEqual(self.held(), 0)

    def test_http_access_rules(self):
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), lambda *a: None)
        port = httpd.server_address[1]
        httpd.RequestHandlerClass = make_handler(self.desk, port)
        threading.Thread(target=httpd.serve_forever, daemon=True).start()
        self.addCleanup(httpd.server_close)
        self.addCleanup(httpd.shutdown)
        base = f"http://127.0.0.1:{port}"

        def post(headers, body=b'{"action":"start"}'):
            req = urllib.request.Request(base + "/api/control", body, headers)
            try:
                with urllib.request.urlopen(req) as r:
                    return r.status
            except urllib.error.HTTPError as e:
                e.close()
                return e.code

        js = {"Content-Type": "application/json"}
        self.assertEqual(post({**js, "Origin": "https://evil.example"}), 403)
        self.assertEqual(post({**js, "Host": "evil.example"}), 403)
        self.assertEqual(post({"Content-Type": "text/plain"}), 415)
        self.assertEqual(post(js, b"[1]"), 400)
        self.assertFalse(self.desk.running)
        self.assertEqual(post({**js, "Origin": base}), 200)
        self.assertTrue(self.desk.running)
        self.desk.tick()
        with urllib.request.urlopen(base + "/api/state") as r:
            self.assertEqual(json.load(r)["mode"], "PAPER")


if __name__ == "__main__":
    unittest.main()
