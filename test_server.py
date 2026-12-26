import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

from broker import PaperBroker
from market import Candle, Quote
from server import SYMBOLS, BadRequest, Desk, Server, Store, make_handler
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


class SavedAccount(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "data" / "desk.json"
        self.now = 1_800_000_030.0
        self.feed = FakeFeed(lambda: self.now)

    def open(self, running=False, cash=100_000):
        clock = lambda: self.now
        return Desk(self.feed, PaperBroker(cash=cash, clock=clock), ScriptedSwarm(SYMBOLS),
                    running=running, clock=clock, store=Store(self.path))

    def traded(self):
        desk = self.open(running=True)
        desk.tick()
        desk.save(force=False)          # what run() does after each tick
        self.assertEqual(len(desk.broker.snapshot()["positions"]), 4)
        return desk

    def test_a_killed_desk_carries_on(self):
        one = self.traded()
        one.control({"action": "agent", "name": "Trend", "enabled": False})
        self.now += 600
        two = self.open(cash=5)
        self.assertEqual(two.broker.dump(), one.broker.dump())
        self.assertEqual(two.broker.snapshot(), one.broker.snapshot())
        self.assertTrue(two.running)
        self.assertFalse(two.swarm.enabled["Trend"])
        self.assertIn("after 10 min away", two.log[0]["text"])
        self.assertEqual(list(two.log)[1:], list(one.log))
        two.control({"action": "order", "symbol": "BTCUSDT", "side": "SELL", "usd": 100})
        ids = [o["id"] for o in two.broker.snapshot()["orders"]]
        self.assertEqual(ids, sorted(set(ids), reverse=True))

    def test_pause_and_reset_are_remembered(self):
        self.traded().control({"action": "pause"})
        self.assertFalse(self.open(running=True).running)
        self.open().control({"action": "reset"})
        after = self.open(running=True)
        self.assertFalse(after.running)
        self.assertEqual(after.broker.snapshot()["equity"], 100_000)
        self.assertEqual(after.broker.snapshot()["orders"], [])

    def test_a_fall_while_closed_still_halts(self):
        self.traded()
        self.now += 60
        self.feed.price = 80.0
        desk = self.open()
        desk.tick()
        self.assertTrue(desk.broker.snapshot()["halted"])
        self.assertFalse(desk.running)
        self.assertTrue(self.open().broker.snapshot()["halted"] is False)   # not saved until run()
        desk.save(force=False)
        self.assertTrue(self.open().broker.snapshot()["halted"])

    def test_quiet_ticks_are_saved_every_30_seconds(self):
        desk = self.traded()
        before = self.path.read_bytes()
        self.now += 29
        desk.broker.mark(self.feed.quotes())
        desk.save(force=False)
        self.assertEqual(self.path.read_bytes(), before)
        self.now += 1
        desk.save(force=False)
        self.assertNotEqual(self.path.read_bytes(), before)

    def test_a_damaged_file_is_kept_and_the_new_account_is_paused(self):
        self.traded()
        good = self.path.read_bytes()
        state = json.loads(good)["state"]
        state["account"]["cash"] = "NaN"
        wrong = json.dumps({"format": 1, "sha256": Store._digest(state), "state": state}).encode()
        for n, bad in enumerate((b"", good[:500], good.replace(b'"running": true', b'"running": false'),
                                 wrong, b"[]")):
            with self.subTest(n):
                self.now += 5
                self.path.write_bytes(bad)
                desk = self.open(running=True)
                self.assertFalse(desk.running)
                self.assertEqual(desk.log[0]["level"], "warn")
                self.assertEqual(desk.broker.snapshot()["equity"], 100_000)
                kept = self.path.with_name(f"desk.damaged-{int(self.now)}.json")
                self.assertEqual(kept.read_bytes(), bad)

    def test_a_failed_save_warns_once_and_recovers(self):
        desk = self.traded()
        write, desk.store.write = desk.store.write, lambda state: (_ for _ in ()).throw(OSError("full"))
        desk.save(), desk.save()
        self.assertEqual(sum("could not be saved" in x["text"] for x in desk.log), 1)
        desk.store.write = write
        desk.save()
        self.assertIn("saved again", desk.log[0]["text"])

    def test_two_desks_cannot_share_a_port(self):
        one = Server(("127.0.0.1", 0), None)
        self.addCleanup(one.server_close)
        with self.assertRaises(OSError):
            Server(one.server_address, None).server_close()


if __name__ == "__main__":
    unittest.main()
