import json
import os
import sys
import tempfile
import threading
import types
import unittest
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest import mock

import alpaca_bot
import backtest
import bot as botmod
import build_retro
from alpaca_bot import ApiError, PaperClient
from bot import Bot, load_state, new_state, save_state, when
from swarm import Decision

T0 = datetime(2026, 12, 1, 10, 2, tzinfo=timezone.utc)


class FakeApi:
    Error = ApiError

    def __init__(self):
        self.t, self.equity, self.held, self.open, self.sent = T0, 100_000.0, {}, [], []
        self.cancelled, self.fail, self.spread, self.quote_age = [], False, 0.0002, 5
        self.lag, self.blocked = 0, False

    def now(self):
        return self.t

    def account(self):
        cash = self.equity - sum(self.held.values())
        return {"equity": str(self.equity), "cash": str(cash), "trading_blocked": self.blocked}

    def positions(self):
        return [{"symbol": k, "qty": str(v / 100), "market_value": str(v)} for k, v in self.held.items()]

    def orders(self, status):
        return self.open

    def get(self, path):
        return {"tradable": True, "min_trade_increment": "0.0001", "min_order_size": "0.0001"}

    def bars(self, coin, timeframe, start, end):
        hour = self.t.replace(minute=0, second=0) - timedelta(hours=self.lag)
        # the last row is the bar still forming
        return [{"t": (hour - timedelta(hours=i)).isoformat(), "o": 100, "h": 101, "l": 99, "c": 100, "v": 1}
                for i in range(5, -1, -1)]

    def latest_quote(self, coin):
        return {"bp": 100, "ap": 100 * (1 + self.spread),
                "t": (self.t - timedelta(seconds=self.quote_age)).isoformat()}

    def order(self, **fields):
        if self.fail:
            raise ApiError("down")
        self.sent.append(fields)

    def cancel(self, order_id):
        self.cancelled.append(order_id)


class PassTest(unittest.TestCase):
    def setUp(self):
        self.api, self.state, self.log = FakeApi(), new_state(), []
        self.bot = Bot(self.api, 60, log=self.log.append)
        self.plan = ("BUY", 0.2)
        self.seen = []

        def decide(bars, weights):
            self.seen.append(bars)
            return {s: Decision(s, 0.5, self.plan[1], self.plan[0], "", ()) for s in bars}
        self.bot.swarm.decide = decide

    def go(self):
        self.bot.run_pass(self.state)

    def test_buys_once_per_bar_with_fixed_id(self):
        self.go()
        self.go()
        self.assertEqual([o["side"] for o in self.api.sent], ["buy"] * 3)
        self.assertEqual(len({o["client_order_id"] for o in self.api.sent}), 3)
        ids = [o["client_order_id"] for o in self.api.sent]
        self.api.sent, self.state = [], new_state()     # a restart that lost its record
        self.go()
        self.assertEqual([o["client_order_id"] for o in self.api.sent], ids)

    def test_unfinished_bar_is_never_used(self):
        self.go()
        for bars in self.seen:
            for rows in bars.values():
                self.assertLessEqual(rows[-1].t + 3600, T0.timestamp())

    def test_total_exposure_and_cash_are_capped(self):
        self.plan = ("BUY", 0.9)
        self.api.held = {"OTHER": 40_000.0}
        self.go()
        spent = sum(float(o["qty"]) * 100 for o in self.api.sent)
        self.assertLessEqual(spent, 40_000)
        self.assertLessEqual(max(float(o["qty"]) * 100 for o in self.api.sent), 25_000)

    def test_sell_uses_exact_holding_and_retries(self):
        self.plan, self.api.held, self.api.fail = ("SELL", 0.0), {"BTCUSD": 12_345.0}, True
        self.bot.swarm.decide = lambda b, w: {s: Decision(
            s, 0, 0, "SELL" if w[s] else "HOLD", "", ()) for s in b}
        self.go()
        self.api.fail = False
        self.go()
        self.assertEqual([(o["symbol"], o["side"], o["qty"]) for o in self.api.sent],
                         [("BTC/USD", "sell", "123.45")])

    def test_open_order_blocks_another(self):
        self.api.open = [{"id": "1", "symbol": "BTC/USD", "side": "buy"}]
        self.go()
        self.assertEqual({o["symbol"] for o in self.api.sent}, {"ETH/USD", "SOL/USD"})

    def test_bad_market_means_no_buy(self):
        for name, value in (("spread", 0.02), ("quote_age", 900), ("lag", 5), ("blocked", True)):
            with self.subTest(name):
                self.setUp()
                setattr(self.api, name, value)
                self.go()
                self.assertEqual(self.api.sent, [])

    def test_daily_stop_sells_then_trades_next_day(self):
        self.go()
        self.api.sent, self.api.equity, self.api.held = [], 96_900.0, {"BTCUSD": 20_000.0}
        self.api.open = [{"id": "7", "symbol": "ETH/USD", "side": "buy"}]
        self.go()
        self.assertEqual([o["side"] for o in self.api.sent], ["sell"])
        self.assertEqual(self.api.cancelled, ["7"])
        self.api.sent, self.api.held, self.api.open = [], {}, []
        self.api.t += timedelta(hours=1)
        self.go()
        self.assertEqual(self.api.sent, [])
        self.api.t += timedelta(days=1)
        self.go()
        self.assertEqual(len(self.api.sent), 3)

    def test_drawdown_halt_survives_restart_and_new_day(self):
        self.state["peak"] = 112_000
        self.go()
        self.assertTrue(self.state["halted"])
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "s.json")
            save_state(path, self.state)
            self.state = load_state(path, T0.timestamp() + 30 * 86400)
        self.api.t += timedelta(days=30)
        self.go()
        self.assertEqual(self.api.sent, [])

    def test_damaged_record_is_not_ignored(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "s.json")
            with open(path, "w") as f:
                f.write("{bad")
            with self.assertRaises(ValueError):
                load_state(path, 0)

    def test_dry_run_sends_nothing(self):
        self.bot.trade = False
        self.go()
        self.state["peak"], self.api.held = 1e9, {"BTCUSD": 5.0}
        self.go()
        self.assertEqual((self.api.sent, self.api.cancelled), ([], []))

    def test_broker_time_formats(self):
        for text in ("2026-12-01T10:02:00Z", "2026-12-01T10:02:00.000000999Z", "2026-12-01T05:02:00-05:00"):
            self.assertAlmostEqual(when(text), T0.timestamp(), places=3)


class ClientTest(unittest.TestCase):
    def serve(self, code, headers=(), body=b"{}"):
        got = []

        class H(BaseHTTPRequestHandler):
            def do_GET(self):
                got.append((self.path, dict(self.headers)))
                self.send_response(code)
                for k, v in headers:
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            log_message = lambda *a: None
        s = HTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=s.serve_forever, daemon=True).start()
        self.addCleanup(s.server_close)
        self.addCleanup(s.shutdown)
        return f"http://127.0.0.1:{s.server_address[1]}", got

    def test_only_the_paper_address(self):
        self.assertEqual(alpaca_bot.PAPER, "https://paper-api.alpaca.markets")
        for name in ("alpaca_bot.py", "bot.py", "retro_bot.py"):
            with open(name, encoding="utf-8") as f:
                self.assertNotIn("//api.alpaca", f.read())

    def test_keys_do_not_follow_redirects_or_reach_the_data_host(self):
        other, other_got = self.serve(200)
        paper, paper_got = self.serve(302, [("Location", other + "/steal")])
        data, data_got = self.serve(200, body=b'{"quotes": {}}')
        with mock.patch.multiple(alpaca_bot, PAPER=paper, DATA=data):
            api = PaperClient("KEYID", "SECRETVALUE")
            with self.assertRaises(ApiError) as e:
                api.account()
            api.latest_quote("BTC/USD")
        self.assertNotIn("SECRETVALUE", str(e.exception))
        self.assertEqual(other_got, [])
        self.assertIn("SECRETVALUE", paper_got[0][1].values())
        self.assertNotIn("SECRETVALUE", str(data_got))

    def test_failures_become_api_errors(self):
        for code, body in ((403, b'{"message": "forbidden"}'), (500, b"<html>"), (200, b"not json")):
            url, _ = self.serve(code, body=body)
            with mock.patch.object(alpaca_bot, "PAPER", url), self.assertRaises(ApiError):
                PaperClient("a", "b").account()
        with mock.patch.object(alpaca_bot, "PAPER", "http://127.0.0.1:9"), self.assertRaises(ApiError):
            PaperClient("a", "b").account()


class RetroTest(unittest.TestCase):
    def test_file_is_current_and_runs_in_a_stand_in(self):
        with open("retro_bot.py", encoding="utf-8") as f:
            code = f.read()
        self.assertEqual(code, build_retro.build(), "run python build_retro.py")
        api = FakeApi()
        fake = types.ModuleType("retro")
        for name in ("now", "account", "positions", "orders", "get", "bars", "latest_quote", "order", "cancel", "Error"):
            setattr(fake, name, getattr(api, name))
        fake.settings, fake.passes = (lambda: {"minutes": 60}), (lambda: iter(range(2)))
        here = os.getcwd()
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(sys.modules, retro=fake), \
                mock.patch("builtins.print"):
            os.chdir(d)
            try:
                exec(compile(code, "retro_bot.py", "exec"), {"__name__": "__main__"})
                with open("swarm_state_test.json") as f:
                    self.assertEqual(len(json.load(f)["bars"]), 3)
            finally:
                os.chdir(here)


class ReplayTest(unittest.TestCase):
    def test_fills_after_the_decision_and_charges_costs(self):
        rows = [(i * 3600, 100 + i, 101 + i, 99 + i, 100.5 + i, 1.0) for i in range(400)]
        sim = backtest.SimBroker({"BTC/USD": rows})
        sim.ts = 350 * 3600
        self.assertEqual(when(sim.bars("BTC/USD", "", None, None)[-1]["t"]), 349 * 3600)
        self.assertEqual(sim.price("BTC/USD"), 450)
        sim.order("BTC/USD", "buy", "10")
        sim.order("BTC/USD", "sell", sim.positions()[0]["qty"])
        expected = 4500 * ((1 - .0005) * (1 - .0025) ** 2 - 1.0005)
        self.assertAlmostEqual(sim.cash - 100_000, expected, places=4)

    def test_join(self):
        rows = [[0, 1, 5, 1, 2, 1], [900, 2, 3, 0.5, 3, 2], [3600, 3, 3, 3, 3, 1]]
        self.assertEqual(backtest.join(rows, 60), [(0, 1, 5, 0.5, 3, 3.0), (3600, 3, 3, 3, 3, 1.0)])


if __name__ == "__main__":
    unittest.main()
