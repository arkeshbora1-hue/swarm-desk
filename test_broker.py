import json
import random
import threading
import unittest
from collections import namedtuple
from decimal import Decimal

from broker import MAX_CURVE, PaperBroker, RiskLimits

NAN, INF = float("nan"), float("inf")
T0 = 1_700_000_000.0        # 2023-11-14 22:13:20 UTC


class Quote(namedtuple("Quote", "symbol bid ask ts")):
    @property
    def mid(self):
        return (self.bid + self.ask) / 2


class Clock:
    def __init__(self, t=T0):
        self.t = t

    def __call__(self):
        return self.t


class Base(unittest.TestCase):
    def setUp(self):
        self.clock = Clock()
        self.b = self.make()

    def make(self, cash=100_000, **limits):
        return PaperBroker(cash, RiskLimits(**limits), self.clock)

    def q(self, price=100.0, symbol="A", spread=0.0, age=0):
        return Quote(symbol, price - spread / 2, price + spread / 2, self.clock.t - age)

    def buy(self, usd, price=100.0, symbol="A", **kw):
        return self.b.order(symbol, "BUY", usd, "t", self.q(price, symbol, **kw))

    def sell(self, usd, price=100.0, symbol="A", **kw):
        return self.b.order(symbol, "SELL", usd, "t", self.q(price, symbol, **kw))

    def rejected(self, order, text=""):
        self.assertEqual(order["status"], "REJECTED")
        self.assertIn(text.lower(), order["note"].lower())
        self.assertEqual((order["qty"], order["fee"], order["pnl"]), (0, 0, None))

    def check(self, b=None):
        b = b or self.b
        # Exact, on the internal fixed-point books.
        value = sum((p.value for p in b._positions.values()), Decimal(0))
        cost = sum((p.cost for p in b._positions.values()), Decimal(0))
        self.assertEqual(b._cash + value - b._start, b._realized + value - cost)
        self.assertGreaterEqual(b._cash, 0)
        for p in b._positions.values():
            self.assertGreater(p.qty, 0)
            self.assertGreater(p.cost, 0)
        s = b.snapshot()
        self.assertEqual(s["pnl"], s["realized"] + s["unrealized"])
        self.assertAlmostEqual(s["pnl"], s["equity"] - s["start_cash"], places=6)
        json.dumps(s, allow_nan=False)
        return s


class Fills(Base):
    def test_buy_and_sell_prices_and_fees(self):
        o = self.b.order("A", "BUY", 10_000, "why", Quote("A", 99, 101, T0))
        self.assertEqual(o["status"], "FILLED")
        self.assertAlmostEqual(o["price"], 101 * 1.0002)
        self.assertAlmostEqual(o["usd"], 10_000, places=4)
        self.assertAlmostEqual(o["fee"], 10, places=6)
        self.assertIsNone(o["pnl"])
        s = self.check()
        self.assertAlmostEqual(s["cash"], 100_000 - o["usd"] - o["fee"], places=6)
        self.assertAlmostEqual(s["positions"][0]["avg"], 101 * 1.0002 * 1.001, places=6)
        self.assertEqual(s["positions"][0]["mark"], 100)
        o2 = self.b.order("A", "SELL", 1e9, "why", Quote("A", 99, 101, T0))
        self.assertAlmostEqual(o2["price"], 99 * 0.9998)
        self.assertEqual(o2["qty"], o["qty"])
        s = self.check()
        self.assertEqual(s["positions"], [])
        self.assertAlmostEqual(o2["pnl"], o2["usd"] - o2["fee"] - o["usd"] - o["fee"], places=6)
        self.assertAlmostEqual(s["fees"], o["fee"] + o2["fee"], places=6)
        self.assertAlmostEqual(s["equity"], 100_000 + o2["pnl"], places=6)

    def test_partial_sell_allocates_cost_proportionally(self):
        self.buy(10_000)
        self.buy(5_000, 110)
        before = self.b.snapshot()["positions"][0]
        o = self.sell(4_000, 120)
        after = self.check()["positions"][0]
        self.assertAlmostEqual(after["avg"], before["avg"], places=6)
        self.assertAlmostEqual(o["pnl"], o["usd"] - o["fee"] - before["avg"] * o["qty"], places=5)

    def test_dust_is_swept_and_oversell_is_clamped(self):
        o = self.buy(1_000)
        proceeds = o["qty"] * 100 * 0.9998
        self.assertEqual(self.sell(proceeds - 0.5)["qty"], o["qty"])
        self.assertEqual(self.check()["positions"], [])
        self.rejected(self.sell(100), "no position")

    def test_small_sell_is_allowed(self):
        self.buy(1_000)
        self.assertEqual(self.sell(5)["status"], "FILLED")
        self.rejected(self.sell(1e-12), "too small")

    def test_flat_price_round_trips_only_lose_costs(self):
        for _ in range(50):
            self.buy(777.77, 33.33)
            self.sell(1e6, 33.33)
        s = self.check()
        self.assertEqual(s["gross_pct"], 0)
        self.assertEqual(s["equity"], s["cash"])


class Limits(Base):
    def test_position_limit_holds_after_the_fill(self):
        o = self.buy(90_000, spread=0.1)
        self.assertIn("position limit", o["note"])
        w = self.check()["positions"][0]["weight"]
        self.assertLessEqual(w, 0.25 + 1e-9)
        self.assertGreater(w, 0.24)
        self.rejected(self.buy(1_000, spread=0.1), "position limit")

    def test_gross_limit(self):
        for s in "ABCD":
            o = self.buy(25_000, symbol=s)
        self.assertIn("total exposure", o["note"])
        g = self.check()["gross_pct"]
        self.assertLessEqual(g, 0.8 + 1e-9)
        self.assertGreater(g, 0.79)

    def test_cash_limit_covers_fee_and_slippage(self):
        self.b = self.make(max_position_pct=5, max_gross_pct=5, max_daily_loss_pct=1,
                           max_drawdown_pct=1, fee_bps=77, slippage_bps=33)
        o = self.buy(1e300, 0.37)
        self.assertIn("cash", o["note"])
        s = self.check()
        self.assertGreaterEqual(s["cash"], 0)
        self.assertLess(s["cash"], 0.01)

    def test_minimum_order(self):
        self.rejected(self.buy(24.99), "minimum")
        self.assertEqual(self.buy(25)["status"], "FILLED")

    def test_bad_amounts(self):
        self.buy(1_000)
        cash = self.b.snapshot()["cash"]
        for usd in (NAN, INF, -INF, -1, 0, -0.0, None, "100", True, 10**400):
            for side in ("BUY", "SELL"):
                self.rejected(self.b.order("A", side, usd, "t", self.q()), "positive number")
        self.rejected(self.b.order("A", "buy", 100, "t", self.q()), "side")
        self.rejected(self.b.order("", "BUY", 100, "t", self.q()), "symbol")
        self.assertEqual(self.check()["cash"], cash)

    def test_bad_quotes(self):
        self.buy(1_000)
        t = self.clock.t
        bad = [None, Quote("B", 100, 100, t), Quote("A", 101, 100, t), Quote("A", 0, 100, t),
               Quote("A", 0, 0, t), Quote("A", -1, 1, t), Quote("A", NAN, 100, t),
               Quote("A", 100, INF, t), Quote("A", None, 100, t), Quote("A", 100, 100, NAN),
               Quote("A", 100, 100, t - 10.01), Quote("A", 100, 100, t + 10.01),
               Quote("A", 1e-300, 1e-300, t), Quote("A", 1e300, 1e300, t)]
        before = self.b.snapshot()
        for quote in bad:
            for side in ("BUY", "SELL"):
                self.rejected(self.b.order("A", side, 100, "t", quote))
            self.b.mark({"A": quote})
            self.assertEqual(self.b.snapshot()["positions"], before["positions"])
        self.assertFalse(self.check()["halted"])
        self.assertEqual(self.buy(100, age=10)["status"], "FILLED")     # exactly at the limit

    def test_bad_construction(self):
        for cash in (0, -1, NAN, INF, "x"):
            self.assertRaises(ValueError, PaperBroker, cash)
        self.assertRaises(ValueError, self.make, fee_bps=NAN)
        self.assertRaises(ValueError, self.make, slippage_bps=10_000)

    def test_default_limits_are_not_shared(self):
        a, b = PaperBroker(), PaperBroker()
        a.limits.fee_bps = 0
        self.assertEqual(b.limits.fee_bps, 10)


class Halts(Base):
    def crash(self):
        self.buy(25_000)
        self.clock.t += 5
        self.b.mark({"A": self.q(85)})

    def test_daily_loss_trips_once_and_selling_still_works(self):
        self.crash()
        s = self.check()
        self.assertTrue(s["halted"])
        self.assertIn("Daily loss limit hit", s["halt_reason"])
        self.assertIn("3.00%", s["halt_reason"])
        self.clock.t += 5
        self.b.mark({"A": self.q(50)})
        self.b.halt("later")
        self.assertEqual(self.b.snapshot()["halt_reason"], s["halt_reason"])
        self.rejected(self.buy(100, 50), "halted")
        self.assertEqual(self.sell(100, 50)["status"], "FILLED")
        out = self.b.flatten({"A": self.q(50)}, "stop")
        self.assertEqual([o["status"] for o in out], ["FILLED"])
        self.assertEqual(self.check()["positions"], [])

    def test_exact_threshold(self):
        self.b = self.make(fee_bps=0, slippage_bps=0)
        self.buy(25_000)
        self.b.mark({"A": self.q(88.01)})
        self.assertFalse(self.b.snapshot()["halted"])
        self.b.mark({"A": self.q(88)})
        self.assertTrue(self.b.snapshot()["halted"])

    def test_resume_does_not_retrip(self):
        self.crash()
        self.b.resume()
        for _ in range(3):
            self.clock.t += 5
            self.b.mark({"A": self.q(85)})
        s = self.check()
        self.assertFalse(s["halted"])
        self.assertIsNone(s["halt_reason"])
        self.assertEqual((s["drawdown_pct"], s["day_pnl_pct"]), (0, 0))
        self.assertLess(s["pnl"], 0)
        self.b.mark({"A": self.q(70)})
        self.assertTrue(self.b.snapshot()["halted"])

    def test_drawdown_over_several_days(self):
        self.b = self.make(max_position_pct=0.8)
        self.buy(80_000)
        price = 100
        while not self.b.snapshot()["halted"]:
            self.clock.t += 86_400
            price -= 3
            self.assertGreater(price, 80)
            self.b.mark({"A": self.q(price)})
        self.assertIn("Drawdown limit hit", self.b.snapshot()["halt_reason"])

    def test_utc_rollover(self):
        self.buy(25_000)
        self.b.mark({"A": self.q(90)})
        self.assertAlmostEqual(self.b.snapshot()["day_pnl_pct"], -0.0253, places=3)
        midnight = (T0 // 86_400 + 1) * 86_400
        self.clock.t = midnight - 1
        self.b.mark({"A": self.q(90)})
        self.assertLess(self.b.snapshot()["day_pnl_pct"], -0.02)
        self.clock.t = midnight
        self.b.mark({"A": self.q(90)})
        self.assertEqual(self.b.snapshot()["day_pnl_pct"], 0)
        self.b.mark({"A": self.q(80)})
        self.assertFalse(self.b.snapshot()["halted"])
        self.clock.t += 86_400          # a gap across midnight counts towards the new day
        self.b.mark({"A": self.q(60)})
        self.assertTrue(self.b.snapshot()["halted"])
        self.clock.t += 86_400          # a new day does not lift a halt
        self.b.mark({"A": self.q(60)})
        self.assertTrue(self.b.snapshot()["halted"])

    def test_buy_whose_quote_reveals_the_loss_is_refused(self):
        self.buy(20_000)
        self.rejected(self.buy(1_000, 80), "loss limit")
        self.b.mark({"A": self.q(80)})
        self.assertTrue(self.b.snapshot()["halted"])

    def test_missing_or_stale_quote_keeps_last_mark(self):
        self.buy(20_000)
        self.b.mark({"A": self.q(105)})
        equity = self.b.snapshot()["equity"]
        self.clock.t += 60
        for quotes in ({}, {"A": self.q(1, age=11)}, {"B": self.q(1, "B")}):
            self.b.mark(quotes)
            s = self.check()
            self.assertEqual((s["equity"], s["positions"][0]["mark"]), (equity, 105))
        self.assertFalse(s["halted"])
        self.rejected(self.b.flatten({}, "x")[0], "no quote")
        self.assertEqual(len(self.b.snapshot()["positions"]), 1)

    def test_reset(self):
        self.crash()
        self.b.reset()
        s = self.check()
        self.assertEqual((s["equity"], s["fees"], s["orders"], s["positions"], s["halted"]),
                         (100_000, 0, [], [], False))


class Rebalance(Base):
    def quotes(self, **prices):
        return {s: self.q(p, s) for s, p in prices.items()}

    def test_sells_before_buys(self):
        qs = self.quotes(A=100, B=50)
        self.b.rebalance({"A": 0.25}, qs, {"A": "go"})
        out = self.b.rebalance({"B": 0.2, "A": 0}, qs, {"B": "in", "A": "out"})
        self.assertEqual([(o["symbol"], o["side"], o["reason"]) for o in out],
                         [("A", "SELL", "out"), ("B", "BUY", "in")])
        self.assertAlmostEqual(self.check()["positions"][0]["weight"], 0.2, places=3)

    def test_small_changes_skipped_but_exit_allowed(self):
        qs = self.quotes(A=100)
        self.b.rebalance({"A": 0.10}, qs, {})
        self.assertEqual(self.b.rebalance({"A": 0.115}, qs, {}), [])
        self.assertEqual(self.b.rebalance({"A": 0.085}, qs, {}), [])
        self.assertEqual(self.b.rebalance({}, qs, {}), [])
        self.assertEqual(self.b.rebalance({"A": 0.05}, qs, {})[0]["side"], "SELL")
        self.sell(4_000)
        self.assertLess(self.b.snapshot()["positions"][0]["weight"], 0.02)
        self.assertEqual(self.b.rebalance({"A": 0}, qs, {})[0]["status"], "FILLED")
        self.assertEqual(self.check()["positions"], [])

    def test_full_book_does_not_spam_rejections(self):
        qs = self.quotes(A=1, B=2, C=3, D=4)
        targets = dict.fromkeys("ABCD", 0.25)
        self.assertEqual(len(self.b.rebalance(targets, qs, {})), 4)
        self.assertEqual(self.b.rebalance(targets, qs, {}), [])
        self.assertLessEqual(self.check()["gross_pct"], 0.8 + 1e-9)

    def test_bad_targets_and_halt(self):
        qs = self.quotes(A=100)
        self.b.rebalance({"A": 0.2}, qs, {})
        for t in (NAN, INF, -0.1, None):
            self.rejected(self.b.rebalance({"A": t}, qs, {})[0])
        self.b.halt("manual")
        self.rejected(self.b.rebalance({"B": 0.2}, self.quotes(B=5), {})[0], "halted: manual")
        self.assertEqual(self.b.rebalance({"A": 0.1}, qs, {})[0]["status"], "FILLED")


class Snapshot(Base):
    def test_is_a_copy(self):
        self.buy(1_000)["qty"] = -1
        clean = self.b.snapshot()
        s = self.b.snapshot()
        s["orders"][0]["qty"] = s["positions"][0]["qty"] = s["limits"]["fee_bps"] = -1
        s["equity_curve"][0][1] = -1
        s["orders"].clear()
        self.assertEqual(self.b.snapshot(), clean)

    def test_bounds_and_order(self):
        for _ in range(MAX_CURVE * 2):
            self.clock.t += 1
            self.b.mark({})
        for _ in range(130):
            self.buy(1)
        s = self.check()
        curve = [t for t, _ in s["equity_curve"]]
        self.assertLessEqual(len(curve), MAX_CURVE)
        self.assertEqual((curve[0], curve[-1]), (T0, self.clock.t))
        self.assertEqual(curve, sorted(curve))
        ids = [o["id"] for o in s["orders"]]
        self.assertEqual(len(ids), 100)
        self.assertEqual(ids, sorted(ids, reverse=True))


class Stress(Base):
    def test_concurrent_use(self):
        errors = []

        def work(seed):
            rng = random.Random(seed)
            try:
                for _ in range(300):
                    s = rng.choice("ABCD")
                    qs = {x: self.q(rng.uniform(98, 102), x) for x in "ABCD"}
                    rng.choice([
                        lambda: self.b.order(s, rng.choice(["BUY", "SELL"]), rng.uniform(1, 9e3), "", qs[s]),
                        lambda: self.b.mark(qs),
                        lambda: self.b.rebalance({s: rng.choice([0, .1, .25])}, qs, {}),
                    ])()
                    snap = self.b.snapshot()
                    assert snap["cash"] >= 0
                    assert abs(snap["equity"] - 100_000 - snap["pnl"]) < 1e-6
            except Exception as e:
                errors.append(repr(e))

        threads = [threading.Thread(target=work, args=(i,)) for i in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])
        self.check()

    def test_random_operations_keep_the_books_exact(self):
        for seed in range(4):
            rng = random.Random(seed)
            self.b = self.make(cash=rng.choice([500, 12_345.67, 100_000]),
                               fee_bps=rng.choice([0, 10, 75]), slippage_bps=rng.choice([0, 2, 50]),
                               max_gross_pct=rng.choice([0.8, 1.0]))
            prices = {"A": 97_123.45, "B": 3_456.7, "C": 0.0123, "D": 611.1}
            cash_flow = fees = realized = Decimal(0)
            fills = halts = 0
            for _ in range(3_000):
                self.clock.t += rng.choice([0, 1, 5, 60, 7_200])
                for s in prices:
                    prices[s] *= rng.uniform(0.97, 1.031)
                qs = {s: Quote(s, p * 0.9999, p * 1.0001, self.clock.t - rng.choice([0, 0, 0, 3, 11]))
                      for s, p in prices.items() if rng.random() > 0.1}
                s = rng.choice("ABCD")
                op = rng.random()
                before = self.b.snapshot()
                out = []
                if op < 0.45:
                    usd = rng.choice([rng.uniform(0.01, 60), rng.uniform(1, 40_000), 1e9, NAN, -5, 0])
                    out = [self.b.order(s, rng.choice(["BUY", "SELL"]), usd, "r", qs.get(s))]
                elif op < 0.70:
                    self.b.mark(qs)
                elif op < 0.93:
                    out = self.b.rebalance({x: rng.choice([0, 0.01, 0.1, 0.25, 0.9])
                                            for x in "ABCD" if rng.random() > 0.3}, qs, {})
                elif op < 0.95:
                    out = self.b.flatten(qs, "r")
                elif op < 0.96:
                    self.b.halt("r")
                else:
                    self.b.resume()
                now = self.check()
                halts += now["halted"] and not before["halted"]
                for o in out:
                    if o["status"] != "FILLED":
                        continue
                    fills += 1
                    fees += Decimal(repr(o["fee"]))
                    sign = 1 if o["side"] == "SELL" else -1
                    cash_flow += sign * Decimal(repr(o["usd"])) - Decimal(repr(o["fee"]))
                    realized += Decimal(repr(o["pnl"] or 0.0))
                    if o["side"] == "BUY":
                        self.assertFalse(before["halted"])
                        w = {p["symbol"]: p["weight"] for p in now["positions"]}
                        # Costs of later buys in the same batch shrink equity, so an earlier
                        # position may drift a hair over; the last fill must be exact.
                        slack = 1e-9 if o is out[-1] else 0.005
                        self.assertLessEqual(w[o["symbol"]], 0.25 + slack)
                        self.assertLessEqual(now["gross_pct"], self.b.limits.max_gross_pct + 1e-9)
                        self.assertGreaterEqual(o["usd"], 25 - 1e-2)
            # An independent ledger rebuilt from the returned orders agrees with the account.
            self.assertAlmostEqual(self.b._start + cash_flow, self.b._cash, places=5)
            self.assertAlmostEqual(fees, self.b._fees, places=5)
            self.assertAlmostEqual(realized, self.b._realized, places=5)
            self.assertGreater(fills, 300)
            self.assertGreater(halts, 5)


if __name__ == "__main__":
    unittest.main()
