"""Offline tests with fake models, bars, quotes and clocks. Run: python -m unittest lab.test_book"""
import contextlib
import hashlib
import importlib
import io
import json
import os
import socket
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest import mock

from broker import PaperBroker, RiskLimits
from lab import book as B
from lab.models import REGISTRY
from market import Candle, Quote

DAY, H4 = 86400, 4 * 3600
T0 = 1_704_067_200              # 2024-01-01 00:00 UTC
BTC, ETH, SOL, BNB = B.COINS
NAN, INF = float("nan"), float("inf")

# What a fake model wants and what it was asked are kept in UserLists, which code_hash does not
# read. Plain settings would count as a change to the model, as they should for a real one.
MODEL = '''
from collections import UserList

class Remote(type):
    want = property(lambda c: c._want[0], lambda c, w: c._want.__setitem__(0, w))

class Fake(metaclass=Remote):
    name = "{name}"; source = "test"; interval = "{interval}"; min_bars = 3; refit_days = {refit}
    _want = UserList([{{"BTCUSDT": 0.2}}])
    log = UserList()
    def fit(self, history):
        self.log.append(("fit", max(b[-1].t for b in history.values())))
    def target(self, history):
        self.log.append(("target", max(b[-1].t for b in history.values())))
        w = type(self).want
        return w(history) if callable(w) else dict(w)
'''


class Case(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dir = Path(temp.name)
        sys.path.insert(0, temp.name)
        self.addCleanup(sys.path.remove, temp.name)
        self.now, self.price, self.age = T0 + 20.0, 100.0, 0.0
        self.registry, self.no_bar_after, self.loads = {}, INF, 0
        self.quote_error = None
        self.model("a")

    def model(self, name, interval="1d", refit=None):
        module = f"fake_{name}_{self.dir.name}"
        path = self.dir / f"{module}.py"
        path.write_text(MODEL.format(name=name, interval=interval, refit=refit))
        sys.modules.pop(module, None)
        importlib.invalidate_caches()
        cls = importlib.import_module(module).Fake
        self.addCleanup(sys.modules.pop, module, None)
        self.registry[name] = cls
        cls.path = path
        return cls

    def load(self, coin, interval, start, end):
        self.loads += 1
        step = B.STEPS[interval]
        end = min(end, self.no_bar_after)
        # One bar too many, as a careless loader might return: the book must drop it.
        return [Candle(t, 100, 101, 99, 100, 1) for t in range(T0 - 30 * DAY, int(end) + step, step)]

    def quotes(self):
        if self.quote_error:
            raise self.quote_error
        p = self.price if isinstance(self.price, dict) else dict.fromkeys(B.COINS, self.price)
        return {c: Quote(c, x, x, self.now - self.age) for c, x in p.items()}

    def approve(self, *names, **changes):
        self.write_approval([{"name": n, "code_hash": B.code_hash(n, self.registry),
                              "approved_at": "2024-01-01", "report": "r", **changes} for n in names])

    def write_approval(self, entries):
        (self.dir / "approved.json").write_text(json.dumps({"approved": entries}))

    def book(self, **kw):
        clock = lambda: self.now
        args = {"quotes": self.quotes, "approved": self.dir / "approved.json",
                "folder": self.dir / "state", **kw}
        return B.Book(B.new_broker(clock), self.load, self.registry, clock, **args)

    def held(self, status):
        return {p["symbol"]: round(p["weight"], 3) for p in status["account"]["positions"]}

    def assertIdle(self, status, text):
        self.assertFalse(status["trading"])
        self.assertIn(text, " ".join(status["reasons"]))
        self.assertEqual(status["account"]["orders"], [])
        json.dumps(status, allow_nan=False)


class Approval(Case):
    def test_missing_empty_malformed_or_mismatching_means_nothing_trades(self):
        good = {"name": "a", "code_hash": B.code_hash("a", self.registry),
                "approved_at": 1, "report": "r"}
        file = self.dir / "approved.json"
        self.assertIdle(self.book().step(), "no approval file")
        self.write_approval([])
        self.assertIdle(self.book().step(), "approved no model")
        for text in ("", "{", "[]", "null", "{}", '{"approved": {}}', '{"approved": ["a"]}',
                     '{"approved": [{"name": "a"}]}'):
            file.write_text(text)
            self.assertIdle(self.book().step(), "approval file is unusable")
        self.write_approval([good, good])
        self.assertIdle(self.book().step(), "listed twice")
        self.write_approval([{**good, "name": "ghost"}])
        self.assertIdle(self.book().step(), "not in the model registry")
        self.write_approval([{**good, "code_hash": "0" * 64}])
        self.assertIdle(self.book().step(), "not the code that was approved")
        self.model("b")
        self.write_approval([good, {**good, "name": "b"}])      # one bad entry stops all
        self.assertIdle(self.book().step(), "b: its code is not")
        self.assertEqual(self.loads, 0)
        self.assertEqual(self.registry["a"].log, [])

    def test_changed_after_approval(self):
        self.approve("a")
        b = self.book()
        self.assertEqual(self.held(b.step()), {BTC: 0.2})
        path = self.registry["a"].path
        path.write_text(path.read_text() + "# tweak\n")
        self.now += DAY
        s = b.step()
        self.assertIn("not the code that was approved", " ".join(s["reasons"]))
        self.assertIn("Holdings are kept", " ".join(s["reasons"]))
        self.assertEqual(len(s["account"]["orders"]), 1)
        # Approving the new file does not make this process run it: it still has the old code.
        self.approve("a")
        self.assertIn("restart the book", " ".join(b.step()["reasons"]))
        self.assertTrue(self.book().step()["trading"])

    def test_approval_is_never_written(self):
        self.approve("a")
        before = (self.dir / "approved.json").read_bytes()
        self.book().step()
        self.assertEqual((self.dir / "approved.json").read_bytes(), before)

    def test_withdrawn_model_is_sold_when_others_remain(self):
        self.model("b").want = {ETH: 0.2}
        self.approve("a", "b")
        b = self.book()
        self.assertEqual(self.held(b.step()), {BTC: 0.1, ETH: 0.1})
        self.approve("a")
        self.now += DAY
        self.assertEqual(self.held(b.step()), {BTC: 0.2})


class Hash(Case):
    def test_newlines_do_not_matter_but_text_does(self):
        path = self.registry["a"].path
        text = path.read_bytes().replace(b"\r\n", b"\n")
        path.write_bytes(text)
        unix = B.code_hash("a", self.registry)
        path.write_bytes(text.replace(b"\n", b"\r\n"))
        self.assertEqual(B.code_hash("a", self.registry), unix)
        path.write_bytes(text + b"#")
        self.assertNotEqual(B.code_hash("a", self.registry), unix)

    def test_helpers_are_followed_and_the_registry_file_is_not(self):
        models = Path(B.ROOT) / "models"
        read = []
        real = B._source
        with mock.patch.object(B, "_source", lambda m: read.append(m) or real(m)):
            one = B.code_hash("ridge_weekly")
        self.assertEqual(sorted(read), ["lab.models.base", "lab.models.learned", "lab.models.ml"])
        self.assertTrue(all((models / f"{m.split('.')[-1]}.py").exists() for m in read))
        with mock.patch.object(B, "_source", lambda m: real(m) + b"#" * (m == "lab.models.ml")):
            self.assertNotEqual(B.code_hash("ridge_weekly"), one)
        self.assertEqual(B.code_hash("ridge_weekly"), one)

    def test_code_hash_sees_a_setting_changed_from_another_file(self):
        from unittest import mock
        from lab.models import REGISTRY
        import lab.models.base as base
        kind, one = type(REGISTRY["ridge_weekly"]()), B.code_hash("ridge_weekly")
        with mock.patch.object(kind, "ENTER", kind.ENTER * 2):
            self.assertNotEqual(B.code_hash("ridge_weekly"), one)
        with mock.patch.object(base, "NEW_SETTING", 1, create=True):
            self.assertNotEqual(B.code_hash("ridge_weekly"), one)
        self.assertEqual(B.code_hash("ridge_weekly"), one)

    def test_import_forms(self):
        def seen(text):
            return B._model_imports("lab.models.learned", text.encode())
        self.assertEqual(seen("from . import ml"), {"lab.models.ml"})
        self.assertEqual(seen("from .ml import Ridge"), {"lab.models.ml"})
        self.assertEqual(seen("import os, lab.models.ml"), {"lab.models.ml"})
        self.assertEqual(seen("def f():\n from lab.models import base"), {"lab.models.base"})
        self.assertEqual(seen("from . import TRIALS"), {"lab.models"})
        self.assertEqual(seen("import math\nfrom market import Candle\nfrom lab import data"), set())

    def test_factories(self):
        made = {"x": lambda: self.registry["a"]()}      # settings live in this file, so it counts
        self.assertNotEqual(B.code_hash("x", made), B.code_hash("a", self.registry))
        with self.assertRaises(TypeError):
            B.code_hash("x", {"x": self.registry["a"]().__class__.fit.__get__(1)})
        with self.assertRaises(KeyError):
            B.code_hash("ghost", self.registry)


class Decisions(Case):
    def test_trades_once_per_bar(self):
        self.approve("a")
        b = self.book()
        s = b.step()
        self.assertEqual(self.held(s), {BTC: 0.2})
        o = s["account"]["orders"][0]
        self.assertAlmostEqual(o["price"], 100 * 1.0005)
        self.assertAlmostEqual(o["fee"], o["usd"] * 0.0025, places=6)
        self.assertEqual((s["last_decision"], s["next_decision"]), (self.now, T0 + DAY))
        self.assertEqual(s["models"][0]["state"], "decided")
        self.registry["a"].want = {ETH: 0.2}
        for _ in range(5):
            self.now += 60
            b.step()
        self.assertEqual(len(b.status()["account"]["orders"]), 1)
        self.now = T0 + DAY + 20
        s = b.step()
        self.assertEqual([x["side"] for x in s["account"]["orders"]], ["BUY", "SELL", "BUY"])
        self.assertEqual(self.held(s), {ETH: 0.2})

    def test_no_second_decision_after_restart(self):
        self.approve("a")
        first = self.book().step()
        self.registry["a"].want = {ETH: 0.25}
        self.now += 60
        again = self.book().step()
        self.assertEqual(again["account"]["orders"], first["account"]["orders"])
        self.assertEqual(self.held(again), {BTC: 0.2})

    def test_missed_bar_is_not_traded_late(self):
        self.approve("a")
        self.now = T0 + B.GRACE_S + 1
        b = self.book()
        s = b.step()
        self.assertEqual(s["account"]["orders"], [])
        self.assertEqual((s["models"][0]["state"], s["next_decision"]), ("waiting", T0 + DAY))
        self.now = T0 + DAY + 5
        self.assertEqual(self.held(b.step()), {BTC: 0.2})
        self.registry["a"].want = {}
        self.now = T0 + 4 * DAY + 7200
        s = self.book().step()
        self.assertEqual(self.held(s), {BTC: 0.2})
        self.assertIn("missed the bar", " ".join(s["reasons"]))

    def test_only_closed_bars_reach_the_model(self):
        self.approve("a")
        self.book().step()
        self.assertEqual(self.registry["a"].log, [("fit", T0 - DAY), ("target", T0 - DAY)])

    def test_unpublished_bar_is_retried_then_skipped(self):
        self.approve("a")
        self.no_bar_after = T0 - 2 * DAY
        b = self.book()
        s = b.step()
        self.assertEqual(s["account"]["orders"], [])
        self.assertIn("not published", s["note"]["text"])
        self.no_bar_after = INF
        self.now += 60
        self.assertEqual(self.held(b.step()), {BTC: 0.2})

    def test_slow_work_past_the_window_does_not_trade(self):
        self.approve("a")
        def slow(history):
            self.now = T0 + B.GRACE_S + 1
            return {BTC: 0.2}
        self.registry["a"].want = slow
        s = self.book().step()
        self.assertEqual(s["account"]["orders"], [])
        self.assertIn("too late", s["note"]["text"])

    def test_refit_schedule_and_restart_use_the_same_past_bars(self):
        cls = self.model("a", refit=2)
        self.approve("a")
        b = self.book()
        for day in range(4):
            self.now = T0 + day * DAY + 20
            if day == 1:
                b = self.book()         # restarted: refitted on day 0's bars, not on newer ones
            b.step()
        fits = [t for kind, t in cls.log if kind == "fit"]
        self.assertEqual(fits, [T0 - DAY, T0 - DAY, T0 + DAY])

    def test_shares_are_equal_and_not_redistributed(self):
        self.model("b").want = {BTC: 0.25, ETH: 0.25}
        self.approve("a", "b")
        s = self.book().step()
        self.assertEqual(s["targets"], {BTC: 0.225, ETH: 0.125, SOL: 0.0, BNB: 0.0})
        self.assertEqual([m["share"] for m in s["models"]], [0.5, 0.5])

    def test_band_and_limits(self):
        full = dict.fromkeys(B.COINS, 0.2)
        self.registry["a"].want = full
        self.approve("a")
        b = self.book()
        s = b.step()
        self.assertLessEqual(s["account"]["gross_pct"], 0.80 + 1e-9)
        self.registry["a"].want = {**full, BTC: 0.185}
        self.now += DAY
        s = b.step()
        self.assertEqual(len(s["account"]["orders"]), 4)        # 1.5 points is inside the band
        self.registry["a"].want = {**full, BTC: 0.0}
        self.now += DAY
        self.assertNotIn(BTC, self.held(b.step()))

    def test_two_intervals_and_a_late_model_never_buys(self):
        slow, fast = self.registry["a"], self.model("b", "4h")
        fast.want = {ETH: 0.2}
        self.approve("a", "b")
        b = self.book()
        self.assertEqual(self.held(b.step()), {BTC: 0.1, ETH: 0.1})
        self.now, fast.want = T0 + H4 + 20, {SOL: 0.2}
        s = b.step()                    # the daily model's target stands until its next bar
        self.assertEqual(self.held(s), {BTC: 0.1, SOL: 0.1})
        self.assertEqual(s["next_decision"], T0 + 2 * H4)
        self.assertEqual(sum(k == "target" for k, _ in slow.log), 1)
        self.now, fast.want = T0 + DAY + H4 + 20, {ETH: 0.2}
        s = b.step()                    # the daily model missed midnight: sell, but do not buy
        self.assertEqual(self.held(s), {BTC: 0.1})
        self.assertEqual(s["last"]["sell_only_because_late"], ["a"])


class BadModels(Case):
    def test_bad_targets_never_trade(self):
        self.approve("a")
        def boom(history):
            raise RuntimeError("boom")
        for bad in ({BTC: NAN}, {BTC: INF}, {BTC: -0.1}, {BTC: 0.26}, dict.fromkeys(B.COINS, 0.21),
                    {"DOGEUSDT": 0.1}, {BTC: "0.1"}, {BTC: True}, {BTC: None}, boom,
                    lambda h: None, lambda h: [0.1]):
            with self.subTest(bad=bad):
                (self.dir / "state/book_state.json").unlink(missing_ok=True)
                self.registry["a"].want = bad
                s = self.book().step()
                self.assertEqual(s["account"]["orders"], [])
                self.assertEqual(s["models"][0]["state"], "failed")
                self.assertIn("a failed on its last bar", " ".join(s["reasons"]))
                json.dumps(s, allow_nan=False)

    def test_failed_share_goes_to_cash_and_the_rest_trade_on(self):
        self.model("b").want = {ETH: 0.2}
        self.approve("a", "b")
        b = self.book()
        b.step()
        self.registry["a"].want = {BTC: NAN}
        self.now += DAY
        self.assertEqual(self.held(b.step()), {ETH: 0.1})

    def test_a_model_cannot_change_what_others_see(self):
        self.registry["a"].want = lambda h: [bars.clear() for bars in h.values()] and {}
        self.model("b").want = lambda h: {BTC: 0.2 if len(h[BTC]) == 30 else 0.0}
        self.approve("a", "b")
        self.assertEqual(self.held(self.book().step()), {BTC: 0.1})

    def test_too_little_history(self):
        self.registry["a"].min_bars = 99
        self.approve("a")
        self.assertIn("fewer than 99 bars", self.book().step()["models"][0]["error"])


class Safety(Case):
    def test_stale_or_missing_quotes_wait_for_good_ones(self):
        self.approve("a")
        b = self.book()
        self.age = 11
        s = b.step()
        self.assertEqual(s["account"]["orders"], [])
        self.assertIn("no fresh quote", s["note"]["text"])
        self.age, self.quote_error = 0, OSError("offline")
        self.assertIn("offline", " ".join(b.step()["reasons"]))
        self.quote_error, self.price = None, {BTC: 100.0, ETH: 100.0}
        self.assertIn("no fresh quote for SOLUSDT, BNBUSDT", b.step()["note"]["text"])
        self.price = 100.0
        self.now += 60
        self.assertEqual(self.held(b.step()), {BTC: 0.2})

    def test_loss_limit_sells_and_stays_halted_until_resumed(self):
        self.registry["a"].want = dict.fromkeys(B.COINS, 0.2)
        self.approve("a")
        b = self.book()
        b.step()
        self.now, self.price = T0 + 3600, {**dict.fromkeys(B.COINS, 90.0)}
        del self.price[BNB]
        s = b.step()
        self.assertEqual(s["state"], "halted")
        self.assertEqual(list(self.held(s)), [BNB])     # no price for it yet
        self.price = 90.0
        self.assertEqual(self.held(b.step()), {})
        orders = len(b.status()["account"]["orders"])
        self.now = T0 + DAY + 20
        b = self.book()                                 # a restart does not clear it
        s = b.step()
        self.assertEqual((s["state"], len(s["account"]["orders"])), ("halted", orders))
        self.assertTrue(b.resume()["trading"])
        self.assertTrue(self.book().status()["trading"])
        self.assertEqual(len(self.held(b.step())), 4)

    def test_loss_limit_still_sells_after_approval_is_withdrawn(self):
        self.approve("a")
        b = self.book()
        b.step()
        self.write_approval([])
        self.now, self.price = T0 + 3600, 50.0
        self.assertEqual(self.held(b.step()), {})

    def test_broker_must_have_lab_costs_and_limits(self):
        for limits in (RiskLimits(), RiskLimits(max_position_pct=0.5, fee_bps=25, slippage_bps=5)):
            with self.assertRaises(ValueError):
                B.Book(PaperBroker(limits=limits), self.load, {}, folder=self.dir)


class State(Case):
    def setUp(self):
        super().setUp()
        self.approve("a")
        self.file = self.dir / "state/book_state.json"

    def test_restart_restores_everything(self):
        b = self.book()
        b.step()
        self.registry["a"].want, self.price = {BTC: 0.1, ETH: 0.2}, 101.7
        self.now += DAY
        before = b.step()
        other = self.book()
        self.assertEqual(other.status(), before)
        self.assertEqual({k: v for k, v in vars(other.broker).items() if k not in ("_lock", "_clock")},
                         {k: v for k, v in vars(b.broker).items() if k not in ("_lock", "_clock")})

    def test_damaged_state_stops_trading_and_is_left_alone(self):
        self.book().step()
        good = self.file.read_bytes()
        edited = json.loads(good)
        edited["state"]["account"]["cash"] = "999999"
        for bad in (b"", good[:-40], b"null", b"[]", b"{}", b"\xff\xfe", json.dumps(edited).encode()):
            self.file.write_bytes(bad)
            self.now += DAY
            s = self.book().step()
            self.assertEqual((s["state"], s["account"], s["trading"]), ("stopped", None, False))
            self.assertIn("is damaged", s["reasons"][0])
            self.assertEqual(self.file.read_bytes(), bad)
        self.file.write_bytes(good)
        self.assertEqual(self.held(self.book().status()), {BTC: 0.2})

    def test_state_lost_while_running_stops_trading(self):
        b = self.book()
        b.step()
        self.file.unlink()
        self.now += DAY
        self.assertIn("disappeared", b.step()["reasons"][0])
        self.assertFalse(self.file.exists())

    def test_failed_save_undoes_the_step(self):
        b = self.book()
        b.step()
        saved = self.file.read_bytes()
        self.registry["a"].want = {ETH: 0.2}
        self.now += DAY
        with mock.patch.object(B.os, "replace", side_effect=OSError("disk full")):
            s = b.step()
        self.assertFalse(s["trading"])
        self.assertIn("disk full", s["reasons"][0])
        self.assertEqual(self.held(s), {BTC: 0.2})
        self.assertEqual(self.file.read_bytes(), saved)
        self.assertEqual([p.suffix for p in self.file.parent.iterdir() if p.suffix == ".tmp"], [])
        self.assertEqual(self.held(b.step()), {ETH: 0.2})       # still inside the window

    def test_two_books_share_one_account(self):
        one, two = self.book(), self.book()
        one.step()
        self.assertEqual(len(two.step()["account"]["orders"]), 1)
        with B._exclusive(self.file.with_suffix(".lock")) as mine:
            self.assertTrue(mine)
            self.now += DAY
            self.assertIn("Another process", two.step()["reasons"][0])
        self.assertEqual(two.step()["models"][0]["state"], "decided")

    def test_status_does_not_wait_for_a_running_step(self):
        b = self.book()
        inside, leave = threading.Event(), threading.Event()
        def slow(history):
            inside.set()
            leave.wait(5)
            return {BTC: 0.2}
        self.registry["a"].want = slow
        t = threading.Thread(target=b.step)
        t.start()
        self.assertTrue(inside.wait(5))
        self.assertTrue(b.status()["busy"])
        leave.set()
        t.join()
        self.assertFalse(b.status()["busy"])


class RealModels(Case):
    def test_every_registered_model_runs_on_made_up_bars(self):
        self.registry = REGISTRY
        self.approve(*REGISTRY)
        def load(coin, interval, start, end):
            k, step = B.COINS.index(coin) + 2, B.STEPS[interval]
            out = []
            for i in range(900 * DAY // step):
                p = 100 * 1.002 ** (i * step / DAY) * (1 + 0.02 * ((i * k * 7919) % 11 - 5) / 5)
                out.append(Candle(T0 - 900 * DAY + i * step, p, p, p, p, 1))
            return out
        self.load = load
        s = self.book().step()
        self.assertEqual([m["error"] for m in s["models"]], [None] * len(REGISTRY))
        self.assertLessEqual(sum(s["targets"].values()), 0.80 + 1e-9)


class CommandLine(Case):
    def run_main(self, flag):
        def refuse(*a, **k):
            raise AssertionError("network used")
        out = io.StringIO()
        with mock.patch.multiple(B, FOLDER=self.dir / "cli", APPROVED=self.dir / "none.json"), \
                mock.patch.object(socket.socket, "connect", refuse), \
                mock.patch.object(socket, "getaddrinfo", refuse), contextlib.redirect_stdout(out):
            B.main([flag])
        return json.loads(out.getvalue())

    def test_status_changes_nothing_and_once_saves(self):
        self.assertEqual(self.run_main("--status")["state"], "unapproved")
        self.assertFalse((self.dir / "cli").exists())
        self.assertIn("no approval file", self.run_main("--once")["reasons"][0])
        self.assertTrue((self.dir / "cli/book_state.json").exists())

    def test_no_link_to_the_desk(self):
        source = Path(B.__file__).read_text(encoding="utf-8")
        for word in ("8787", "import server", "import swarm", "alpaca", "urllib", "http"):
            self.assertNotIn(word, source)


if __name__ == "__main__":
    unittest.main()
