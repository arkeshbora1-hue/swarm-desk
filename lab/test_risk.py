import contextlib
from collections import UserDict
import io
import importlib
import json
import math
import random
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from lab import book, risk_gate as g, validate as v
from market import Candle

DAY = v.DAY
NOW = v.epoch("2025-07-01") + 5000          # synthetic bars run to here; no real data is used
FIRST = v.epoch("2022-06-01")
REAL = [g.ROOT / n for n in ("holdout_log.jsonl", "holdout_report.json", "approved.json")]
FAST = {"dev_start": "2023-01-01", "warmup_days": 40, "lookahead_cuts": 4,
        "rehearse_start": "2024-07-01"}


def state():
    return [p.read_bytes() if p.exists() else None for p in REAL]


def setUpModule():
    global _before
    _before = state()


def tearDownModule():
    assert state() == _before, "the tests touched the real holdout files"


def _market():
    """Four coins whose up and down spells last ten days, so following the last day pays."""
    out = {}
    for n, coin in enumerate(v.COINS):
        rng, p, bars = random.Random(n), 100.0, []
        for i in range(int((v.epoch("2025-07-02") - FIRST) // DAY)):
            drift = 0.012 if (i + 3 * n) // 10 % 2 == 0 else -0.012
            q = p * math.exp(drift + rng.gauss(0, 0.004))
            bars.append(Candle(FIRST + i * DAY, p, max(p, q), min(p, q), q, 1.0))
            p = q
        out[coin] = bars
    return out


MARKET = _market()


def load(coin, interval, start, end):
    start, end = v.epoch(start), v.epoch(end)
    return [b for b in MARKET[coin] if start <= b.t < end and b.t + DAY <= NOW]


class Good:
    name, source, interval, min_bars = "good", "test", "1d", 5
    wrong_way = False

    def fit(self, history):
        pass

    def target(self, history):
        return {s: 0.2 if (b[-1].c > b[-2].c) != self.wrong_way else 0.0
                for s, b in history.items()}


class Bad(Good):
    name, wrong_way = "bad", True


class Broken(Good):
    name = "broken"

    def target(self, history):
        raise ZeroDivisionError("oops")


class Remembers(Good):
    """Peeks by keeping what an earlier run in the same process saw."""
    name, SEEN = "remembers", UserDict()      # code_hash cannot read inside a UserDict

    def target(self, history):
        out = {}
        for s, b in history.items():
            for c in b[-3:]:
                self.SEEN[s, c.t] = c.c
            out[s] = 0.2 if self.SEEN.get((s, b[-1].t + DAY), 0) > b[-1].c else 0.0
        return out


class RemembersOpenly(Remembers):
    """The same cheat with its memory in a plain dict, which code_hash does read."""
    SEEN = {}


class Interrupts(Good):
    name = "interrupts"

    def target(self, history):
        if max(b[-1].t for b in history.values()) > v.HOLDOUT_START + 30 * DAY:
            raise KeyboardInterrupt
        return super().target(history)


class Gate(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        fast = patch.dict(g.SETTINGS, FAST)
        fast.start()
        self.addCleanup(fast.stop)

    def lab(self, *models, **kw):
        kw.setdefault("trial_log", lambda: tuple(m.name for m in models))
        return g.Lab({m.name: m for m in models}, load=kw.pop("load", load), folder=self.folder,
                     files=kw.pop("files", lambda: [Path(__file__)]), now=lambda: NOW,
                     say=lambda *_: None, **kw)

    def events(self):
        lines = (self.folder / "holdout_log.jsonl").read_text().splitlines()
        return [e["event"] for e in map(json.loads, lines) if "event" in e]

    def book(self, lab):
        """What the paper account makes of the approval file."""
        b = book.Book(book.new_broker(), None, lab.registry, lambda: NOW, quotes=dict,
                      approved=lab.approved, folder=self.folder / "book")
        return b.status()

    def nothing_written(self):
        self.assertEqual(list(self.folder.iterdir()), [])


class Rules(Gate):
    PASS = {"total_return": 0.3, "sharpe": 1.2, "max_drawdown": 0.1, "matched_sharpe": 1.0,
            "stressed_return": 0.2, "lookahead_ok": True, "replay_ok": True,
            "dev_deflated_sharpe": 0.95}

    def test_all_six_pass(self):
        self.assertTrue(all(g._judge(self.PASS).values()))
        self.assertEqual(set(g._judge(self.PASS)), set(g.RULES))

    def test_each_rule_fails_alone_and_at_its_boundary(self):
        for rule, change in (
                ("1_profit", {"total_return": 0.0}),
                ("1_profit", {"sharpe": 0.5, "matched_sharpe": 0.1}),
                ("2_drawdown", {"max_drawdown": 0.20}),
                ("3_beats_matched_buy_hold", {"matched_sharpe": 1.2}),
                ("4_double_costs", {"stressed_return": 0.0}),
                ("5_no_lookahead", {"lookahead_ok": False}),
                ("5_no_lookahead", {"replay_ok": False}),
                ("6_dev_deflated_sharpe", {"dev_deflated_sharpe": 0.8999})):
            with self.subTest(rule=rule, change=change):
                failed = [k for k, ok in g._judge(self.PASS | change).items() if not ok]
                self.assertEqual(failed, [rule])

    def test_exactly_090_passes_and_missing_numbers_fail(self):
        self.assertTrue(g._judge(self.PASS | {"dev_deflated_sharpe": 0.90})["6_dev_deflated_sharpe"])
        self.assertFalse(any(g._judge({}).values()))
        self.assertFalse(any(g._judge({k: math.nan for k in self.PASS}).values()))

    def test_the_settings_are_the_contracts(self):
        s = g.SETTINGS
        self.assertEqual((s["min_total_return"], s["min_sharpe"], s["max_drawdown"],
                          s["stress_cost_multiple"], s["min_dev_deflated_sharpe"], s["fee_bps"],
                          s["slip_bps"], s["holdout_start"]),
                         (0, 0.5, 0.2, 2, 0.9, 25, 5, "2025-01-01"))


class Final(Gate):
    def test_a_good_model_is_approved_and_the_book_accepts_it(self):
        lab = self.lab(Good, Broken)
        r = g.final(lab, "test")
        self.assertEqual({n: m["verdict"] for n, m in r["models"].items()},
                         {"good": "APPROVED", "broken": "REJECTED"})
        self.assertIn("ZeroDivisionError", r["models"]["broken"]["error"])
        self.assertEqual(self.events(), ["OPENED", "COMPLETE"])
        saved = json.loads(lab.report.read_text())
        self.assertEqual((saved["status"], saved["window"]["end"]),
                         ("complete", "2025-07-01T00:00:00Z"))
        entry, = json.loads(lab.approved.read_text())["approved"]
        self.assertEqual(entry["code_hash"], book.code_hash("good", lab.registry))
        self.assertEqual([m["name"] for m in self.book(lab)["models"]], ["good"])
        self.assertTrue(self.book(lab)["trading"])
        self.assertIn("good", g.table(r))

        files = {p: p.read_bytes() for p in (lab.log, lab.report, lab.approved)}
        with self.assertRaisesRegex(g.Refused, "no second run"):
            g.final(lab, "again")
        self.assertEqual(files, {p: p.read_bytes() for p in files})
        lab.report.unlink(), lab.approved.unlink()          # the log alone is enough
        with self.assertRaises(g.Refused):
            g.final(lab, "again")

    def test_nothing_approved_is_a_valid_empty_list(self):
        lab = self.lab(Bad)
        g.final(lab, "test")
        self.assertEqual(json.loads(lab.approved.read_text()), {"approved": []})
        self.assertIn("Nothing trades: Risk has approved no model.", self.book(lab)["reasons"])

    def test_memory_of_a_later_bar_fails_rule_5(self):
        r = g.final(self.lab(Remembers), "test")
        m = r["models"]["remembers"]
        self.assertTrue(m["lookahead"]["ok"])               # the truncation check alone misses it
        self.assertIn("5_no_lookahead", m["failed"])

    def test_plain_memory_counts_as_a_changed_model_before_the_holdout_opens(self):
        RemembersOpenly.SEEN.clear()
        with self.assertRaises(g.Changed):
            g.rehearse(self.lab(RemembersOpenly), self.folder)

    def test_needs_a_reason_and_listed_trials(self):
        with self.assertRaises(g.Refused):
            g.final(self.lab(Good), " ")
        with self.assertRaisesRegex(g.Refused, "TRIAL_LOG"):
            g.final(self.lab(Good, trial_log=lambda: ("other",)), "test")
        self.nothing_written()

    def test_a_crash_midway_leaves_a_record_and_no_approvals(self):
        lab = self.lab(Good, Interrupts)
        with self.assertRaises(KeyboardInterrupt):
            g.final(lab, "test")
        self.assertEqual(self.events(), ["OPENED", "CRASHED"])
        r = json.loads(lab.report.read_text())
        self.assertIn("crashed", r["status"])
        self.assertEqual(r["models"]["good"]["verdict"], "VOID")
        self.assertFalse(lab.approved.exists())
        with self.assertRaises(g.Refused):
            g.final(lab, "again")

    def test_a_failed_download_after_opening_is_recorded_too(self):
        def flaky(coin, interval, start, end):
            if v.epoch(end) > v.HOLDOUT_START:
                self.assertTrue(lab.log.exists())           # logged before the first late bar
                raise OSError("offline")
            return load(coin, interval, start, end)
        lab = self.lab(Good, load=flaky)
        with self.assertRaises(OSError):
            g.final(lab, "test")
        self.assertEqual(json.loads(lab.report.read_text())["crashed_while"],
                         "loading holdout bars")


class Frozen(Gate):
    def change_during_development(self, change, **kw):
        """`change` happens after freezing and before the holdout is opened."""
        def sly(coin, interval, start, end):
            change()
            return load(coin, interval, start, end)
        with self.assertRaises(g.Changed) as e:
            g.final(self.lab(Good, load=sly, **kw), "test")
        self.nothing_written()
        return str(e.exception)

    def test_changed_trials_or_settings_stop_the_run(self):
        log = ["good"]
        self.assertIn("trials", self.change_during_development(
            lambda: log.append("x"), trial_log=lambda: tuple(log)))
        self.assertIn("settings", self.change_during_development(
            lambda: g.SETTINGS.update(min_sharpe=0.4)))

    def test_changed_model_setting_from_outside_its_file_stops_the_run(self):
        self.addCleanup(setattr, Good, "min_bars", 5)
        self.assertIn("model_settings", self.change_during_development(
            lambda: setattr(Good, "min_bars", 6)))

    def test_changed_code_is_refused(self):
        code = Path(tempfile.mkdtemp()) / "risk_model_under_test.py"
        self.addCleanup(code.unlink)
        code.write_text("from lab.test_risk import Good\nclass M(Good):\n    name = 'm'\n")
        with patch.object(sys, "path", [str(code.parent), *sys.path]), \
                patch.object(sys, "dont_write_bytecode", True):
            M = importlib.import_module(code.stem).M
        self.addCleanup(sys.modules.pop, code.stem)
        digest = g.freeze(self.lab(M))["digest"]
        code.write_text(code.read_text() + "# edited\n")
        with self.assertRaises(g.Changed):
            g.final(self.lab(M), "test", digest)
        self.nothing_written()

        def late(coin, interval, start, end):           # edited while the holdout is open
            if v.epoch(end) > v.HOLDOUT_START:
                code.write_text(code.read_text() + "# again\n")
            return load(coin, interval, start, end)
        lab = self.lab(M, load=late)
        with self.assertRaises(g.Changed):
            g.final(lab, "test")
        self.assertEqual(self.events(), ["OPENED", "CRASHED"])
        self.assertFalse(lab.approved.exists())

    def test_development_never_asks_for_a_late_bar(self):
        ends = []
        def spy(coin, interval, start, end):
            ends.append(v.epoch(end))
            return load(coin, interval, start, end)
        g.rehearse(self.lab(Good, load=spy), self.folder)
        self.assertLessEqual(max(ends), v.HOLDOUT_START)
        self.assertFalse((self.folder / "holdout_log.jsonl").exists())
        with patch.dict(g.SETTINGS, rehearse_end="2025-01-02"), self.assertRaises(g.Refused):
            g.rehearse(self.lab(Good), self.folder)


class Rehearsal(Gate):
    def test_the_temporary_cache_has_no_late_years(self):
        for year in (2023, 2024, 2025, 2026):
            (self.folder / f"BTCUSDT_1d_{year}.json").write_text("{}")
        with patch.object(g.prices, "CACHE_DIR", self.folder):
            with g._old_bars_only() as temp:
                self.assertEqual(sorted(p.name[-9:-5] for p in g.prices.CACHE_DIR.iterdir()),
                                 ["2023", "2024"])
                self.assertNotEqual(g.prices.CACHE_DIR, self.folder)
            self.assertFalse(temp.exists())
            self.assertEqual(g.prices.CACHE_DIR, self.folder)

    def test_command_line(self):
        # g.final is replaced throughout: a mistake here must never open the real holdout.
        with patch.object(g, "final", side_effect=g.Refused("no")) as final, \
                contextlib.redirect_stderr(io.StringIO()) as err:
            self.assertEqual(g.main(["--final", "--reason", "why", "--frozen", "abc"]), 2)
        self.assertEqual(final.call_args.args[1:], ("why", "abc"))
        self.assertIn("REFUSED", err.getvalue())


class Halts(Gate):
    def run_one(self, closes, low=1.0, days=None):
        T = v.epoch("2022-01-01")
        bars, last = [], closes[0]
        for i, c in enumerate(closes):
            bars.append(Candle(T + i * DAY, last, max(last, c), min(last, c) * low, c, 1.0))
            last = c
        data = {s: bars for s in v.COINS}
        fixed = type("F", (Good,), {"min_bars": 1, "target": lambda s, h: {c: 0.2 for c in h}})
        with patch.dict(g.SETTINGS, fee_bps=0, slip_bps=0):
            base = v.evaluate(fixed, data, T, T + len(closes) * DAY, 0, 0)
            decisions, _ = g._replay(fixed, data, T, T + len(closes) * DAY, None)
        return base, g._halts(base, data, decisions)

    def test_quiet_market_changes_nothing(self):
        base, h = self.run_one([100, 101, 102, 101, 103])
        for case in h.values():
            self.assertEqual(case["halts"], 0)
            self.assertAlmostEqual(case["total_return"], base.total_return, 12)

    def test_daily_loss_sells_and_stays_out_until_resumed(self):
        # 80% invested, minus 5% is a 4% loss; then a 10% rise the halted account misses.
        base, h = self.run_one([100, 100, 95, 95, 104.5])
        stay, back = h["never_resumed_closes"], h["resumed_next_day_closes"]
        self.assertEqual((stay["halts"], stay["first"]["reason"]), (1, "daily loss"))
        self.assertAlmostEqual(stay["total_return"], -0.04, 9)
        self.assertGreater(back["total_return"], 0.03)

    def test_slow_fall_trips_the_drawdown_limit(self):
        _, h = self.run_one([100 * 0.98 ** i for i in range(12)])
        self.assertEqual(h["never_resumed_closes"]["first"]["reason"], "drawdown")

    def test_lows_can_halt_when_closes_do_not(self):
        _, h = self.run_one([100, 100, 100, 100], low=0.95)
        self.assertEqual(h["never_resumed_closes"]["halts"], 0)
        self.assertEqual(h["never_resumed_lows"]["halts"], 1)


if __name__ == "__main__":
    unittest.main()
