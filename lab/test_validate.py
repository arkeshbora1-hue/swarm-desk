import contextlib
import io
import json
import math
import random
import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest.mock import patch

from lab import validate as v
from market import Candle

DAY = v.DAY
T0 = v.epoch("2022-01-01")
REAL_LOG = v.HOLDOUT_LOG
_before = None


def setUpModule():
    global _before
    _before = REAL_LOG.read_bytes() if REAL_LOG.exists() else None


def tearDownModule():
    now = REAL_LOG.read_bytes() if REAL_LOG.exists() else None
    assert now == _before, "the tests touched the real holdout log"


def bars(prices, start=T0, step=DAY, skip=()):
    """prices: a list of (open, close), or of closes with each open at the last close."""
    out, last = [], None
    for i, p in enumerate(prices):
        o, c = p if isinstance(p, tuple) else (last or p, p)
        last = c
        if i not in skip:
            out.append(Candle(start + i * step, o, max(o, c), min(o, c), c, 1.0))
    return out


def walk(n, seed, step=DAY, start=T0, drift=0.0, vol=0.02):
    rng, p, out = random.Random(seed), 100.0, []
    for _ in range(n):
        p *= math.exp(rng.gauss(drift, vol))
        out.append(p)
    return bars(out, start, step)


class Model:
    """A strategy whose target is fn(history)."""
    source = "test"

    def __init__(self, fn, interval="1d", min_bars=1, name="test"):
        self.fn, self.interval, self.min_bars, self.name = fn, interval, min_bars, name
        self.fits = []

    def fit(self, history):
        self.fits.append({s: b[-1].t for s, b in history.items()})

    def target(self, history):
        return self.fn(history)


def fixed(w, **kw):
    return lambda: Model(lambda h: {s: w for s in h}, **kw)


def run(factory, data, n, start=T0, fee_bps=0, slip_bps=0, **kw):
    return v.evaluate(factory, data, start, T0 + n * DAY, fee_bps, slip_bps, **kw)


class Engine(unittest.TestCase):
    def test_decides_on_the_close_and_fills_at_the_next_open(self):
        # Bar 0 closes; bar 1 opens at 200, not at bar 0's close of 100, and closes at 220.
        data = {"BTCUSDT": bars([(100, 100), (200, 220)])}
        r = run(fixed(0.25), data, 2)
        self.assertAlmostEqual(r.total_return, 0.25 * 0.10)
        self.assertEqual([t for t, _ in r.equity], [T0, T0 + DAY, T0 + 2 * DAY])
        self.assertEqual(r.trades, 1)
        self.assertAlmostEqual(r.exposure, (0 + 0.25 * 1.1 / 1.025) / 2)

    def test_last_close_before_start_decides_the_first_fill(self):
        data = {"BTCUSDT": bars([(100, 100), (100, 120)])}
        r = run(fixed(0.25), data, 2, start=T0 + DAY)
        self.assertAlmostEqual(r.total_return, 0.05)

    def test_costs_are_exact_on_entry_and_exit(self):
        # Flat price. Buy 0.25 of equity, then sell all of it.
        data = {"BTCUSDT": bars([(100, 100)] * 4)}
        r = run(lambda: Model(lambda h: {"BTCUSDT": 0.25 if len(h["BTCUSDT"]) < 2 else 0.0}),
                data, 4, fee_bps=100, slip_bps=200)
        buy, sell = 0.25 * 1.02, 0.25 * 0.98
        self.assertAlmostEqual(r.fees, 0.01 * (buy + sell), 12)
        self.assertAlmostEqual(r.slippage, 0.01, 12)
        self.assertAlmostEqual(r.total_return, -(r.fees + r.slippage), 12)
        self.assertEqual(r.trades, 2)
        self.assertEqual(r.equity[-1][1], r.equity[-2][1])     # fully out, nothing left over

    def test_putting_back_drift_costs_money_but_small_drift_is_left(self):
        # 100 to 120 takes 0.25 to 0.3/1.05 = 0.2857: more than 2 points off, so it is trimmed.
        data = {"BTCUSDT": bars([(100, 100), (100, 120), (120, 120), (120, 120)])}
        r = run(fixed(0.25), data, 4, fee_bps=100)
        value = 1 - 0.0025 + 0.05                       # after the entry fee and the gain
        trimmed = 0.30 - 0.25 * value
        self.assertEqual(r.trades, 2)
        self.assertAlmostEqual(r.fees, 0.0025 + 0.01 * trimmed, 12)
        small = {"BTCUSDT": bars([(100, 100), (100, 105), (105, 105), (105, 105)])}
        self.assertEqual(run(fixed(0.25), small, 4).trades, 1)

    def test_total_over_the_cap_is_brought_back(self):
        # Each coin drifts from 0.20 to 0.24/1.16 = 0.207 (inside its band), the total to 0.828.
        data = {s: bars([(100, 100), (100, 120), (120, 120), (120, 120)]) for s in v.COINS}
        self.assertEqual(run(fixed(0.20), data, 4).trades, 8)

    def test_bad_targets_are_refused(self):
        data = {s: bars([100] * 3) for s in v.COINS}
        for bad in ({"BTCUSDT": math.nan}, {"BTCUSDT": math.inf}, {"BTCUSDT": -0.01},
                    {"BTCUSDT": 0.26}, {"DOGEUSDT": 0.1}, {"BTCUSDT": None}, {"BTCUSDT": "0.1"},
                    {"BTCUSDT": True}, {s: 0.21 for s in v.COINS}, None, [0.1]):
            with self.subTest(bad=bad), self.assertRaises(v.BadTarget):
                run(lambda: Model(lambda h: bad), data, 3)
        run(fixed(0.20), data, 3)

    def test_history_holds_only_closed_bars(self):
        data, seen = {"BTCUSDT": walk(30, 1)}, []
        run(lambda: Model(lambda h: seen.append((len(h["BTCUSDT"]), h["BTCUSDT"][-1].t)) or {}),
            data, 25, start=T0 + 10 * DAY)
        self.assertEqual(seen, [(n, T0 + (n - 1) * DAY) for n in range(10, 25)])

    def test_editing_the_history_is_an_error(self):
        with self.assertRaises(v.ImpureStrategy):
            run(lambda: Model(lambda h: h["BTCUSDT"].pop() and {}), {"BTCUSDT": walk(5, 1)}, 5)

    def test_files_are_off_limits_even_if_the_error_is_swallowed(self):
        def peek(h):
            with contextlib.suppress(Exception):
                open("data/anything.json")
            return {}
        with self.assertRaises(v.ImpureStrategy):
            run(lambda: Model(peek), {"BTCUSDT": walk(5, 1)}, 5)

    def test_refit_uses_past_bars_on_schedule(self):
        model = Model(lambda h: {}, min_bars=3)
        run(lambda: model, {"BTCUSDT": walk(20, 1)}, 20, refit_days=5)
        self.assertEqual([(f["BTCUSDT"] - T0) / DAY for f in model.fits], [2, 7, 12, 17])
        once = Model(lambda h: {}, min_bars=3)
        run(lambda: once, {"BTCUSDT": walk(20, 1)}, 20)
        self.assertEqual(len(once.fits), 1)
        own = Model(lambda h: {}, min_bars=3)
        own.refit_days = 10
        self.assertEqual(run(lambda: own, {"BTCUSDT": walk(20, 1)}, 20).refit_days, 10)
        self.assertEqual(len(own.fits), 2)

    def test_a_coin_that_starts_late_joins_when_ready(self):
        data = {"BTCUSDT": bars([100] * 10), "SOLUSDT": bars([50] * 5, start=T0 + 5 * DAY)}
        seen, model = [], Model(lambda h: seen.append(sorted(h)) or {s: 0.2 for s in h}, min_bars=2)
        r = run(lambda: model, data, 10)
        self.assertEqual(seen, [["BTCUSDT"]] * 5 + [["BTCUSDT", "SOLUSDT"]] * 3)
        self.assertEqual(len(model.fits), 2)
        self.assertEqual((r.trades, r.missing_bars), (2, 0))

    def test_a_gap_blocks_trading_and_keeps_the_last_price(self):
        # BTC has no bar 2, so the exit wanted after bar 1 waits and fills at bar 3's open of 80.
        data = {"BTCUSDT": bars([(100, 100), (100, 100), (90, 90), (80, 80), (70, 70)], skip={2}),
                "ETHUSDT": bars([10] * 5)}
        r = run(lambda: Model(lambda h: {"BTCUSDT": 0.25 * (h["BTCUSDT"][-1].t == T0)}), data, 5)
        self.assertEqual([round(x, 6) for _, x in r.equity], [1, 1, 1, 1, 0.95, 0.95])
        self.assertEqual((r.trades, r.missing_bars), (2, 1))

    def test_a_stuck_coin_counts_against_the_total(self):
        coins = ["A", "B", "C", "D"]
        data = {s: bars([100] * 5, skip={2} if s == "A" else ()) for s in coins}
        # A is held at 0.25 but has no bar 2, when the model asks for 0.25 each of B, C and D.
        r = run(lambda: Model(lambda h: {"A": 0.25} if len(h["B"]) == 1 else
                              {s: 0.25 for s in "BCD"}), data, 3)
        self.assertAlmostEqual(r.exposure, (0 + 0.25 + 0.80) / 3)

    def test_a_gap_in_every_coin_keeps_calendar_time(self):
        r = run(fixed(0.2), {"BTCUSDT": bars([100] * 6, skip={3})}, 6)
        self.assertEqual(len(r.equity), 7)

    def test_wrong_or_broken_bars_are_refused(self):
        good = walk(6, 1)
        for broken in (walk(6, 1, step=4 * 3600), good + good[-1:], good[::-1],
                       bars([100, 100, 100], start=T0 + 60), bars([100, math.nan, 100]),
                       bars([100, 0, 100])):
            with self.subTest(first=broken[0].t), self.assertRaises(ValueError):
                run(fixed(0.1), {"BTCUSDT": broken}, 6)
        with self.assertRaises(ValueError):
            run(fixed(0.1), {"BTCUSDT": good}, 9, start=T0 + 8 * DAY)


class Measures(unittest.TestCase):
    def test_sharpe_is_annualised_for_365_days(self):
        # Returns +1% and -0.5% in turn: mean 0.25%, sample sd 0.75% * sqrt(n / (n - 1)).
        for step, periods in ((DAY, 365), (4 * 3600, 2190)):
            equity = [(0, 1.0)]
            for i in range(100):
                equity.append(((i + 1) * step, equity[-1][1] * (0.995 if i % 2 else 1.01)))
            self.assertAlmostEqual(v.sharpe_ratio(equity, step),
                                   0.25 / 0.75 * math.sqrt(99 / 100) * math.sqrt(periods), 9)
        self.assertEqual(v.sharpe_ratio([(0, 1.0), (1, 1.0), (2, 1.0)], DAY), 0.0)

    def test_drawdown_years_and_cagr(self):
        start = v.epoch("2022-12-30")
        data = {"BTCUSDT": bars([(100, 100), (100, 100), (100, 200), (200, 100)], start)}
        r = v.evaluate(fixed(0.25), data, start, start + 4 * DAY, 0, 0)
        # Up 25% on 1 Jan, trimmed to 0.25 of 1.25 at 200, then that part halves.
        self.assertAlmostEqual(r.max_drawdown, 0.125)
        self.assertEqual(list(r.by_year), [2022, 2023])
        self.assertAlmostEqual(r.by_year[2022], 0.0)
        self.assertAlmostEqual(r.by_year[2023], 1.25 * 0.875 - 1)
        self.assertAlmostEqual(1 + r.cagr, (1 + r.total_return) ** (365 / 4))

    def test_buy_and_hold_and_baselines(self):
        data = {"BTCUSDT": bars([(100, 100), (100, 300)]), "ETHUSDT": bars([(10, 10), (10, 10)])}
        rows = v.compare([fixed(0.0)], data, T0, T0 + 2 * DAY, fee_bps=100, slip_bps=200)
        self.assertEqual([r.name for r in rows],
                         ["test", "cash", "buy and hold", "BTC-only buy and hold"])
        paid = 1.02 * 1.01
        self.assertEqual(rows[1].total_return, 0)
        self.assertAlmostEqual(rows[2].total_return, 2 / paid - 1)
        self.assertAlmostEqual(rows[3].total_return, 3 / paid - 1)
        self.assertEqual(rows[0].buy_hold_return, rows[2].total_return)

    def test_matched_buy_and_hold_keeps_the_models_exposure(self):
        data = {s: walk(400, i, vol=0.03) for i, s in enumerate(v.COINS)}
        for w in (0.02, 0.1, 0.2):
            r = run(fixed(w), data, 400, start=T0 + 5 * DAY, fee_bps=25, slip_bps=5)
            m = v.matched_buy_hold(r, data)
            self.assertLess(abs(m.exposure - r.exposure), 0.01)
            self.assertGreater(m.fees, 0)
        # Free of costs, holding part in cash leaves the basket's Sharpe almost unchanged.
        free = run(fixed(0.1), data, 400, start=T0 + 5 * DAY)
        whole = v.compare([fixed(0.1)], data, T0 + 5 * DAY, T0 + 400 * DAY, 0, 0)[2]
        self.assertAlmostEqual(v.matched_buy_hold(free, data).sharpe, whole.sharpe, delta=0.1)


class Deflation(unittest.TestCase):
    def test_worked_example(self):
        # The paper's example: annual Sharpe 2.5 over 1250 days (250 a year), skew -3,
        # kurtosis 10, 100 trials whose annual Sharpes have variance 0.5.
        # By hand: Z(0.99) = 2.32635, Z(1 - 1/(100e)) = 2.68, so
        # SR0 = sqrt(0.002) * (0.42278 * 2.32635 + 0.57722 * 2.68) = 0.1132
        # and DSR = Phi((0.15811 - 0.1132) * sqrt(1249) / sqrt(1 + 0.47434 + 0.05625)) = 0.900.
        self.assertAlmostEqual(v.expected_max_sharpe(100, 0.5 / 250), 0.1132, 4)
        got = v.deflated_sharpe(2.5 / math.sqrt(250), 1250, -3, 10, 100, 0.5 / 250)
        self.assertAlmostEqual(got, 0.9004, 3)

    def test_one_trial_with_normal_returns(self):
        # No selection: Phi(0.1 * sqrt(100) / sqrt(1 + 0.5 * 0.01)) = Phi(0.99751) = 0.84074
        self.assertAlmostEqual(v.deflated_sharpe(0.1, 101, 0, 3, 1, 1.0), 0.84074, 4)

    def test_direction(self):
        base = v.deflated_sharpe(0.1, 500, 0, 3, 5, 0.002)
        self.assertLess(v.deflated_sharpe(0.1, 500, 0, 3, 50, 0.002), base)
        self.assertLess(v.deflated_sharpe(0.1, 500, -2, 3, 5, 0.002), base)
        self.assertLess(v.deflated_sharpe(0.1, 500, 0, 12, 5, 0.002), base)

    def test_moments_are_daily_for_both_intervals(self):
        # Daily returns 10%, 0, 0, 0: mean 0.025, m2 = 0.001875, skew 2/sqrt(3), kurtosis 7/3.
        daily = [(0, 1.0)] + [(d * DAY, 1.1) for d in (1, 2, 3, 4)]
        noisy = sorted(daily + [(d * DAY + 14_400, 5.0) for d in range(4)])
        for equity in (daily, noisy):
            sr, days, skew, kurt = v.daily_moments(equity)
            self.assertEqual(days, 4)
            self.assertAlmostEqual(sr, 0.025 / math.sqrt(0.001875))
            self.assertAlmostEqual(skew, 2 / math.sqrt(3))
            self.assertAlmostEqual(kurt, 7 / 3)

    def test_compare_counts_every_trial(self):
        data = {"BTCUSDT": walk(300, 3, drift=0.003)}
        window = data, T0, T0 + 300 * DAY
        alone = v.compare([fixed(0.25)], *window)[0]
        two = v.compare([fixed(0.25), fixed(0.24)], *window, trials=1)[0]
        many = v.compare([fixed(0.25)], *window, trials=50)[0]
        self.assertEqual([alone.trials, two.trials, many.trials], [1, 2, 50])
        # Two near-copies have almost no spread, yet choosing between them still counts.
        self.assertGreater(alone.deflated_sharpe, two.deflated_sharpe)
        self.assertGreater(two.deflated_sharpe, many.deflated_sharpe)

    def test_best_of_many_random_models_does_not_pass(self):
        data = {"BTCUSDT": walk(500, 11)}

        def coin_flip(seed):
            return lambda: Model(lambda h: {"BTCUSDT": 0.25 * (random.Random(
                f"{seed}/{len(h['BTCUSDT']) // 10}").random() > 0.5)})
        rows = v.compare([coin_flip(i) for i in range(20)], data, T0, T0 + 500 * DAY, 0, 0)
        self.assertLess(max(r.deflated_sharpe for r in rows if r.kind == "model"), 0.90)


class Lookahead(unittest.TestCase):
    N = 120

    def setUp(self):
        self.data = {"BTCUSDT": walk(self.N, 5), "ETHUSDT": walk(self.N, 6)}

    def check(self, factory, **kw):
        whole = {s: list(b) for s, b in self.data.items()}
        report = v.check_lookahead(factory, self.data, T0, T0 + self.N * DAY, **kw)
        self.assertEqual(self.data, whole)            # put back exactly
        return report

    def cheat(self, h):
        """Reads tomorrow's bar from the list the caller loaded."""
        known, everything = h["BTCUSDT"], self.data["BTCUSDT"]
        ahead = everything[len(known):len(known) + 1]
        return {"BTCUSDT": 0.25 if ahead and ahead[0].c > ahead[0].o else 0.0}

    def test_cheat_looks_brilliant_and_is_caught(self):
        r = run(lambda: Model(self.cheat), self.data, self.N)
        self.assertGreater(r.sharpe, 5)
        report = self.check(lambda: Model(self.cheat))
        self.assertFalse(report.ok)
        self.assertIn("without later bars", report.problems[0])

    def test_cheat_in_fit_is_caught(self):
        outer = self

        class FitCheat(Model):
            def fit(self, history):
                self.top = max(c.c for c in outer.data["BTCUSDT"])

            def target(self, history):
                return {"BTCUSDT": 0.25 * history["BTCUSDT"][-1].c / self.top}
        self.assertFalse(self.check(lambda: FitCheat(None)).ok)

    def test_cheat_that_crashes_without_the_future_is_caught(self):
        def crash(h):
            i = min(len(h["BTCUSDT"]), self.N - 1)
            return {"BTCUSDT": 0.25 * (self.data["BTCUSDT"][i].c > 100)}
        self.assertFalse(self.check(lambda: Model(crash)).ok)

    def test_honest_model_passes(self):
        def trend(h):
            return {s: 0.25 * (b[-1].c > sum(c.c for c in b[-10:]) / 10) for s, b in h.items()}
        report = self.check(lambda: Model(trend, min_bars=10), refit_days=20)
        self.assertEqual((report.ok, report.pure, report.problems), (True, True, []))
        self.assertGreaterEqual(report.checked, 12)

    def test_state_and_chance_are_reported(self):
        class Stateful(Model):
            calls = 0

            def target(self, history):
                self.calls += 1
                return {"BTCUSDT": 0.001 * self.calls}
        report = self.check(lambda: Stateful(None))
        self.assertEqual((report.ok, report.pure), (True, False))
        rng = random.Random(1)
        report = self.check(lambda: Model(lambda h: {"BTCUSDT": rng.random() / 4}))
        self.assertFalse(report.ok)
        self.assertTrue(any("random" in p for p in report.problems))


class Holdout(unittest.TestCase):
    """Synthetic prices and a temporary log only."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.log = Path(folder.name) / "log.jsonl"
        p = patch.object(v, "HOLDOUT_LOG", self.log)
        p.start()
        self.addCleanup(p.stop)
        self.start = v.HOLDOUT_START - 5 * DAY
        self.data = {"BTCUSDT": walk(10, 1, start=self.start)}

    def test_locked_without_a_reason(self):
        late = v.HOLDOUT_START + DAY
        for call in (v.evaluate, v.check_lookahead, lambda f, *a, **k: v.compare([f], *a, **k)):
            for kw in ({}, {"holdout_reason": ""}, {"holdout_reason": "  "}):
                with self.assertRaises(v.HoldoutLocked):
                    call(fixed(0.1), self.data, self.start, late, **kw)
        with self.assertRaises(v.HoldoutLocked):
            v.evaluate(fixed(0.1), self.data, "2024-12-27", "2025-01-02")
        self.assertFalse(self.log.exists())

    def test_up_to_the_boundary_is_open_and_later_bars_are_dropped(self):
        r = v.evaluate(fixed(0.1), self.data, self.start, "2025-01-01")
        self.assertEqual(r.equity[-1][0], v.HOLDOUT_START)
        self.assertFalse(self.log.exists())

    def test_each_use_is_logged(self):
        late = v.HOLDOUT_START + 5 * DAY
        v.evaluate(fixed(0.1, name="m"), self.data, self.start, late, holdout_reason="synthetic")
        r = v.compare([fixed(0.1, name="n")], self.data, self.start, late,
                      holdout_reason="synthetic")[0]
        v.matched_buy_hold(r, self.data)
        rows = [json.loads(line) for line in self.log.read_text().splitlines()]
        self.assertEqual([x["model"] for x in rows], ["m", "n"])
        for x in rows:
            self.assertEqual((x["reason"], len(x["code_hash"])), ("synthetic", 64))
            self.assertTrue(x["time"].endswith("+00:00"))

    def test_logged_even_if_the_run_fails(self):
        with self.assertRaises(v.BadTarget):
            v.evaluate(fixed(0.5), self.data, self.start, v.HOLDOUT_START + 5 * DAY,
                       holdout_reason="synthetic")
        self.assertEqual(len(self.log.read_text().splitlines()), 1)

    def test_code_hash_follows_the_settings(self):
        a, b = v.code_hash(fixed(0.1, min_bars=5)), v.code_hash(fixed(0.1, min_bars=6))
        self.assertNotEqual(a, b)
        self.assertEqual(a, v.code_hash(fixed(0.1, min_bars=5)))


class CommandLine(unittest.TestCase):
    def call(self, *argv, registry=None):
        asked = []

        def load(symbol, interval, start, end):
            asked.append(end)
            return walk(500, symbol, start=v.epoch("2021-01-01"))
        prices, models = types.ModuleType("lab.data"), types.ModuleType("lab.models")
        prices.load = load
        models.REGISTRY = registry or {"steady": fixed(0.2), "broken": fixed(0.9)}
        out = io.StringIO()
        import lab
        with patch.dict(sys.modules, {"lab.data": prices, "lab.models": models}), \
                patch.object(lab, "data", prices, create=True), \
                patch.object(lab, "models", models, create=True), \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            try:
                code = v.main(list(argv))
            except SystemExit as e:
                code = e.code
        self.assertTrue(all(end <= v.HOLDOUT_START for end in asked))
        return code, out.getvalue()

    def test_table(self):
        code, text = self.call("--start", "2021-06-01", "--checks")
        for word in ("steady", "cash", "BTC-only buy and hold", "2021", "2 trials",
                     "PROBLEM broken: BadTarget"):
            self.assertIn(word, text)
        self.assertEqual(code, 1)

    def test_one_model_still_counts_all_trials(self):
        code, text = self.call("steady", "--start", "2021-06-01")
        self.assertEqual(code, 0, text)
        self.assertIn("2 trials", text)

    def test_every_model_failing_still_prints(self):
        code, text = self.call(registry={"broken": fixed(0.9)})
        self.assertEqual(code, 1)
        self.assertIn("buy and hold", text)

    def test_cannot_reach_the_holdout(self):
        self.assertEqual(self.call("--end", "2025-01-02")[0], 2)
        self.assertEqual(self.call("nosuch")[0], 2)


class Speed(unittest.TestCase):
    def test_four_years_of_4h_bars(self):
        n, start = 4 * 2190, v.epoch("2021-01-01")
        data = {s: walk(n, i, step=4 * 3600, start=start, vol=0.01) for i, s in enumerate(v.COINS)}

        def trend(h):
            return {s: 0.2 * (b[-1].c > b[-60].c) for s, b in h.items()}
        began = time.perf_counter()
        r = v.evaluate(lambda: Model(trend, "4h", 60), data, start, start + n * 14_400)
        self.assertLess(time.perf_counter() - began, 5)
        self.assertGreater(r.trades, 100)


if __name__ == "__main__":
    unittest.main()
