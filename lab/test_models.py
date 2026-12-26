import math
import random
import unittest

from lab.models import REGISTRY, TRIALS
from lab.models.base import DAY, MAX_COIN, MAX_TOTAL, daily_closes, limit
from lab.models.classic import donchian_long
from lab.models.learned import RidgeForecast, features
from lab.models.ml import Ridge, Standardiser
from market import Candle

START = 18262 * DAY     # 2020-01-01
COINS = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT")
BATCH_1 = ("tsmom_12m", "donchian_ensemble", "xsmom_3w", "vol_managed", "ridge_weekly")


def bars(closes, start=START):
    return [Candle(start + i * DAY, c, c, c, c, 1.0) for i, c in enumerate(closes)]


def walk(seed, days, drift=0.0, vol=0.04):
    rng, p, out = random.Random(seed), 100.0, []
    for _ in range(days):
        p *= math.exp(rng.gauss(drift, vol))
        out.append(p)
    return out


def market_of(days, seed=1, drift=0.001):
    return {c: bars(walk(f"{seed}{c}", days, drift)) for c in COINS}


def cut(data, end):
    return {c: b[:end] for c, b in data.items()}


def planted(days, seed):
    """Each week's drift usually repeats the direction of the week before."""
    data = {}
    for coin in COINS:
        rng, p, out, push = random.Random(f"{seed}{coin}"), 100.0, [], 0.01
        for i in range(days):
            if (START // DAY + i) % 7 == 4 and len(out) > 7:
                push = 0.01 if out[-1] > out[-8] else -0.01
                if rng.random() < 0.2:
                    push = -push
            p *= math.exp(push + rng.gauss(0, 0.02))
            out.append(p)
        data[coin] = bars(out)
    return data


class TrendForecast:
    """Stands in for a fitted model, so the ridge strategy trades in the shared tests."""

    def predict(self, row):
        return 0.02 + 0.2 * row[1]


def make(name):
    m = REGISTRY[name]()
    if name == "ridge_weekly":
        m.model = TrendForecast()
    return m


class Shared(unittest.TestCase):
    def check(self, weights):
        self.assertEqual(set(weights), set(COINS))
        for w in weights.values():
            self.assertTrue(math.isfinite(w) and 0 <= w <= MAX_COIN, w)
        self.assertLessEqual(sum(weights.values()), MAX_TOTAL)

    def test_registry(self):
        self.assertGreaterEqual(TRIALS, len(REGISTRY))
        for name in REGISTRY:
            m = make(name)
            self.assertEqual(m.name, name)
            self.assertIn("http", m.source)
            self.assertEqual(m.interval, "1d")
            self.assertGreater(m.min_bars, 0)

    def test_limits_and_that_every_model_trades(self):
        for drift in (0.004, -0.002):
            data = market_of(1100, drift=drift)
            for name in REGISTRY:
                m, used = make(name), 0
                for end in range(800, 1100, 23):
                    w = m.target(cut(data, end))
                    self.check(w)
                    used += sum(w.values())
                if drift > 0 and name in BATCH_1:   # batch 2 is checked in test_firm_models.py
                    self.assertGreater(used, 0, name)
                if m.refit_days is not None:        # learned: cash until fitted
                    self.assertEqual(REGISTRY[name]().target(data), dict.fromkeys(COINS, 0.0), name)

    def test_deterministic_pure_and_no_lookahead(self):
        data = market_of(900)
        wild = {c: b[:830] + bars([1e6, 1e-3] * 35, START + 830 * DAY) for c, b in data.items()}
        for name in REGISTRY:
            m, seen = make(name), {}
            for end in range(760, 831, 7):
                now = cut(data, end)
                seen[end] = m.target(now)
                self.assertEqual(now, cut(data, end))
            other = make(name)
            other.target(wild)          # having seen a different future must change nothing
            for end in reversed(seen):
                self.assertEqual(other.target(cut(wild, end)), seen[end], name)

    def test_fit_ignores_later_bars(self):
        data = planted(900, 1)
        a, b = RidgeForecast(), RidgeForecast()
        b.fit(data)
        a.fit(cut(data, 700))
        b.fit(cut(data, 700))
        self.assertEqual((a.evidence, a.model.coef), (b.evidence, b.model.coef))

    def test_target_only_changes_on_rebalance_days(self):
        data = market_of(900)
        for name in REGISTRY:
            m, last = make(name), None
            for end in range(780, 900):
                w = m.target(cut(data, end))
                if last is not None and w != last:
                    self.assertEqual((START // DAY + end - 1 - 3) % m.step, 0, name)
                last = w

    def test_short_empty_and_flat_history(self):
        nothing = dict.fromkeys(COINS, 0.0)
        flat = {c: bars([100.0] * 900) for c in COINS}
        for name in REGISTRY:
            m = make(name)
            self.assertEqual(m.target({}), {})
            for n in (0, 1, 2, m.min_bars - 1):
                self.assertEqual(m.target({c: bars(walk(c, n)) for c in COINS}), nothing, (name, n))
            self.assertEqual(m.target(flat), nothing, name)
            for history in ({}, {c: [] for c in COINS}, market_of(50), flat):
                m.fit(history)
            self.assertEqual(m.target(flat), nothing, name)

    def test_gaps_bad_bars_and_a_dead_coin(self):
        data = market_of(1000, drift=0.003)
        broken = (float("nan"), 0.0, -5.0, float("inf"))
        data["BTCUSDT"] = [b for i, b in enumerate(data["BTCUSDT"]) if i % 50 not in (7, 8)]
        data["ETHUSDT"] = [Candle(b.t, 0, 0, 0, broken[i % 4], 0) if i % 97 == 5 else b
                           for i, b in enumerate(data["ETHUSDT"])]
        data["SOLUSDT"] = data["SOLUSDT"][:900]                             # stopped trading
        data["BNBUSDT"] = data["BNBUSDT"][:500] + data["BNBUSDT"][990:]     # long outage
        for name in REGISTRY:
            m = make(name)
            for fitted in (False, True):
                if fitted:
                    m.fit(data)
                w = m.target(data)
                self.check(w)
                self.assertEqual((w["SOLUSDT"], w["BNBUSDT"]), (0.0, 0.0), name)

    def test_missing_newest_bar(self):
        data = market_of(900)
        data["ETHUSDT"] = data["ETHUSDT"][:-1]
        for name in REGISTRY:
            self.check(make(name).target(data))


class Pieces(unittest.TestCase):
    def test_daily_closes(self):
        b, d = bars([1.0, 2.0, 3.0, 4.0]), START // DAY
        self.assertEqual(daily_closes([b[0], b[3]], d + 3, 99), (d, [1.0, 1.0, 1.0, 4.0]))
        self.assertIsNone(daily_closes(b, d + 10, 99))
        late = bars([9.0, 9.5], START + 20 * DAY)
        self.assertEqual(daily_closes(b + late, d + 21, 99), (d + 20, [9.0, 9.5]))

    def test_limit(self):
        w = limit({"a": 9, "b": 0.25, "c": 0.25, "d": 0.25, "e": float("nan"), "f": -1})
        self.assertLessEqual(sum(w.values()), MAX_TOTAL)
        self.assertEqual((w["e"], w["f"]), (0.0, 0.0))

    def test_donchian(self):
        up = [float(i) for i in range(1, 40)]
        self.assertTrue(donchian_long(up, 10))
        self.assertTrue(donchian_long(up + [36.0], 10))       # above the midpoint stop
        self.assertFalse(donchian_long(up + [30.0], 10))      # below it
        self.assertFalse(donchian_long([5.0] * 40, 10))

    def test_band_ignores_small_changes(self):
        m = make("tsmom_12m")
        self.assertEqual(m.decide({"a": 0.10}, {"a": 0.13}), {"a": 0.10})
        self.assertEqual(m.decide({"a": 0.10}, {"a": 0.16}), {"a": 0.16})
        self.assertEqual(m.decide({"a": 0.10}, {"a": 0.0}), {"a": 0.0})

    def test_xsmom_picks_the_leader_and_keeps_it_when_close(self):
        m = make("xsmom_3w")
        s = {"a": 0.05, "b": 0.045, "c": 0.0, "d": -0.1}
        self.assertEqual(m.decide({}, s), {"a": 0.25})
        self.assertEqual(m.decide({"b": 0.25}, s), {"b": 0.25})
        self.assertEqual(m.decide({"c": 0.25}, s), {"a": 0.25})

    def test_vol_managed_cuts_exposure_after_a_volatile_month(self):
        m = make("vol_managed")
        calm = tuple(walk(1, m.lookback, vol=0.02))
        wild = calm[:-28] + tuple(calm[-29] * x / 100 for x in walk(2, 28, vol=0.08))
        self.assertLess(m.signal({"a": wild})["a"], 0.3 * m.signal({"a": calm})["a"])


class Learned(unittest.TestCase):
    def test_standardiser(self):
        s = Standardiser([[1.0, 5.0], [3.0, 5.0]])
        self.assertEqual(s([3.0, 5.0]), [1.0, 0.0])

    def test_ridge_recovers_coefficients_and_shrinks(self):
        rng = random.Random(3)
        rows = [[rng.gauss(5, 2), rng.gauss(-1, 0.1)] for _ in range(2000)]
        ys = [0.5 * (a - 5) / 2 - 0.3 * (b + 1) / 0.1 + 1 + rng.gauss(0, 0.1) for a, b in rows]
        free, tight = Ridge(rows, ys, 0.0), Ridge(rows, ys, 1.0)
        self.assertAlmostEqual(free.coef[0], 0.5, delta=0.03)
        self.assertAlmostEqual(free.coef[1], -0.3, delta=0.03)
        self.assertAlmostEqual(tight.coef[0], 0.25, delta=0.03)

    def test_labels_do_not_overlap_or_pass_the_last_bar(self):
        data, m = market_of(400), RidgeForecast()
        samples = m.samples(data)
        days = [d for d, _ in samples]
        self.assertTrue(all(b - a >= m.HORIZON for a, b in zip(days, days[1:])))
        self.assertLessEqual(days[-1] + m.HORIZON, START // DAY + 399)
        shorter = m.samples(cut(data, 300))
        self.assertEqual(shorter, samples[:len(shorter)])

    def test_finds_a_planted_signal(self):
        for seed in range(3):
            data, m, again = planted(1000, seed), RidgeForecast(), RidgeForecast()
            m.fit(data)
            self.assertIsNotNone(m.model, m.evidence)
            self.assertGreater(m.model.coef[0], 0.2)
            again.fit(data)
            self.assertEqual(again.model.coef, m.model.coef)

    def test_rarely_finds_anything_in_noise(self):
        hits = 0
        for seed in range(20):
            m = RidgeForecast()
            m.fit(market_of(800, seed=f"noise{seed}", drift=0.0))
            hits += m.model is not None
        self.assertLessEqual(hits, 4)     # about 1 expected at the 5% level

    def test_unfitted_stays_in_cash(self):
        self.assertEqual(sum(RidgeForecast().target(market_of(500)).values()), 0.0)

    def test_features_need_movement(self):
        self.assertIsNone(features([5.0] * 92))


if __name__ == "__main__":
    unittest.main()
