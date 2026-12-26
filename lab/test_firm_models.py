"""Batch 2: models from trading firms' papers. Batch 1 tests are in test_models.py."""
import math
import random
import statistics
import unittest

from lab.models import ddnm, firm_ml, firm_trend
from lab.models.base import DAY, MAX_COIN, MAX_TOTAL
from lab.models.ddnm import DependenceNetwork, Network, kalman, portfolio, simulate
from lab.models.firm_ml import LinearMomentumNetwork, Path, RandomFeatureTiming, sharpe_loss
from lab.models.firm_trend import BlendedMomentum, CfmTrend, MacdTrend
from lab.models.ml import solve
from lab.test_models import COINS, START, bars, cut, market_of, walk
from market import Candle

MODELS = (BlendedMomentum, CfmTrend, MacdTrend, RandomFeatureTiming, LinearMomentumNetwork,
          DependenceNetwork)
TREND = [0.4] + [0.0] * 47        # stands in for trained network weights in the shared tests


def ready(cls, data):
    """A fitted model that is sure to hold something in a rising market."""
    m = cls()
    m.fit(data)
    if cls is LinearMomentumNetwork:
        m.weights = TREND, 0.5
    return m


def swings(days, seed, length=80, push=0.006, noise=0.015):
    """Long up and down trends, a pattern a trend learner should find."""
    out = {}
    for k, coin in enumerate(COINS):
        rng, p, closes = random.Random(f"{seed}{coin}"), 100.0, []
        for i in range(days):
            up = (i + 20 * k) // length % 2 == 0
            p *= math.exp((push if up else -push) + rng.gauss(0, noise))
            closes.append(p)
        out[coin] = bars(closes)
    return out


class Shared(unittest.TestCase):
    def check(self, weights):
        self.assertEqual(set(weights), set(COINS))
        for w in weights.values():
            self.assertTrue(math.isfinite(w) and 0 <= w <= MAX_COIN, w)
        self.assertLessEqual(sum(weights.values()), MAX_TOTAL)

    def test_described(self):
        for cls in MODELS:
            m = cls()
            self.assertIn("https://", m.source)
            self.assertIn("Ours:", m.source)
            self.assertEqual(m.interval, "1d")
            self.assertGreater(m.min_bars, 0)
            self.assertTrue(m.refit_days is None or m.refit_days > 0)

    def test_limits_and_that_every_model_trades(self):
        for drift in (0.004, -0.002):
            data = market_of(1000, drift=drift)
            for cls in MODELS:
                m, used = ready(cls, cut(data, 850)), 0
                for end in range(850, 1000, 13):
                    w = m.target(cut(data, end))
                    self.check(w)
                    used += sum(w.values())
                if drift > 0:
                    self.assertGreater(used, 0, cls.name)

    def test_deterministic_pure_and_no_lookahead(self):
        data = market_of(900, drift=0.002)
        wild = {c: b[:830] + bars([1e6, 1e-3] * 35, START + 830 * DAY) for c, b in data.items()}
        for cls in MODELS:
            m, seen = ready(cls, cut(data, 760)), {}
            for end in range(760, 831, 5):
                now = cut(data, end)
                seen[end] = m.target(now)
                self.assertEqual(now, cut(data, end))
            other = ready(cls, cut(wild, 760))
            other.target(wild)          # having seen a different future must change nothing
            for end in reversed(seen):
                self.assertEqual(other.target(cut(wild, end)), seen[end], cls.name)

    def test_fit_forgets_the_last_fit(self):
        data = swings(900, 1)
        for cls in (LinearMomentumNetwork, DependenceNetwork):
            a, b = cls(), cls()
            b.fit(data)
            b.target(data)
            for m in (a, b):
                m.fit(cut(data, 700))
            self.assertEqual(getattr(a, "weights", 0), getattr(b, "weights", 0))
            self.assertEqual(a.target(cut(data, 720)), b.target(cut(data, 720)))

    def test_target_only_changes_on_decision_days(self):
        data = market_of(900, drift=0.002)
        for cls in MODELS:
            m, last = ready(cls, cut(data, 780)), None
            step, offset = (5, 0) if cls is DependenceNetwork else (m.step, 3)
            for end in range(780, 860):
                w = m.target(cut(data, end))
                if last is not None and w != last:
                    self.assertEqual((START // DAY + end - 1 - offset) % step, 0, cls.name)
                last = w

    def test_short_empty_and_flat_history(self):
        nothing = dict.fromkeys(COINS, 0.0)
        flat = {c: bars([100.0] * 900) for c in COINS}
        for cls in MODELS:
            for n in (0, 1, 2, cls().min_bars - 1):
                data = {c: bars(walk(c, n)) for c in COINS}
                m = cls()
                m.fit(data)
                self.assertEqual(m.target(data), nothing, (cls.name, n))
            m = cls()
            m.fit({})
            self.assertEqual(m.target({}), {})
            m.fit(flat)
            self.assertEqual(m.target(flat), nothing, cls.name)

    def test_gaps_bad_bars_and_a_dead_coin(self):
        data = market_of(1000, drift=0.003)
        broken = (float("nan"), 0.0, -5.0, float("inf"))
        data["BTCUSDT"] = [b for i, b in enumerate(data["BTCUSDT"]) if i % 50 not in (7, 8)]
        data["ETHUSDT"] = [Candle(b.t, 0, 0, 0, broken[i % 4], 0) if i % 97 == 5 else b
                           for i, b in enumerate(data["ETHUSDT"])]
        whole = dict(data)
        data["SOLUSDT"] = data["SOLUSDT"][:900]                             # stopped trading
        data["BNBUSDT"] = data["BNBUSDT"][:500] + data["BNBUSDT"][990:]     # long outage
        for cls in MODELS:
            self.check(ready(cls, whole).target(whole))
            m = ready(cls, data)
            w = m.target(data)
            self.check(w)
            self.assertEqual(w["SOLUSDT"], 0.0, cls.name)
            if cls is not DependenceNetwork:         # it trains on the few shared days or not at all
                self.assertEqual(w["BNBUSDT"], 0.0, cls.name)

    def test_missing_newest_bar(self):
        data = market_of(900)
        late = {**data, "ETHUSDT": data["ETHUSDT"][:-1]}
        for cls in MODELS:
            self.check(ready(cls, late).target(late))


class Trend(unittest.TestCase):
    def test_blend_counts_the_horizons(self):
        m = BlendedMomentum()
        up = [100 * 1.001 ** i * (1 + 0.02 * (i % 2)) for i in range(366)]
        full = m.signal({"a": up})["a"]
        dip = up[:-20] + [up[-20] * 0.9 * 1.0001 ** i * (1 + 0.001 * (i % 2)) for i in range(20)]
        self.assertGreater(full, 0)
        self.assertLess(m.signal({"a": dip})["a"], full)
        self.assertEqual(m.signal({"a": up[::-1]})["a"], 0.0)

    def test_cfm_reference_price_leaves_out_the_last_close(self):
        m = CfmTrend()
        c = [100.0] * 365
        for i in range(12):                 # month ends 100, 110, 100, ...; the last is 101
            c[28 * i] = 100.0 + 10 * (i % 2)
        c[-1] = 101.0
        ws = [math.exp(-k / 5) for k in range(13)]
        ends = c[::-28]
        ref = sum(w * x for w, x in zip(ws, ends[1:])) / sum(ws)
        self.assertEqual(m.signal({"a": c})["a"] > 0, 101.0 > ref)
        c[-1] = ref - 0.01
        self.assertEqual(m.signal({"a": c})["a"], 0.0)

    def test_macd_pieces_match_direct_sums(self):
        c = walk(5, 400)
        got = firm_trend.macd_trends(c)[0]
        def q(t):
            def avg(s):
                ws = [(1 - 1 / s) ** k for k in range(t + 1)]
                return sum(w * c[t - k] for k, w in enumerate(ws)) / sum(ws)
            return (avg(8) - avg(24)) / statistics.stdev(c[t - 62:t + 1])
        want = q(399) / statistics.stdev(q(t) for t in range(148, 400))
        self.assertAlmostEqual(got[399], want, places=8)
        self.assertIsNone(got[312])
        self.assertIsNotNone(got[313])
        self.assertAlmostEqual(firm_trend.response(math.sqrt(2)), math.sqrt(2) * math.exp(-0.5) / 0.89)

    def test_ew_vol_matches_direct_sum(self):
        c = walk(6, 200)
        r = [b / a - 1 for a, b in zip(c, c[1:])]
        ws = [(1 - 2 / 61) ** k for k in range(len(r))][::-1]
        mean = sum(w * x for w, x in zip(ws, r)) / sum(ws)
        var = sum(w * (x - mean) ** 2 for w, x in zip(ws, r)) / sum(ws)
        self.assertAlmostEqual(firm_trend.ew_vol(c)[-1], math.sqrt(365 * var), places=10)


class RandomFeatures(unittest.TestCase):
    def test_kernel_form_equals_the_ridge_formula(self):
        rng = random.Random(1)
        rows = [[rng.gauss(0, 1) for _ in range(5)] for _ in range(12)]
        ys, now, z = [rng.gauss(0, 1) for _ in rows], [rng.gauss(0, 1) for _ in range(5)], 0.7
        a = [[sum(r[i] * r[j] for r in rows) / 12 + z * (i == j) for j in range(5)] for i in range(5)]
        beta = solve(a, [sum(r[j] * y for r, y in zip(rows, ys)) / 12 for j in range(5)])
        self.assertAlmostEqual(firm_ml.kernel_ridge(rows, ys, now, z),
                               sum(b * x for b, x in zip(beta, now)), places=12)

    def series(self, seed, planted):
        """28-day months; planted: five kinds of month repeat in order, so the inputs recur. The
        published kernel is narrow: it cannot see a pattern in one input if the others are noise."""
        rng, c = random.Random(seed), [100.0]
        for month in range(30):
            push, wiggle = ((0.008, 0.01), (0.004, 0.03), (-0.01, 0.02), (0.009, 0.04),
                            (-0.006, 0.015))[month % 5] if planted else (0.0, 0.0)
            for day in range(28):
                c.append(c[-1] * math.exp(push + wiggle * (-1) ** day
                                          + rng.gauss(0, 0.001 if planted else 0.02)))
        return c

    def skill(self, planted):
        m, hits, total = RandomFeatureTiming(), 0, 0
        for seed in range(5):
            c = self.series(seed, planted)
            for months in range(24, 30):
                end = 28 * months
                hits += (m.forecast(c[:end + 1]) > 0) == (c[end + 28] > c[end])
                total += 1
        return hits / total

    def test_finds_a_planted_pattern_but_not_noise(self):
        self.assertGreater(self.skill(True), 0.9)
        self.assertLess(abs(self.skill(False) - 0.5), 0.25)      # 30 coin tosses


class MomentumNetwork(unittest.TestCase):
    def test_gradient(self):
        rng = random.Random(2)
        paths = [Path([[rng.gauss(0, 1) for _ in range(4)] for _ in range(12)],
                      [rng.uniform(0.1, 0.5) for _ in range(12)],
                      [rng.gauss(0, 0.04) for _ in range(12)]) for _ in range(3)]
        w, b, h = [0.3, -0.2, 0.1, 0.4], 0.05, 1e-6
        _, gw, gb = sharpe_loss(w, b, paths, 0.003, 0.01)
        def loss(w, b):
            return sharpe_loss(w, b, paths, 0.003, 0.01, grad=False)[0]
        for j in range(4):
            up, down = w[:], w[:]
            up[j] += h
            down[j] -= h
            self.assertAlmostEqual(gw[j], (loss(up, b) - loss(down, b)) / (2 * h), places=5)
        self.assertAlmostEqual(gb, (loss(w, b + h) - loss(w, b - h)) / (2 * h), places=5)

    def test_loss_is_the_sharpe_ratio_after_costs(self):
        x, nexts = math.tanh(1), [0.01, -0.02, 0.03]
        p = [Path([[1.0], [-1.0], [1.0]], [0.5] * 3, nexts)]
        for cost in (0.0, 0.003):
            net = [0.5 * x * abs(r) - (cost * x if i else 0.0) for i, r in enumerate(nexts)]
            want = -math.sqrt(365) * statistics.mean(net) / statistics.pstdev(net)
            self.assertAlmostEqual(sharpe_loss([1.0], 0.0, p, cost, 0.0)[0], want)

    def test_inputs_use_only_the_past(self):
        c = walk(7, 500)
        rows = firm_ml.momentum_inputs(c)
        self.assertEqual(rows[:420], firm_ml.momentum_inputs(c[:420]))
        self.assertIsNone(rows[369])
        self.assertEqual(len(rows[370]), 48)

    def test_validation_comes_after_training(self):
        data = market_of(900)
        train, check = LinearMomentumNetwork()._paths(data)
        self.assertGreater(sum(len(p.rows) for p in train), 8 * sum(len(p.rows) for p in check))
        self.assertEqual(LinearMomentumNetwork()._paths(cut(data, 500)), ([], []))

    def later_result(self, data, split):
        """Average next-day return per unit held after training, before costs."""
        m = LinearMomentumNetwork()
        m.fit(cut(data, split))
        if m.weights is None:
            return 0.0
        gain = held = 0.0
        for coin in COINS:
            c = [b.c for b in data[coin]]
            ws = m.daily(c)
            for i in range(split, len(c) - 1):
                gain += (ws[i] or 0.0) * (c[i + 1] / c[i] - 1)
                held += ws[i] or 0.0
        return gain / held if held else 0.0

    def test_finds_a_planted_trend_but_not_noise(self):
        found = [self.later_result(swings(1300, s), 1000) for s in range(3)]
        noise = [self.later_result(market_of(1300, seed=f"n{s}", drift=0.0), 1000) for s in range(6)]
        self.assertGreater(min(found), 0.002)                     # 0.006 a day is planted
        self.assertLess(abs(sum(noise) / len(noise)), 0.002)


class Dependence(unittest.TestCase):
    def test_filter_matches_the_paper_with_the_variance_kept_inside(self):
        """App. A as printed, C including the variance estimate, for one volatility discount."""
        rng = random.Random(3)
        delta, beta = 0.98, 0.985
        m, c, s, n = [0.0, 1.0], [[2.0, 0.0], [0.0, 2.0]], 0.5, 10.0
        m2, c2 = m, [[x / s for x in row] for row in c]
        for _ in range(30):
            f, y = [1.0, rng.gauss(0, 1)], rng.gauss(0, 1)
            r = [[x / delta for x in row] for row in c]
            rf = [sum(a * b for a, b in zip(row, f)) for row in r]
            q = s + sum(a * b for a, b in zip(f, rf))
            e = y - sum(a * b for a, b in zip(f, m))
            dof = beta * n
            z = (dof + e * e / q) / (dof + 1)
            m = [a + v * e / q for a, v in zip(m, rf)]
            c = [[(r[i][j] - rf[i] * rf[j] / q) * z for j in range(2)] for i in range(2)]
            m2, c2, e2, q2 = kalman(m2, c2, f, y, delta)
            self.assertAlmostEqual(q2 * s, q, places=9)
            n, s = dof + 1, s * z
            for i in range(2):
                self.assertAlmostEqual(m[i], m2[i], places=9)
                self.assertAlmostEqual(c[i][i], c2[i][i] * s, places=9)

    def test_density(self):
        # t with 1 degree of freedom is Cauchy
        self.assertAlmostEqual(ddnm.student(4.0, 1.0), math.log(1 / (math.pi * 5)))

    def test_all_versions_are_there(self):
        net = Network(4, [0.0] * 4, [1e-4] * 4)
        self.assertEqual(sum(map(len, net.versions)), 1125)      # 15 parent sets x 3 lags x 25
        for j in range(4):
            self.assertAlmostEqual(sum(net.chances(j).values()), 1.0)

    def test_portfolio_matches_a_search(self):
        rng = random.Random(4)
        for _ in range(20):
            root = [[rng.gauss(0, 1) for _ in range(3)] for _ in range(3)]
            q = [[sum(a * b for a, b in zip(x, y)) + 0.1 * (x is y) for y in root] for x in root]
            f = [rng.gauss(0.005, 0.01) for _ in range(3)]
            w = portfolio(f, q, 0.005)
            if max(f) < 0.005:
                self.assertIsNone(w)
                continue
            self.assertAlmostEqual(sum(w), 1.0)
            self.assertGreaterEqual(min(w), 0.0)
            def risk(v):
                return sum(v[i] * v[j] * q[i][j] for i in range(3) for j in range(3))
            if min(f) <= 0.005:
                self.assertAlmostEqual(sum(a * b for a, b in zip(w, f)), 0.005)
            for i in range(41):
                for j in range(41 - i):
                    v = [i / 40, j / 40, (40 - i - j) / 40]
                    off = sum(a * b for a, b in zip(v, f)) - 0.005
                    if min(f) > 0.005 or abs(off) < 1e-5:
                        self.assertLessEqual(risk(w), risk(v) + 0.01)

    def test_paths_follow_the_drift(self):
        rng = random.Random(5)
        ys = [(0.01 * t + rng.gauss(0, 0.002), rng.gauss(0, 0.002)) for t in range(300)]
        net = Network(2, ys[0], [1e-4, 1e-5])
        for t in range(2, 300):
            net = net.after(ys, t)
        moves = simulate(net, ys, 250, random.Random(0))
        self.assertAlmostEqual(sum(m[0] for m in moves) / 500, 0.05, delta=0.015)
        self.assertAlmostEqual(sum(m[1] for m in moves) / 500, 0.0, delta=0.01)

    def test_forecasts_a_planted_riser_but_not_noise(self):
        rising = {c: bars(walk(c, 500, drift=0.01 if c == "ETHUSDT" else -0.005, vol=0.01)) for c in COINS}
        m = DependenceNetwork()
        m.fit(cut(rising, 450))
        # The paper's rule wants exactly 0.5%, so other coins are held too; the riser must be there.
        self.assertGreater(m.target(rising)["ETHUSDT"], 0.2)
        _, _, logs = m._shared(cut(rising, 450))
        f, _ = m.forecast(m.net, [tuple(a - b for a, b in zip(y, m.centre)) for y in logs], 0)
        self.assertEqual([x > 0 for x in f], [c == "ETHUSDT" for c in m.coins])
        self.assertAlmostEqual(f[m.coins.index("ETHUSDT")], 0.05, delta=0.025)

        score = []
        for seed in range(4):
            data = market_of(420, seed=f"d{seed}", drift=0.0)
            m = DependenceNetwork()
            m.fit(cut(data, 300))
            _, _, logs = m._shared(data)
            ys = [tuple(a - b for a, b in zip(y, m.centre)) for y in logs]
            net = m.net
            for t in range(300, 415):
                net = net.after(ys, t)
                if t % 5 == 0:
                    f, _ = m.forecast(net, ys[:t + 1], t)
                    score += [a * (ys[t + 5][j] - ys[t][j]) for j, a in enumerate(f)]
        t = statistics.mean(score) / (statistics.stdev(score) / math.sqrt(len(score)))
        self.assertLess(abs(t), 3)


if __name__ == "__main__":
    unittest.main()
