import math
import random
import unittest
from dataclasses import replace

from market import Candle
from swarm import (BreakoutAgent, MeanReversionAgent, RiskAgent, Swarm, TrendAgent, Vote,
                   VolumeFlowAgent)

VOTERS = (TrendAgent, MeanReversionAgent, BreakoutAgent, VolumeFlowAgent)
S = "BTCUSDT"


def bars(closes, volume=10.0):
    out, prev = [], closes[0]
    for i, c in enumerate(closes):
        out.append(Candle(i * 60.0, prev, max(prev, c), min(prev, c), c, volume))
        prev = c
    return out


def walk(n=300, drift=0.0, vol=0.001, seed=1):
    rng, price, out = random.Random(seed), 100.0, []
    for _ in range(n):
        price *= math.exp(drift + rng.gauss(0, vol))
        out.append(price)
    return bars(out)


class Fixed:
    blurb = ""

    def __init__(self, name, score, confidence=1.0):
        self.name, self.score, self.confidence = name, score, confidence

    def vote(self, symbol, candles):
        return Vote(self.name, symbol, self.score, self.confidence, "fixed.")


def scripted(*agents):
    swarm = Swarm([S])
    swarm.agents = list(agents)
    swarm.enabled = {a.name: True for a in agents}
    return swarm


class Voters(unittest.TestCase):
    def check(self, vote):
        self.assertTrue(-1 <= vote.score <= 1 and 0 <= vote.confidence <= 1, vote)
        self.assertTrue(vote.why)

    def test_bounded_on_ordinary_and_awkward_data(self):
        good, nan = walk(), float("nan")
        cases = {
            "drift up": walk(drift=0.01), "drift down": walk(drift=-0.01), "wild": walk(vol=0.5),
            "tiny prices": bars([1e-12 * (1 + i % 3) for i in range(300)]),
            "huge prices": bars([1e300 * (1 + i % 3) for i in range(300)]),
            "one jump": bars([100.0] * 299 + [200.0]),
            "zero volume": [replace(b, v=0.0) for b in good],
            "nan mixed in": [replace(b, c=nan) if i % 7 == 0 else b for i, b in enumerate(good)],
            "all nan": [Candle(i, nan, nan, nan, nan, nan) for i in range(300)],
            "zero price": good[:-1] + [replace(good[-1], c=0.0)],
            "infinite volume": good[:-1] + [replace(good[-1], v=float("inf"))],
        }
        for label, data in cases.items():
            for agent in VOTERS:
                with self.subTest(label, agent=agent.name):
                    self.check(agent().vote(S, data))
            with self.subTest(label, agent="Risk"):
                weight, why = RiskAgent().size(S, data)
                self.assertTrue(0 <= weight <= 0.25 and why)

    def test_neutral_when_short_or_flat(self):
        for data in ([], walk(1), walk(20), bars([100.0] * 300)):
            for agent in VOTERS:
                vote = agent().vote(S, data)
                self.assertEqual((vote.score, vote.confidence), (0, 0))
            self.assertEqual(RiskAgent().size(S, data)[0], 0)

    def test_trend_direction(self):
        self.assertGreater(TrendAgent().vote(S, walk(drift=0.0005)).score, 0.5)
        self.assertLess(TrendAgent().vote(S, walk(drift=-0.0005)).score, -0.5)

    def test_mean_reversion_fades_moves_and_is_damped_by_trend(self):
        calm = [100 + 0.1 * math.sin(i) for i in range(299)]
        dip = MeanReversionAgent().vote(S, bars(calm + [99.6]))
        spike = MeanReversionAgent().vote(S, bars(calm + [100.4]))
        self.assertGreater(dip.score, 0.5)
        self.assertLess(spike.score, -0.5)
        rising = [100 + 0.05 * i + 0.1 * math.sin(i) for i in range(299)]
        in_trend = MeanReversionAgent().vote(S, bars(rising + [rising[-1] + 1]))
        self.assertLess(in_trend.score, 0)
        self.assertLess(in_trend.confidence, spike.confidence / 2)

    def test_breakout_compares_with_prior_bars_only(self):
        calm = [100 + 0.1 * math.sin(i) for i in range(299)]
        # The breakout bar's own high/low must not widen the range it is tested against.
        self.assertGreater(BreakoutAgent().vote(S, bars(calm + [100.5])).score, 0.6)
        self.assertLess(BreakoutAgent().vote(S, bars(calm + [99.5])).score, -0.6)
        self.assertLess(abs(BreakoutAgent().vote(S, bars(calm + [100.0])).score), 0.31)

    def test_volume_flow_direction(self):
        zigzag = bars([100 + (i % 2) for i in range(300)])
        for odd, even, sign in ((30, 10, 1), (10, 30, -1)):
            data = [replace(b, v=odd if i % 2 else even) for i, b in enumerate(zigzag)]
            self.assertGreater(sign * VolumeFlowAgent().vote(S, data).score, 0.5)

    def test_risk_shrinks_with_volatility_and_caps(self):
        calm, normal, wild = (RiskAgent().size(S, walk(vol=v))[0] for v in (1e-5, 0.001, 0.01))
        self.assertEqual(calm, 0.25)
        self.assertTrue(calm > normal > wild > 0)


class Decisions(unittest.TestCase):
    data = {S: walk()}

    def decide(self, score, weight):
        return scripted(Fixed("a", score)).decide(self.data, {S: weight})[S]

    def test_hysteresis(self):
        for score, held, action, keeps in (
                (0.24, 0.0, "HOLD", True), (0.25, 0.0, "BUY", False), (-1.0, 0.0, "HOLD", True),
                (0.01, 0.1, "HOLD", True), (0.24, 0.1, "HOLD", True), (0.9, 0.1, "HOLD", True),
                (0.0, 0.1, "SELL", False), (-0.5, 0.1, "SELL", False)):
            with self.subTest(score=score, held=held):
                d = self.decide(score, held)
                self.assertEqual(d.action, action)
                if keeps:
                    self.assertEqual(d.target_weight, held)
        self.assertEqual(self.decide(0.25, 0.0).target_weight, RiskAgent().size(S, self.data[S])[0])
        self.assertEqual(self.decide(0.0, 0.1).target_weight, 0)

    def test_score_is_confidence_weighted(self):
        d = scripted(Fixed("a", 1.0, 0.9), Fixed("b", -1.0, 0.1)).decide(self.data, {})[S]
        self.assertAlmostEqual(d.score, 0.8)

    def test_disabled_agent_does_not_count(self):
        swarm = scripted(Fixed("a", 1.0), Fixed("b", -1.0))
        self.assertEqual(swarm.decide(self.data, {})[S].score, 0)
        swarm.set_enabled("b", False)
        d = swarm.decide(self.data, {})[S]
        self.assertEqual((d.score, [v.agent for v in d.votes]), (1, ["a"]))
        self.assertRaises(KeyError, swarm.set_enabled, "nobody", True)

    def test_all_disabled_means_cash(self):
        swarm = Swarm([S])
        for name in swarm.enabled:
            swarm.set_enabled(name, False)
        for weight, action in ((0.2, "SELL"), (0.0, "HOLD")):
            d = swarm.decide(self.data, {S: weight})[S]
            self.assertEqual((d.score, d.target_weight, d.action), (0, 0, action))

    def test_only_supplied_symbols_are_decided(self):
        self.assertEqual(list(Swarm([S, "ETHUSDT"]).decide(self.data, {"ETHUSDT": 0.2})), [S])

    def test_no_entry_when_risk_cannot_size(self):
        d = scripted(Fixed("a", 1.0)).decide({S: walk(10)}, {})[S]
        self.assertEqual((d.action, d.target_weight), ("HOLD", 0))

    def test_no_lookahead(self):
        """A decision at bar i is unchanged whatever happens after bar i, and inputs are untouched."""
        calm, crash = walk(260), walk(260)
        crash[200:] = [replace(b, o=1, h=1, l=1, c=1, v=1e9) for b in crash[200:]]
        for i in (150, 200):
            a, b = (Swarm([S]).decide({S: d[:i]}, {}) for d in (calm, crash))
            self.assertEqual(a, b)
        data = walk()
        swarm, before = Swarm([S]), list(data)
        first = swarm.decide({S: data}, {})
        swarm.decide({S: walk(seed=9)}, {})     # no memory carried between calls
        self.assertEqual(swarm.decide({S: data}, {}), first)
        self.assertEqual(data, before)


if __name__ == "__main__":
    unittest.main()
