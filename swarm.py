"""The swarm: four voters, one risk sizer, one decision rule. Pure functions of closed bars."""
from __future__ import annotations

import math
from dataclasses import dataclass

MINUTES_PER_YEAR = 365 * 24 * 60


@dataclass(frozen=True)
class Vote:
    agent: str
    symbol: str
    score: float        # -1 (sell) .. 1 (buy)
    confidence: float   # 0 (ignore me) .. 1
    why: str


@dataclass(frozen=True)
class Decision:
    symbol: str
    score: float
    target_weight: float
    action: str         # "BUY" | "SELL" | "HOLD"
    why: str
    votes: tuple[Vote, ...]


# ---- maths helpers ----

def clamp(x, low, high):
    return max(low, min(high, x))


def clean(candles):
    """Drop any bar with a missing, non-finite or impossible value."""
    return [b for b in candles
            if all(map(math.isfinite, (b.o, b.h, b.l, b.c, b.v)))
            and min(b.o, b.h, b.l, b.c) > 0 and b.v >= 0]


def returns(candles):
    return [math.log(b.c / a.c) for a, b in zip(candles, candles[1:])]


def stdev(xs):
    if len(xs) < 2:
        return 0.0
    mean = sum(xs) / len(xs)
    return math.sqrt(sum((x - mean) * (x - mean) for x in xs) / len(xs))


def ema(xs, span):
    alpha, value = 2 / (span + 1), xs[0]
    for x in xs[1:]:
        value += alpha * (x - value)
    return value


def trend_strength(candles, fast, slow):
    """Fast EMA minus slow EMA, in units of the move that noise alone would produce."""
    noise = stdev(returns(candles[-slow:])) * math.sqrt(slow) / 2
    if noise < 1e-9:
        return 0.0
    closes = [b.c for b in candles]
    return math.log(ema(closes, fast) / ema(closes, slow)) / noise


# ---- voters ----

class Voter:
    """Shared safety: clean bars, enough history, moving prices, bounded output."""
    name = blurb = ""
    min_bars = 2

    def vote(self, symbol, candles) -> Vote:
        bars = clean(candles)
        if len(bars) < self.min_bars:
            return self._neutral(symbol, f"Waiting for history ({len(bars)} of {self.min_bars} bars).")
        recent = [b.c for b in bars[-self.min_bars:]]
        if max(recent) == min(recent):
            return self._neutral(symbol, "Price has not moved.")
        score, confidence, why = self.judge(bars)
        if not (math.isfinite(score) and math.isfinite(confidence)):
            return self._neutral(symbol, "Data could not be read reliably.")
        return Vote(self.name, symbol, clamp(score, -1.0, 1.0), clamp(confidence, 0.0, 1.0), why)

    def _neutral(self, symbol, why):
        return Vote(self.name, symbol, 0.0, 0.0, why)

    def judge(self, bars):
        """Return (score, confidence, why)."""
        raise NotImplementedError


class TrendAgent(Voter):
    name = "Trend"
    blurb = "Follows the direction of the last two hours."
    fast, slow = 30, 120
    min_bars = slow + 1

    def judge(self, bars):
        strength = trend_strength(bars, self.fast, self.slow)
        score = math.tanh(strength)
        if abs(score) < 0.2:
            why = "No clear trend."
        else:
            why = (f"{'Strong' if abs(score) > 0.7 else 'Mild'} {'up' if score > 0 else 'down'}trend: "
                   f"the {self.fast}-minute average is {'above' if score > 0 else 'below'} "
                   f"the {self.slow}-minute one.")
        return score, abs(score), why


class MeanReversionAgent(Voter):
    name = "MeanReversion"
    blurb = "Buys unusual dips and sells unusual spikes, unless a strong trend is running."
    window = 60
    trend_damping = 0.8     # share of confidence removed in the strongest trend
    min_bars = TrendAgent.min_bars

    def judge(self, bars):
        closes = [b.c for b in bars[-self.window:]]
        spread = stdev(closes)
        if spread <= closes[-1] * 1e-9:
            return 0.0, 0.0, "Price has not moved in the last hour."
        z = (closes[-1] - sum(closes) / len(closes)) / spread
        trend = abs(math.tanh(trend_strength(bars, TrendAgent.fast, TrendAgent.slow)))
        confidence = min(1.0, abs(z) / 2.5) * (1 - self.trend_damping * trend)
        if abs(z) < 1:
            why = "Price is close to its hourly average."
        else:
            why = f"Price is {abs(z):.1f} deviations {'above' if z > 0 else 'below'} its hourly average."
            if trend > 0.7:
                why += " Counted for less because the trend is strong."
        return -math.tanh(z / 2), confidence, why


class BreakoutAgent(Voter):
    name = "Breakout"
    blurb = "Reacts when price leaves its two-hour range."
    window = 120
    min_bars = window + 1

    def judge(self, bars):
        prior, close = bars[-self.window - 1:-1], bars[-1].c    # the range excludes this bar
        high, low = max(b.h for b in prior), min(b.l for b in prior)
        if low <= close <= high:
            place = 0.0 if high == low else (2 * close - high - low) / (high - low)
            return 0.3 * place, 0.2, "Price is inside its two-hour range."
        up = close > high
        noise = stdev(returns(bars[-self.window:]))
        beyond = abs(math.log(close / (high if up else low))) / noise if noise > 0 else 0.0
        size = 0.6 + 0.4 * math.tanh(beyond)
        why = f"Price closed {'above' if up else 'below'} its two-hour range."
        return (size if up else -size), size, why


class VolumeFlowAgent(Voter):
    name = "VolumeFlow"
    blurb = "Checks whether volume is on the side of rising or falling minutes."
    window = 60
    min_bars = window + 1

    def judge(self, bars):
        moves = returns(bars[-self.window - 1:])
        volumes = [b.v for b in bars[-self.window:]]
        total, noise = sum(volumes), stdev(moves)
        if total <= 0:
            return 0.0, 0.0, "No volume traded in the last hour."
        if noise <= 0:
            return 0.0, 0.0, "Price has not moved in the last hour."
        # -1 = all volume on falling minutes, 1 = all on rising; tiny moves count for little.
        pressure = sum(v / total * math.tanh(m / noise) for v, m in zip(volumes, moves))
        score = math.tanh(4 * pressure)
        if abs(score) < 0.2:
            why = "Buying and selling volume are balanced."
        else:
            why = f"More volume on {'rising' if score > 0 else 'falling'} minutes over the last hour."
        return score, abs(score), why


# ---- risk ----

class RiskAgent:
    """Sets position size only. To change how much is bought, edit the constants or size_for_volatility."""
    name = "Risk"
    TARGET_ANNUAL_VOLATILITY = 0.10     # volatility each position may add to the account
    MAX_WEIGHT = 0.25                   # contract ceiling, as a fraction of equity
    window = 120
    min_bars = 61

    def __init__(self, bar_minutes=1):
        self.bars_per_year = MINUTES_PER_YEAR / bar_minutes

    def size_for_volatility(self, annual_volatility):
        """Calm coins get bigger positions, jumpy coins get smaller ones."""
        return clamp(self.TARGET_ANNUAL_VOLATILITY / annual_volatility, 0.0, self.MAX_WEIGHT)

    def size(self, symbol, candles):
        bars = clean(candles)
        if len(bars) < self.min_bars:
            return 0.0, f"Waiting for history ({len(bars)} of {self.min_bars} bars)."
        volatility = stdev(returns(bars[-self.window - 1:])) * math.sqrt(self.bars_per_year)
        if not math.isfinite(volatility) or volatility < 1e-6:
            return 0.0, "Volatility cannot be measured, so no position."
        weight = self.size_for_volatility(volatility)
        return weight, f"Volatility is {volatility:.0%} a year, so at most {weight:.0%} of the account."


# ---- decision ----

class Swarm:
    def __init__(self, symbols, threshold=0.25, bar_minutes=1):
        self.symbols = list(symbols)
        self.threshold = threshold
        self.agents = [TrendAgent(), MeanReversionAgent(), BreakoutAgent(), VolumeFlowAgent()]
        self.enabled = {a.name: True for a in self.agents}
        self.risk = RiskAgent(bar_minutes)

    def set_enabled(self, name, on):
        if name not in self.enabled:
            raise KeyError(name)
        self.enabled[name] = bool(on)

    def decide(self, candles_by_symbol, current_weights) -> dict[str, Decision]:
        """Decide only the symbols passed in; a symbol without data here is left alone."""
        return {s: self._decide_one(s, candles_by_symbol[s], current_weights.get(s, 0.0))
                for s in self.symbols if s in candles_by_symbol}

    def _decide_one(self, symbol, candles, weight):
        weight = weight if math.isfinite(weight) and weight > 0 else 0.0
        votes = tuple(a.vote(symbol, candles) for a in self.agents if self.enabled[a.name])
        score = combine(votes)

        def decision(target, action, why):
            return Decision(symbol, score, target, action, why, votes)

        if not votes:
            return decision(0.0, "SELL" if weight else "HOLD", "All agents are off, so hold cash.")
        if weight and score <= 0:
            return decision(0.0, "SELL", f"Exit: support has gone (score {score:+.2f}). {strongest(votes)}")
        if weight:
            return decision(weight, "HOLD", f"Keep the position (score {score:+.2f}). {strongest(votes)}")
        if score >= self.threshold:
            size, risk_why = self.risk.size(symbol, candles)
            if size <= 0:
                return decision(0.0, "HOLD", f"No entry. {risk_why}")
            return decision(size, "BUY", f"Enter (score {score:+.2f}). {strongest(votes)} {risk_why}")
        return decision(0.0, "HOLD", f"Stay out: score {score:+.2f} is below the "
                                     f"{self.threshold:+.2f} needed. {strongest(votes)}")


def combine(votes):
    """Confidence-weighted mean score; 0 when nobody has a view."""
    total = sum(v.confidence for v in votes)
    return clamp(sum(v.score * v.confidence for v in votes) / total, -1.0, 1.0) if total > 0 else 0.0


def strongest(votes):
    v = max(votes, key=lambda v: abs(v.score) * v.confidence)
    return f"{v.agent}: {v.why}"
