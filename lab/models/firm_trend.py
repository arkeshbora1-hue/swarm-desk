"""Batch 2: trend rules from trading firms' own papers, and their shared sizing. Our own code."""
import math

from .base import (ANCHOR, BLOCK, MAX_COIN, MIN_REPLAY, Strategy, daily_closes, ewma_vol, last_day,
                   limit)


def size(vol):
    """Weight of a full-strength signal: 25% volatility target per coin, a quarter of equity at most."""
    return MAX_COIN * min(1.0, 0.25 / vol) if vol > 0 else 0.0


class Banded(Strategy):
    """Strategy with its own no-trade band. Volatility sizing gives full weights near 0.09, so
    batch 1's 0.05 band would swallow most changes; 0.02 matches the backtester's own."""
    band = 0.02

    def decide(self, held, signal):
        out = {}
        for coin, raw in limit(signal).items():
            old = held.get(coin, 0.0)
            out[coin] = raw if raw == 0 or old == 0 or abs(raw - old) >= self.band else old
        return out


class Daywise(Banded):
    """For signals computed along the whole price series: daily(closes) gives one raw weight (or
    None) per day, each from that day's and earlier closes only. Same calendar as Strategy."""

    def daily(self, closes):
        raise NotImplementedError

    def target(self, history):
        flat = {coin: 0.0 for coin in history}
        today = last_day(history)
        if today is None:
            return flat
        anchor = today - (today - ANCHOR) % self.step
        raw = {}
        for coin in sorted(history):
            got = daily_closes(history[coin], today, len(history[coin]))
            if got and anchor >= got[0]:
                key = tuple(got[1][:anchor - got[0] + 1])
                if key not in self._memo:
                    if len(self._memo) > 40:
                        self._memo.clear()
                    self._memo[key] = self.daily(key)
                raw[coin] = got[0], self._memo[key]
        held = {}
        start = (anchor - MIN_REPLAY) // BLOCK * BLOCK + ANCHOR
        for day in range(start, anchor + 1, self.step):
            now = {c: r[day - first] for c, (first, r) in raw.items() if day >= first}
            held = limit(self.decide(held, {c: w for c, w in now.items() if w is not None}))
        return {**flat, **held}


class BlendedMomentum(Banded):
    name = "aqr_tsmom_1_3_12m"
    source = (
        "Hurst, Ooi, Pedersen (2017), A Century of Evidence on Trend-Following Investing, J. Portfolio "
        "Management, Fall 2017, https://fairmodel.econ.yale.edu/ec439/hurst.pdf ; volatility from "
        "Moskowitz, Ooi, Pedersen (2012), https://fairmodel.econ.yale.edu/ec439/jpde.pdf . Authors "
        "affiliated with AQR; a paper, not an AQR product. Published: equal mix of the signs of 1, 3 and "
        "12-month returns, equal volatility per market, monthly, volatility centre of mass 60 days. "
        "Ours: long or flat, months of 30, 91 and 365 days, no risk-free rate, 25% volatility target per "
        "coin instead of 10% for the portfolio, 28-day calendar, caps, 0.02 band. No code copied.")
    lookback = 366
    step = 28

    def signal(self, closes):
        return {coin: sum(c[-1] > c[-1 - n] for n in (30, 91, 365)) / 3 * size(ewma_vol(c))
                for coin, c in closes.items()}


class CfmTrend(Banded):
    name = "cfm_trend_5m"
    source = (
        "Lemperiere, Deremble, Seager, Potters, Bouchaud (2014), Two Centuries of Trend Following, "
        "https://arxiv.org/abs/1404.3274 , eq. 1-2. All authors at Capital Fund Management; costs are left "
        "out of the paper. Published: sign of (last monthly close - its 5-month exponential average without "
        "that close), position 1 / average absolute monthly price change. Ours: long or flat, 28-day months, "
        "averages over 13 months, decay exp(-1/5) a month, the average move turned into annual volatility "
        "(normal-law factor sqrt(pi/2)) for a 25% target, caps, 0.02 band. No code copied.")
    N, MONTH, MONTHS = 5, 28, 13
    lookback = MONTH * MONTHS + 1
    step = 28

    def signal(self, closes):
        out = {}
        ws = [math.exp(-k / self.N) for k in range(self.MONTHS)]
        total = sum(ws)
        for coin, c in closes.items():
            p = c[::-self.MONTH]                        # newest first
            past = sum(w * x for w, x in zip(ws, p[1:])) / total
            move = sum(w * abs(a - b) for w, a, b in zip(ws, p, p[1:])) / total
            vol = move / p[0] * math.sqrt(math.pi / 2 * 365 / self.MONTH)
            out[coin] = size(vol) if p[0] > past else 0.0
        return out


# ---------------------------------------------------------------- volatility-normalised MACD

PAIRS = ((8, 24), (16, 48), (32, 96))


def ewma(xs, alpha):
    """Weighted mean of all values so far, newest weighted most (weights sum to one)."""
    out, top, bottom = [], 0.0, 0.0
    for x in xs:
        top, bottom = top * (1 - alpha) + x, bottom * (1 - alpha) + 1
        out.append(top / bottom)
    return out


def rolling_std(xs, n):
    """Sample deviation of the last n values; None while fewer exist or any is None."""
    out, one, two, run = [], 0.0, 0.0, 0
    base = next((x for x in xs if x is not None), 0.0)   # shift to keep the sums small
    for i, x in enumerate(xs):
        if x is None:
            one = two = 0.0
            run = 0
            out.append(None)
            continue
        run += 1
        one, two = one + x - base, two + (x - base) ** 2
        if run > n:
            old = xs[i - n] - base
            one, two = one - old, two - old * old
        var = (two - one * one / n) / (n - 1)
        out.append(None if run < n else math.sqrt(var) if var > 1e-12 * (two / n + 1e-300) else 0.0)
    return out


def macd_trends(closes):
    """For each (S, L) pair, the trend estimate Y per day (eq. 4-6); None until it is defined."""
    spread = rolling_std(closes, 63)
    out = []
    for fast, slow in PAIRS:
        q = [(a - b) / s if s else None for a, b, s in
             zip(ewma(closes, 1 / fast), ewma(closes, 1 / slow), spread)]
        out.append([x / s if s else None for x, s in zip(q, rolling_std(q, 252))])
    return out


def ew_vol(closes, span=60):
    """Annualised exponentially weighted deviation of daily returns, one per day; 0 on the first."""
    a = 2 / (span + 1)
    one = two = bottom = 0.0
    out = [0.0]
    for p, c in zip(closes, closes[1:]):
        r = c / p - 1
        one, two, bottom = one * (1 - a) + r, two * (1 - a) + r * r, bottom * (1 - a) + 1
        out.append(math.sqrt(365 * max(0.0, two / bottom - (one / bottom) ** 2)))
    return out


def response(y):
    return y * math.exp(-y * y / 4) / 0.89


class MacdTrend(Daywise):
    name = "ahl_macd"
    source = (
        "Baz, Granger, Harvey, Le Roux, Rattray (2015), Dissecting Investment Strategies in the Cross "
        "Section and Time Series, https://ssrn.com/abstract=2695101 , listed with Man Group and Man AHL "
        "affiliations. We could not open the original; the rule is as restated in Lim, Zohren, Roberts "
        "(2019), https://arxiv.org/abs/1904.04912 , eq. 4-8. Published: averages over 8/24, 16/48, 32/96 "
        "days (alpha 1/S), 63-day price deviation, 252-day signal deviation, response y*exp(-y*y/4)/0.89 on "
        "the mean of the three trends (their eq. 8 and public code). Ours: long or flat, acted on weekly, "
        "25% volatility target (60-day span), caps, 0.02 band. No code copied.")
    lookback = 315       # 63 days for the first q, 252 of q, less one

    def daily(self, closes):
        return [size(v) * max(0.0, response(sum(ys) / 3)) if None not in ys else None
                for v, ys in zip(ew_vol(closes), zip(*macd_trends(closes)))]
