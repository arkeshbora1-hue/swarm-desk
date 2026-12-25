"""Rule-based strategies from published papers. All code is our own."""
import math
from collections import deque

from .base import MAX_COIN, MAX_TOTAL, Strategy, ewma_vol, returns, stdev


class TimeSeriesMomentum(Strategy):
    name = "tsmom_12m"
    source = (
        "Moskowitz, Ooi, Pedersen (2012), Time Series Momentum, J. Financial Economics 104(2) "
        "228-250. https://www.aqr.com/library/journal-articles/time-series-momentum . "
        "Published: sign of the 12-month return, 40%/volatility sizing, equal weight per asset, "
        "one-month hold, volatility centre of mass 60 days. Ours: long or flat, 365-day year, "
        "28-day calendar, size cap, no-trade band. No code copied.")
    lookback = 366
    step = 28

    def signal(self, closes):
        out = {}
        for coin, c in closes.items():
            vol = ewma_vol(c)
            out[coin] = MAX_COIN * min(1.0, 0.40 / vol) if vol > 0 and c[-1] > c[0] else 0.0
        return out


def donchian_long(closes, n):
    """Is the n-day model long at the last close?

    Enter when a close is above the highest of the previous n closes. Leave when a close is
    below a stop that only rises: max(previous stop, midpoint of the previous n closes' range).
    """
    highs, lows, long, stop = deque(), deque(), False, 0.0
    for i, c in enumerate(closes):
        if i >= n:                       # deques hold closes i-n .. i-1
            top, bottom = closes[highs[0]], closes[lows[0]]
            mid = (top + bottom) / 2
            if long:
                stop = max(stop, mid)
                long = c >= stop
            elif c > top:
                long, stop = True, mid
        while highs and closes[highs[-1]] <= c:
            highs.pop()
        while lows and closes[lows[-1]] >= c:
            lows.pop()
        highs.append(i)
        lows.append(i)
        if highs[0] <= i - n:
            highs.popleft()
        if lows[0] <= i - n:
            lows.popleft()
    return long


class DonchianEnsemble(Strategy):
    name = "donchian_ensemble"
    source = (
        "Zarattini, Pagani, Barbon (2025), Catching Crypto Trends, Swiss Finance Institute "
        "Research Paper 25-80. https://ideas.repec.org/p/chf/rpseri/rp2580.html ; rules as "
        "summarised at https://www.cxoadvisory.com/technical-trading/crypto-asset-trend-following-strategies/ "
        "(full paper not read). Published: lookbacks 5-360 days, trailing stop at the channel "
        "midpoint, 25% volatility target from 90 days. Ours: acted on weekly instead of daily, "
        "exposure caps, no-trade band. No code copied.")
    PERIODS = (5, 10, 20, 30, 60, 90, 150, 250, 360)
    lookback = 730       # room for the 360-day channel to find its state
    need = 361           # the first day the longest channel is defined

    def signal(self, closes):
        out = {}
        for coin, c in closes.items():
            vol = stdev(returns(c[-91:])) * math.sqrt(365)
            on = sum(donchian_long(c, n) for n in self.PERIODS) / len(self.PERIODS)
            out[coin] = MAX_COIN * on * min(2.0, 0.25 / vol) if vol > 0 else 0.0
        return out


class CrossSectionalMomentum(Strategy):
    name = "xsmom_3w"
    source = (
        "Liu, Tsyvinski, Wu (2022), Common Risk Factors in Cryptocurrency, J. Finance 77(2) "
        "1133-1177. https://www.nber.org/papers/w25882 . Published: weekly sort on three-week "
        "return, long the top 30%, short the bottom 30%. Ours: long leg only, so the best 1 of 4 "
        "coins, and the held coin is kept until another leads by SWITCH. No code copied.")
    lookback = 22
    TOP = 0.30
    SWITCH = 0.012       # two round trips at 0.3% a side

    def signal(self, closes):
        return {coin: c[-1] / c[0] - 1 for coin, c in closes.items()}

    def decide(self, held, signal):
        if len(signal) < 2 or max(signal.values()) == min(signal.values()):
            return {}
        k = max(1, round(self.TOP * len(signal)))
        edge = {c: r + (self.SWITCH if held.get(c) else 0.0) for c, r in signal.items()}
        best = sorted(edge, key=lambda c: (-edge[c], c))[:k]
        return {c: MAX_COIN for c in best}


class VolatilityManaged(Strategy):
    name = "vol_managed"
    source = (
        "Moreira, Muir (2017), Volatility-Managed Portfolios, J. Finance 72(4) 1611-1644. "
        "https://www.nber.org/papers/w22208 . Published: exposure c / last month's realised "
        "variance, monthly. Ours: applied to an equal-weight coin basket, c set from the past "
        "year only (not the full sample), never above the 80% cap. A 2020 J. Financial Economics "
        "study by other authors found no systematic gain in direct comparisons. No code copied.")
    MONTH, MONTHS = 28, 13
    lookback = MONTH * MONTHS + 1
    step = 28

    def signal(self, closes):
        n = len(closes)
        rs = [returns(c) for c in closes.values()]
        basket = [sum(day) / n for day in zip(*rs)]
        inverse = []
        for i in range(0, len(basket), self.MONTH):
            var = stdev(basket[i:i + self.MONTH]) ** 2
            if var <= 0:
                return {c: 0.0 for c in closes}
            inverse.append(1 / var)
        scale = inverse[-1] / (sum(inverse[:-1]) / (len(inverse) - 1))
        return {c: min(MAX_COIN, MAX_TOTAL / n) * min(1.0, scale) for c in closes}
