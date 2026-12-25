"""Learned strategies. All code is our own."""
import math

from .base import MAX_COIN, Strategy, ewma_vol, returns, stdev
from .ml import Ridge, make_samples, pairs, walk_forward_t

CLIP = 5.0


def clip(x):
    return max(-CLIP, min(CLIP, x))


def features(c):
    """Momentum over 1, 4 and 13 weeks, volatility change, distance from the 13-week high.

    `c` holds 92 closes ending at the decision bar. None if the price never moves.
    """
    rs = returns(c)
    slow, fast = stdev(rs), stdev(rs[-28:])
    if slow <= 0 or fast <= 0:
        return None
    row = [math.log(c[-1] / c[-1 - n]) / (slow * math.sqrt(n)) for n in (7, 28, 91)]
    row += [math.log(fast / slow), math.log(c[-1] / max(c)) / (slow * math.sqrt(91))]
    return [clip(x) for x in row]


class RidgeForecast(Strategy):
    name = "ridge_weekly"
    source = (
        "Ridge: Hoerl, Kennard (1970), Technometrics 12(1) 55-67, "
        "https://homepages.math.uic.edu/~lreyzin/papers/ridge.pdf . Use on returns: Gu, Kelly, Xiu "
        "(2020), Empirical Asset Pricing via Machine Learning, Review of Financial Studies 33(5) "
        "2223-2273, https://www.nber.org/papers/w25398 , which finds momentum, liquidity and "
        "volatility the dominant signals and refits yearly on a growing sample. Quarterly refit, feature list, "
        "penalty, entry threshold and evidence check are ours, fixed before any result. No code copied.")
    lookback = 92
    refit_days = 90
    HORIZON = 7          # days ahead
    PENALTY = 0.10
    MIN_DATES = 52       # weeks of training needed before it may trade
    MIN_T = 1.65         # one-sided 5% level for the walk-forward check
    ENTER = 0.006        # expected weekly gain must beat a round trip of 0.3% a side

    def __init__(self):
        super().__init__()
        self.model = None
        self.evidence = None    # t-statistic of the walk-forward check, for reports

    def _sample(self, window, future):
        row = features(window)
        if row is None:
            return None
        return row, clip(math.log(future / window[-1]) / self._weekly_vol(window))

    def _weekly_vol(self, window):
        return stdev(returns(window)) * math.sqrt(self.HORIZON)

    def samples(self, history):
        return make_samples(history, self.lookback, self.HORIZON, self._sample)

    def _train(self, rows, ys):
        return Ridge(rows, ys, self.PENALTY)

    def fit(self, history):
        """Learn from training bars; stay in cash unless the forecasts worked out of sample."""
        self._memo.clear()
        self.model = self.evidence = None
        dates = self.samples(history)
        if len(dates) < self.MIN_DATES:
            return
        self.evidence = walk_forward_t(dates, self._train)
        if self.evidence >= self.MIN_T:
            self.model = self._train(*pairs(dates))

    def signal(self, closes):
        out = {}
        for coin, c in closes.items():
            row = features(c) if self.model else None
            if row:
                out[coin] = (self.model.predict(row) * self._weekly_vol(c),
                             MAX_COIN * min(1.0, 0.40 / ewma_vol(c)))
            else:
                out[coin] = (0.0, 0.0)
        return out

    def decide(self, held, signal):
        """Enter above ENTER, keep while the forecast is positive, then apply the band."""
        want = {c: size if gain > (0.0 if held.get(c) else self.ENTER) else 0.0
                for c, (gain, size) in signal.items()}
        return super().decide(held, want)
