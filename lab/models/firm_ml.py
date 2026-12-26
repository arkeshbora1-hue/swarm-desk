"""Batch 2: learned models from the papers of firm-affiliated authors. All code is our own."""
import math
import random
from functools import lru_cache
from math import sumprod

from .base import daily_closes, ewma_vol, last_day, limit, returns, stdev
from .firm_trend import Banded, Daywise, ew_vol, macd_trends, size
from .ml import solve

# ---------------------------------------------------------------- random Fourier feature ridge


@lru_cache(maxsize=2)
def draws(n, k, seed):
    rng = random.Random(seed)
    return [[rng.gauss(0, 1) for _ in range(k)] for _ in range(n)]


def fourier(row, weights, gamma):
    angles = [gamma * sumprod(w, row) for w in weights]
    return [math.sin(a) for a in angles] + [math.cos(a) for a in angles]


def kernel_ridge(rows, ys, now, z):
    """Forecast at `now` of the ridge fit beta = (zI + S'S/T)^-1 S'R/T, without an intercept,
    through the equal T x T form (1/T) k'(zI + K/T)^-1 R."""
    n = len(rows)
    a = [[0.0] * n for _ in rows]
    for i in range(n):
        for j in range(i, n):
            a[i][j] = a[j][i] = sumprod(rows[i], rows[j]) / n + (z if i == j else 0.0)
    return sum(sumprod(r, now) * x for r, x in zip(rows, solve(a, ys))) / n


class RandomFeatureTiming(Banded):
    name = "voc_rff_ridge"
    source = (
        "Kelly, Malamud, Zhou (2024), The Virtue of Complexity in Return Prediction, J. Finance 79(1), "
        "https://doi.org/10.1111/jofi.13298 , sec. V. Kelly is at Yale and AQR, Malamud at EPFL and a "
        "consultant to AQR; the views are the authors', not AQR's. Published: 12,000 random sine and cosine "
        "features, gamma 2, ridge z = 1000, rolling 12-month window, no intercept, next-month return over "
        "trailing 12-month volatility. Ours: their 15 inputs do not exist for coins, so six price inputs "
        "(1, 3, 6, 12-month return, 1 and 3-month volatility), scaled over all months seen with no 36-month "
        "minimum; 28-day months; each coin timed separately; one seeded draw instead of 1,000; long at a fixed "
        "volatility-scaled size when the forecast is positive, not a position equal to the forecast. Nagel "
        "(BFI WP 2025-104) argues such short windows amount to volatility-timed momentum. No code copied.")
    MONTH, WINDOW = 28, 12
    GAMMA, Z, DRAWS, SEED = 2.0, 1000.0, 6000, 20240101
    need = 24 * 28 + 1       # 12 months of training rows, each looking back 12 months
    lookback = 100 * 28 + 1  # scale inputs over everything available
    step = 28

    def inputs(self, c, i):
        m = self.MONTH
        row = [c[i] / c[i - n * m] - 1 for n in (1, 3, 6, 12)]
        return row + [stdev(returns(c[i - n * m:i + 1])) for n in (1, 3)]

    def forecast(self, c):
        """Forecast of the next month's volatility-scaled return, or None if prices never move."""
        m, end = self.MONTH, len(c) - 1
        at = list(range(end, 12 * m - 1, -m))[::-1]          # month ends with 12 months behind them
        rows = [self.inputs(c, i) for i in at]
        scale = [stdev(col) for col in zip(*rows)]
        if min(scale) <= 0:
            return None
        rows = [[x / s for x, s in zip(r, scale)] for r in rows[-self.WINDOW - 1:]]
        ys = []
        for i in at[-self.WINDOW - 1:-1]:
            past = [c[i - k * m] / c[i - k * m - m] - 1 for k in range(12)]
            vol = math.sqrt(sum(r * r for r in past) / 12)
            if vol <= 0:
                return None
            ys.append((c[i + m] / c[i] - 1) / vol)
        weights = draws(self.DRAWS, len(scale), self.SEED)
        feats = [fourier(r, weights, self.GAMMA) for r in rows]
        spread = []
        for col in zip(*feats[:-1]):
            mean = sum(col) / len(col)
            spread.append(math.sqrt(sumprod(col, col) / len(col) - mean * mean + 1e-18))
        feats = [[x / s for x, s in zip(f, spread)] for f in feats]
        return kernel_ridge(feats[:-1], ys, feats[-1], self.Z)

    def signal(self, closes):
        out = {}
        for coin, c in closes.items():
            f = self.forecast(c)
            out[coin] = size(ewma_vol(c[-366:])) if f is not None and f > 0 else 0.0
        return out

    def target(self, history):
        """The latest month's decision alone: a band would mean refitting every past month."""
        flat = {coin: 0.0 for coin in history}
        today = last_day(history)
        if today is None:
            return flat
        anchor = today - (today - 3) % self.step
        window = {}
        for coin in sorted(history):
            got = daily_closes(history[coin], today, self.lookback + self.step)
            if got and anchor - got[0] + 1 >= self.min_bars:
                window[coin] = tuple(got[1][:anchor - got[0] + 1][-self.lookback:])
        key = tuple(window.items())
        if key not in self._memo:
            self._memo.clear()
            self._memo[key] = limit(self.signal(window))
        return {**flat, **self._memo[key]}


# ---------------------------------------------------------------- linear Deep Momentum Network

HISTORY = 5              # each input vector holds today's features and those of 5 days before
RETURNS = (1, 30, 91, 182, 365)


def winsorise(xs, halflife=252, width=5):
    """Cap each value at `width` exponentially weighted deviations from the weighted mean so far."""
    keep = 0.5 ** (1 / halflife)
    one = two = bottom = 0.0
    out = []
    for x in xs:
        if x is None:
            out.append(None)
            continue
        one, two, bottom = one * keep + x, two * keep + x * x, bottom * keep + 1
        mean = one / bottom
        room = width * math.sqrt(max(0.0, two / bottom - mean * mean))
        out.append(min(mean + room, max(mean - room, x)))
    return out


def momentum_inputs(closes):
    """One row per day (or None): 8 features for each of the last HISTORY + 1 days."""
    vol = [v / math.sqrt(365) for v in ew_vol(closes)]
    cols = []
    for n in RETURNS:
        cols.append([(c / closes[i - n] - 1) / (vol[i] * math.sqrt(n)) if i >= n and vol[i] > 0 else None
                     for i, c in enumerate(closes)])
    days = list(zip(*(winsorise(col) for col in cols + macd_trends(closes))))
    rows = []
    for i in range(len(days)):
        window = days[max(0, i - HISTORY):i + 1]
        ok = len(window) == HISTORY + 1 and all(None not in d for d in window)
        rows.append([x for d in window for x in d] if ok else None)
    return rows


class Path:
    """Consecutive days of one coin: inputs, leverage 15%/volatility, next-day returns."""

    def __init__(self, rows, lever, nexts):
        self.rows, self.lever, self.nexts = rows, lever, nexts
        self.cols = list(zip(*rows))


def sharpe_loss(w, b, paths, cost, l1, grad=True):
    """Minus the annualised Sharpe ratio of returns after costs, plus l1*|w|, and its gradient.

    Position X = tanh(w.u + b); return X*k*r - cost*|X*k - previous X*k|, k = leverage.
    """
    xs, rs, signs = [], [], []
    for p in paths:
        x = [math.tanh(sumprod(w, u) + b) for u in p.rows]
        held = [a * k for a, k in zip(x, p.lever)]
        moves = [0.0] + [h2 - h1 for h1, h2 in zip(held, held[1:])]
        xs.append(x)
        signs.append([(d > 0) - (d < 0) for d in moves])
        rs.append([h * r - cost * abs(d) for h, r, d in zip(held, p.nexts, moves)])
    flat = [r for day in rs for r in day]
    n = len(flat)
    mean = sum(flat) / n
    sd = math.sqrt(sum((r - mean) ** 2 for r in flat) / n)
    penalty = l1 * sum(map(abs, w))
    if sd < 1e-12:
        return penalty, [0.0] * len(w), 0.0
    year = math.sqrt(365)
    loss = -year * mean / sd + penalty
    if not grad:
        return loss, None, None
    gw, gb = [l1 * ((v > 0) - (v < 0)) for v in w], 0.0
    for p, x, r, s in zip(paths, xs, rs, signs):
        dr = [-year / n * (1 / sd - mean * (v - mean) / sd ** 3) for v in r]
        dz = []
        for i in range(len(x)):
            g = dr[i] * (p.nexts[i] - cost * s[i])
            if i + 1 < len(x):
                g += dr[i + 1] * cost * s[i + 1]
            dz.append(g * p.lever[i] * (1 - x[i] * x[i]))
        gb += sum(dz)
        for j, col in enumerate(p.cols):
            gw[j] += sumprod(dz, col)
    return loss, gw, gb


class LinearMomentumNetwork(Daywise):
    name = "dmn_linear_sharpe"
    source = (
        "Lim, Zohren, Roberts (2019), Enhancing Time Series Momentum Strategies Using Deep Neural Networks, "
        "https://arxiv.org/abs/1904.04912 . Authors at the Oxford-Man Institute, University of Oxford (funded "
        "by Man Group), not Man AHL. Published: position tanh(w.u + b) on 5 returns and 3 MACD trends with "
        "5 days of history, Sharpe loss on returns after costs (sec. VI-A), L1 penalty, Adam, 100 epochs, last "
        "10% for validation, stop after 25 without gain. Their 50-run search is not repeated: learning rate "
        "0.01, batch 256, gradient norm 1, L1 0.001 are single values from inside their grid, picked by us. "
        "Ours: cost 0.3% a side, year of 365 days, inputs winsorised after scaling, retrained yearly not every "
        "5 years, cash unless validation Sharpe after costs is positive, long or flat, acted on weekly, 25% "
        "target, caps, 0.02 band. In the paper the linear Sharpe model trails the simple trend rules. No code "
        "copied.")
    lookback = 366 + HISTORY
    refit_days = 365
    COST, L1, RATE, NORM = 0.003, 0.001, 0.01, 1.0
    LENGTH, PATHS = 63, 4            # 4 paths of 63 days make a batch of about 256
    EPOCHS, PATIENCE, SEED = 100, 25, 1904
    MIN_DAYS = 250                   # labelled days needed before training

    def __init__(self):
        super().__init__()
        self.weights = None          # (w, b)
        self.evidence = None         # validation Sharpe after costs, for reports

    def _paths(self, history):
        """(training paths, validation paths), split by date so validation is the newest 10%."""
        today, days = last_day(history), []
        for coin in sorted(history) if today is not None else ():
            got = daily_closes(history[coin], today, len(history[coin]))
            if not got:
                continue
            first, c = got
            vol = ew_vol(c)
            days.append([(first + i, row, 0.15 / vol[i], c[i + 1] / c[i] - 1)
                         for i, row in enumerate(momentum_inputs(c)[:-1]) if row])
        dates = sorted({d[0] for coin in days for d in coin})
        if len(dates) < self.MIN_DAYS:
            return [], []
        split = dates[len(dates) * 9 // 10]
        train, check = [], []
        for coin in days:
            # the last training label is the return into the split day, known by then
            for part, out in ((lambda d: d < split, train), (lambda d: d >= split, check)):
                chosen = [d for d in coin if part(d[0])]
                for i in range(0, len(chosen), self.LENGTH):
                    piece = chosen[i:i + self.LENGTH]
                    if len(piece) > 1 and piece[-1][0] - piece[0][0] == len(piece) - 1:
                        out.append(Path(*zip(*(d[1:] for d in piece))))
        return train, check

    def fit(self, history):
        self._memo.clear()
        self.weights = self.evidence = None
        train, check = self._paths(history)
        if not train or not check:
            return
        rng = random.Random(self.SEED)
        k = len(train[0].cols)
        w, b = [rng.gauss(0, 0.01) for _ in range(k)], 0.0
        one, two = [0.0] * (k + 1), [0.0] * (k + 1)
        best, chosen, stale, step = math.inf, None, 0, 0
        for _ in range(self.EPOCHS):
            rng.shuffle(train)
            for i in range(0, len(train), self.PATHS):
                _, gw, gb = sharpe_loss(w, b, train[i:i + self.PATHS], self.COST, self.L1)
                g = gw + [gb]
                norm = math.sqrt(sumprod(g, g))
                if norm > self.NORM:
                    g = [v * self.NORM / norm for v in g]
                step += 1
                one = [0.9 * m + 0.1 * v for m, v in zip(one, g)]
                two = [0.999 * m + 0.001 * v * v for m, v in zip(two, g)]
                fix1, fix2 = 1 - 0.9 ** step, 1 - 0.999 ** step
                move = [self.RATE * m / fix1 / (math.sqrt(v / fix2) + 1e-8) for m, v in zip(one, two)]
                w, b = [x - d for x, d in zip(w, move)], b - move[-1]
            loss = sharpe_loss(w, b, check, self.COST, 0.0, grad=False)[0]
            if loss < best:
                best, chosen, stale = loss, (w, b), 0
            else:
                stale += 1
                if stale >= self.PATIENCE:
                    break
        self.evidence = -best
        if best < 0:
            self.weights = chosen

    def daily(self, closes):
        if self.weights is None:
            return [0.0] * len(closes)
        w, b = self.weights
        return [size(v) * max(0.0, math.tanh(sumprod(w, u) + b)) if u else None
                for v, u in zip(ew_vol(closes), momentum_inputs(closes))]
