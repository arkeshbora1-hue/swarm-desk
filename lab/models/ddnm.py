"""Batch 2: Dynamic Dependence Network Model. All code is our own.

One Bayesian regression per coin on log prices, with an intercept, own lags and the same-day
prices of "parent" coins that come later in a fixed order. Coefficients and variances drift;
many versions run side by side and are averaged by how well each predicted.
"""
import math
import random
from bisect import bisect
from itertools import accumulate, combinations
from math import sumprod

from .base import MAX_COIN, MAX_TOTAL, Strategy, daily_closes, last_day, limit
from .ml import solve

GRID = (0.975, 0.98, 0.985, 0.99, 0.995)     # state and volatility discounts, Table 2
ALPHA = 0.98                                 # power discount of model probabilities
LAGS = 2
PARENT = 0.3                                 # prior chance that a possible parent is used
DROP = 0.001                                 # versions less likely than this after training go
HORIZON = 5
TARGET = 0.005                               # wanted return over the horizon
# Starting beliefs (the paper gives none): a random walk, loosely held.
START_SPREAD, START_N = 10.0, 10.0


def student(x2, r):
    """Log density of a Student-t with r degrees of freedom at squared standardised distance x2,
    without the scale term."""
    return (math.lgamma((r + 1) / 2) - math.lgamma(r / 2) - 0.5 * math.log(r * math.pi)
            - (r + 1) / 2 * math.log1p(x2 / r))


def predictors(shape, ys, t):
    """F for a (coin, parents, lags) shape on day t of the rows ys (one tuple of prices a day)."""
    j, parents, lags = shape
    return [1.0] + [ys[t - i][j] for i in range(1, lags + 1)] + [ys[t][p] for p in parents]


def kalman(m, c, f, y, delta):
    """One day of eq. A2-A4 for the coefficients, with C kept as a multiple of the variance
    estimate s: C = s*c. In that form neither m nor c depends on the volatility discount.
    Returns the new (m, c), the error e and q/s."""
    rf = [sumprod(row, f) / delta for row in c]
    q = 1 + sumprod(f, rf)
    e = y - sumprod(f, m)
    m = [a + v * e / q for a, v in zip(m, rf)]
    c = [[x / delta - u * v / q for x, v in zip(row, rf)] for row, u in zip(c, rf)]
    return m, c, e, q


class Network:
    """All versions of the model for one group of coins, after some days of data.

    coef[(shape, delta)] = (m, c); versions[j] = {(shape, delta, beta): (log weight, s)};
    n[beta] is the degrees of freedom, the same for every version with that discount.
    """

    def __init__(self, coins, first, noise):
        self.coef, self.versions = {}, [{} for _ in range(coins)]
        self.n = dict.fromkeys(GRID, START_N)
        for j in range(coins):
            later = range(j + 1, coins)
            for k in range(len(later) + 1):
                for parents in combinations(later, k):
                    prior = k * math.log(PARENT) + (len(later) - k) * math.log(1 - PARENT)
                    for lags in range(LAGS + 1):
                        shape, d = (j, parents, lags), 1 + lags + k
                        m = [0.0] * d
                        m[1 if lags else 0] = 1.0 if lags else first[j]
                        c = [[START_SPREAD * (a == b) for b in range(d)] for a in range(d)]
                        for delta in GRID:
                            self.coef[shape, delta] = m, c
                            for beta in GRID:
                                self.versions[j][shape, delta, beta] = prior, noise[j]

    def after(self, ys, t):
        """The network once day t is known. The old one is left as it was."""
        new = object.__new__(Network)
        new.coef, new.versions, new.n = {}, [], {}
        flat = {}
        fs = {}
        for (shape, delta), (m, c) in self.coef.items():
            if shape not in fs:
                fs[shape] = predictors(shape, ys, t)
            m, c, e, q = kalman(m, c, fs[shape], ys[t][shape[0]], delta)
            new.coef[shape, delta] = m, c
            flat[shape, delta] = e * e / q, 0.5 * math.log(q)
        for b, n in self.n.items():
            new.n[b] = b * n + 1
        fixed = {b: (b * n, student(0.0, b * n)) for b, n in self.n.items()}
        for versions in self.versions:
            out, top = {}, -math.inf
            for key, (weight, s) in versions.items():
                shape, delta, beta = key
                e2, half = flat[shape, delta]
                r, const = fixed[beta]
                x2 = e2 / s
                weight = (ALPHA * weight + const - (r + 1) / 2 * math.log1p(x2 / r)
                          - half - 0.5 * math.log(s))
                top = max(top, weight)
                out[key] = weight, s * (r + x2) / (r + 1)
            new.versions.append({k: (w - top, s) for k, (w, s) in out.items()})
        return new

    def chances(self, j):
        ps = {k: math.exp(w) for k, (w, _) in self.versions[j].items()}
        total = sum(ps.values())
        return {k: p / total for k, p in ps.items()}

    def prune(self):
        for j, versions in enumerate(self.versions):
            ps = self.chances(j)
            keep = {k for k, p in ps.items() if p >= DROP} or {max(ps, key=ps.get)}
            self.versions[j] = {k: v for k, v in versions.items() if k in keep}
        used = {k[:2] for versions in self.versions for k in versions}
        self.coef = {k: v for k, v in self.coef.items() if k in used}


def simulate(net, ys, pairs, rng):
    """Paths of log prices over HORIZON days (App. C2): draw a version per coin, then day by day
    draw each coin from its Student-t given its lags and its parents' drawn prices.

    Paths come in mirrored pairs and versions are drawn at evenly spaced chances, which cuts
    the noise in the average far below that of independent draws. Returns changes in log price.
    """
    coins, plans = len(net.versions), []
    for versions, j in zip(net.versions, range(coins)):
        ps = net.chances(j)
        keys = list(ps)
        steps = list(accumulate(ps.values()))
        shift = rng.random()
        picks = [keys[min(len(keys) - 1, bisect(steps, (i + shift) / pairs))] for i in range(pairs)]
        rng.shuffle(picks)
        cache = {}
        for key in set(picks):
            shape, delta, beta = key
            m, c = net.coef[shape, delta]
            cache[key] = (shape, m, c, delta, beta * net.n[beta], beta, math.sqrt(versions[key][1]))
        plans.append([cache[k] for k in picks])
    past, out = [tuple(y) for y in ys[-LAGS:]], []
    order = range(coins - 1, -1, -1)
    for i in range(pairs):
        noise = []
        for step in range(HORIZON):
            day = [None] * coins
            for j in order:
                r = plans[j][i][4] * plans[j][i][5] ** step
                day[j] = rng.gauss(0, 1) / math.sqrt(rng.gammavariate(r / 2, 2) / r)
            noise.append(day)
        for sign in (1, -1):
            path = list(past)
            for step in range(HORIZON):
                day = [0.0] * coins
                path.append(day)
                t = len(path) - 1
                for j in order:
                    shape, m, c, delta, _, _, sd = plans[j][i]
                    f = predictors(shape, path, t)
                    spread = sumprod(f, [sumprod(row, f) for row in c]) / delta ** (step + 1)
                    day[j] = sumprod(f, m) + sign * noise[step][j] * sd * math.sqrt(1 + max(0.0, spread))
            out.append([a - b for a, b in zip(path[-1], past[-1])])
    return out


def portfolio(f, q, target):
    """Long-only weights that sum to 1, forecast exactly `target`, and have the least variance
    (the paper's rule 2). If every coin forecasts more than the target, the least-variance
    weights; if none reaches it, None."""
    if max(f) < target:
        return None
    fixed = min(f) <= target
    best = None
    for k in range(1, len(f) + 1):
        for on in combinations(range(len(f)), k):
            rows = [[1.0] * k] + ([[f[i] for i in on]] if fixed else [])
            if k == 1:
                if fixed and abs(f[on[0]] - target) > 1e-12:
                    continue
                w = [1.0]
            else:
                n = len(rows)
                a = [[q[i][j] for j in on] + [r[x] for r in rows] for x, i in enumerate(on)]
                a += [list(r) + [0.0] * n for r in rows]
                try:
                    w = solve(a, [0.0] * k + [1.0, target][:n])[:k]
                except ZeroDivisionError:
                    continue
            if min(w) < -1e-9 or not all(map(math.isfinite, w)):
                continue
            risk = sum(w[a] * w[b] * q[i][j] for a, i in enumerate(on) for b, j in enumerate(on))
            if best is None or risk < best[0]:
                full = [0.0] * len(f)
                for i, x in zip(on, w):
                    full[i] = max(0.0, x)
                best = risk, full
    return best and best[1]


class DependenceNetwork(Strategy):
    name = "ddnm"
    source = (
        "Zhao, Xie, West (2016), Dynamic Dependence Networks: Financial Time Series Forecasting and "
        "Portfolio Decisions, Applied Stochastic Models in Business and Industry 32, 311-339, "
        "https://arxiv.org/abs/1606.08339 . Zhao is listed at Citadel LLC, Xie and West at Duke University; "
        "the paper states the views are the authors' own, and does not deduct trading costs. Published: the "
        "recursions, version averaging, discounts 0.975-0.995, up to 2 lags, parent chance 0.3, drop below "
        "0.001, 5-day forecasts, long-only least variance at a 0.5% five-day target. Ours: power discount "
        "fixed at their 0.98 example, coins in alphabetical order, starting beliefs, two years of training "
        "days at most, retrained every 90 days, 250 mirrored pairs of paths instead of 10,000 paths, cash "
        "when no coin reaches the target, weights scaled to 0.80 and capped at 0.25, 0.05 band. No code "
        "copied.")
    lookback = 250           # shared days needed to train
    refit_days = 90
    TRAIN, PAIRS, SEED, BAND = 730, 250, 160608339, 0.05

    def __init__(self):
        super().__init__()
        self._clear()

    def _clear(self):
        self.coins = self.day = self.centre = self.net = None
        self._memo = {}      # speed only: the network and holdings after each later day
        self._chain = []

    def _shared(self, history):
        """(coins, first day, [log prices of every coin]) over the days all coins have."""
        today = last_day(history)
        got = {c: daily_closes(b, today, len(b)) for c, b in history.items()} if today is not None else {}
        coins = tuple(sorted(c for c, g in got.items() if g))
        if not coins:
            return (), 0, []
        first = max(got[c][0] for c in coins)
        return coins, first, list(zip(*([math.log(p) for p in got[c][1][first - got[c][0]:]]
                                        for c in coins)))

    def fit(self, history):
        self._clear()
        coins, first, logs = self._shared(history)
        if len(logs) < self.lookback:
            return
        ys = logs[-self.TRAIN:]
        noise = []
        for col in zip(*ys[:31]):
            steps = [b - a for a, b in zip(col, col[1:])]
            noise.append(sum(d * d for d in steps) / len(steps))
        if min(noise) <= 0:
            return
        centre = [sum(col) / len(col) for col in zip(*ys)]
        ys = [tuple(a - b for a, b in zip(y, centre)) for y in ys]
        net = Network(len(coins), ys[0], noise)
        for t in range(LAGS, len(ys)):
            net = net.after(ys, t)
        net.prune()
        self.coins, self.centre, self.net = coins, centre, net
        self.day = first + len(logs) - 1

    def forecast(self, net, ys, day):
        """Mean and covariance of simple returns over HORIZON days."""
        moves = simulate(net, ys, self.PAIRS, random.Random(self.SEED + day))
        cols = [[math.expm1(max(-5.0, min(5.0, m[j]))) for m in moves] for j in range(len(ys[-1]))]
        f = [sum(c) / len(c) for c in cols]
        dev = [[x - a for x in c] for c, a in zip(cols, f)]
        return f, [[sumprod(a, b) / (len(a) - 1) for b in dev] for a in dev]

    def _next(self, held, net, ys, day):
        f, q = self.forecast(net, ys, day)
        w = portfolio(f, q, TARGET)
        raw = limit({c: MAX_TOTAL * x for c, x in zip(self.coins, w or [0.0] * len(f))})
        out = {}
        for coin, new in raw.items():
            old = held.get(coin, 0.0)
            out[coin] = new if new == 0 or old == 0 or abs(new - old) >= self.BAND else old
        return limit(out)

    def target(self, history):
        """Follow the network from the last training day to today, deciding every fifth day."""
        flat = {coin: 0.0 for coin in history}
        if self.net is None:
            return flat
        coins, first, logs = self._shared(history)
        start = self.day - first
        if coins != self.coins or start < LAGS or start >= len(logs):
            return flat
        ys = [tuple(a - b for a, b in zip(y, self.centre)) for y in logs[start - LAGS:]]
        chain = self._chain
        for i in range(LAGS, len(ys)):
            k, seen = i - LAGS, tuple(ys[:LAGS + 1]) if i == LAGS else ys[i]
            if k < len(chain) and chain[k][0] == seen:
                continue
            del chain[k:]
            net, held = (chain[k - 1][1].after(ys, i), chain[k - 1][2]) if k else (self.net, {})
            day = self.day + k
            if k == 0 or day % HORIZON == 0:
                held = self._next(held, net, ys[:i + 1], day)
            chain.append((seen, net, held))
        return {**flat, **chain[len(ys) - 1 - LAGS][2]}
