"""Learning blocks shared by every learned model. All code is our own.

Samples are always [(day, [(row, label), ...])], oldest first, with labels that end no later
than the next sample day.
"""
import math

from .base import ANCHOR, daily_closes, last_day, stdev


def solve(a, b):
    """Solve a x = b by Gaussian elimination with partial pivoting."""
    n = len(b)
    m = [list(row) + [v] for row, v in zip(a, b)]
    for i in range(n):
        p = max(range(i, n), key=lambda r: abs(m[r][i]))
        m[i], m[p] = m[p], m[i]
        for r in range(i + 1, n):
            f = m[r][i] / m[i][i]
            for k in range(i, n + 1):
                m[r][k] -= f * m[i][k]
    x = [0.0] * n
    for i in reversed(range(n)):
        x[i] = (m[i][n] - sum(m[i][k] * x[k] for k in range(i + 1, n))) / m[i][i]
    return x


class Standardiser:
    """Mean and scale learned from the rows given, so pass training rows only."""

    def __init__(self, rows):
        n, k = len(rows), len(rows[0])
        self.mean = [sum(r[j] for r in rows) / n for j in range(k)]
        self.scale = [math.sqrt(sum((r[j] - self.mean[j]) ** 2 for r in rows) / n) or 1.0
                      for j in range(k)]

    def __call__(self, row):
        return [(x - m) / s for x, m, s in zip(row, self.mean, self.scale)]


class Ridge:
    """Least squares with an L2 penalty (per observation) on standardised features."""

    def __init__(self, rows, ys, penalty):
        n, k = len(rows), len(rows[0])
        self.scaler = Standardiser(rows)
        self.base = sum(ys) / n
        z = [self.scaler(r) for r in rows]
        a = [[sum(r[i] * r[j] for r in z) / n + (penalty if i == j else 0.0) for j in range(k)]
             for i in range(k)]
        self.coef = solve(a, [sum(r[j] * (y - self.base) for r, y in zip(z, ys)) / n
                              for j in range(k)])

    def predict(self, row):
        return self.base + sum(b * x for b, x in zip(self.coef, self.scaler(row)))


def make_samples(history, lookback, horizon, build):
    """build(window, future_close) -> (row, label) or None. `horizon` is a multiple of 7 days.

    Samples are `horizon` days apart, so labels never overlap, and every label is already
    known at the last bar of `history`.
    """
    dates, today = {}, last_day(history)
    for coin in sorted(history) if today is not None else ():
        got = daily_closes(history[coin], today, len(history[coin]))
        if not got:
            continue
        first, c = got
        i = lookback - 1
        i += (ANCHOR - first - i) % horizon
        while i + horizon < len(c):
            sample = build(c[i - lookback + 1:i + 1], c[i + horizon])
            if sample:
                dates.setdefault(first + i, []).append(sample)
            i += horizon
    return sorted(dates.items())


def pairs(dates):
    """Flatten samples to (rows, labels)."""
    flat = [p for _, day in dates for p in day]
    return [r for r, _ in flat], [y for _, y in flat]


def walk_forward_t(dates, train, folds=5):
    """t-statistic of out-of-sample forecasts: train on the past, predict the next fold, repeat.

    train(rows, labels) returns an object with predict(row). Coins move together, so each
    date counts as one observation.
    """
    cuts = [len(dates) * k // folds for k in range(folds + 1)]
    scores = []
    for k in range(1, folds):
        rows, ys = pairs(dates[:cuts[k]])
        model, base = train(rows, ys), sum(ys) / len(ys)
        for _, day in dates[cuts[k]:cuts[k + 1]]:
            scores.append(sum((model.predict(r) - base) * (y - base) for r, y in day) / len(day))
    sd = stdev(scores)
    return sum(scores) / len(scores) / (sd / math.sqrt(len(scores))) if sd > 0 else 0.0
