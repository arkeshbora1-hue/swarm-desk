"""Shared plumbing: clean daily closes, a fixed rebalance calendar, a no-trade band, limits.

target() must be pure, so it cannot remember what it holds. The held position is instead
replayed from the price history over a fixed calendar block. Between rebalance days the
target does not change.
"""
import math

DAY = 86400
MAX_COIN = 0.25
MAX_TOTAL = 0.80
BAND = 0.05          # ignore weight changes smaller than this share of equity
MAX_FILL = 3         # carry a close over at most this many missing days
ANCHOR = 3           # epoch day 3 is a Sunday; its bar closes Monday 00:00 UTC
BLOCK = 364          # the replay restarts on multiples of this many days...
MIN_REPLAY = 182     # ...and always covers at least this many


def _ok(x):
    return isinstance(x, (int, float)) and math.isfinite(x) and x > 0


def daily_closes(candles, last_day, max_days):
    """(first_day, closes), one close per day, ending on last_day.

    Bad bars are dropped. Gaps of up to MAX_FILL days keep the last known close; after a
    longer gap only the bars since the gap are used. A coin with no recent bar gives None.
    """
    by_day = {}
    for bar in candles[-(max_days + 10):]:
        if _ok(bar.c) and _ok(bar.t):
            by_day[int(bar.t // DAY)] = float(bar.c)
    if not by_day:
        return None
    days = sorted(by_day)
    if last_day - days[-1] > MAX_FILL:
        return None
    first, out = days[0], []
    for day in days:
        missing = day - (first + len(out))
        if missing > MAX_FILL:
            first, out = day, []
        elif missing:
            out.extend([out[-1]] * missing)
        out.append(by_day[day])
    out.extend([out[-1]] * (last_day - days[-1]))
    return first, out


def last_day(history):
    """Day number of the newest bar of any coin, or None."""
    lasts = [bars[-1].t for bars in history.values() if bars and _ok(bars[-1].t)]
    return int(max(lasts) // DAY) if lasts else None


def limit(weights):
    """Long or flat, at most MAX_COIN each and MAX_TOTAL together. Anything odd becomes 0."""
    out = {c: min(MAX_COIN, w) if _ok(w) else 0.0 for c, w in weights.items()}
    total = sum(out.values())
    if total > MAX_TOTAL:
        out = {c: w * MAX_TOTAL / total * (1 - 1e-12) for c, w in out.items()}
    return out


def returns(closes):
    return [b / a - 1 for a, b in zip(closes, closes[1:])]


def stdev(xs):
    m = sum(xs) / len(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def ewma_vol(closes, com=60):
    """Annualised volatility, exponentially weighted, centre of mass `com` days (MOP 2012)."""
    d, rs = com / (com + 1), returns(closes)
    ws = [d ** i for i in range(len(rs) - 1, -1, -1)]
    total = sum(ws)
    m = sum(w * r for w, r in zip(ws, rs)) / total
    return math.sqrt(365 * sum(w * (r - m) ** 2 for w, r in zip(ws, rs)) / total)


class Strategy:
    name = source = ""
    interval = "1d"
    lookback = 0         # most daily closes a signal looks at
    need = None          # fewest it can work with; None means the full lookback
    step = 7             # days between rebalances (a multiple of 7)
    refit_days = None    # suggested refit interval; None means nothing is learned

    def __init__(self):
        self._memo = {}  # speed only: signals by exact input window; cleared by a learner's fit

    @property
    def min_bars(self):
        return self.need or self.lookback

    def fit(self, history):
        """Nothing to learn by default."""

    def signal(self, closes):
        """Raw information from {coin: the last `lookback` closes}; coins with fewer than min_bars are absent."""
        raise NotImplementedError

    def decide(self, held, signal):
        """Next weights from held weights and signal. Default: raw weights with a no-trade band."""
        out = {}
        for coin, raw in limit(signal).items():
            old = held.get(coin, 0.0)
            out[coin] = raw if raw == 0 or old == 0 or abs(raw - old) >= BAND else old
        return out

    def target(self, history):
        flat = {coin: 0.0 for coin in history}
        today = last_day(history)
        if today is None:
            return flat
        anchor = today - (today - ANCHOR) % self.step
        start = (anchor - MIN_REPLAY) // BLOCK * BLOCK + ANCHOR
        span = BLOCK + MIN_REPLAY + self.lookback + self.step
        series = {}
        for coin in sorted(history):
            got = daily_closes(history[coin], today, span)
            if got:
                series[coin] = got
        held = {}
        for day in range(start, anchor + 1, self.step):
            window = {}
            for coin, (first, closes) in series.items():
                end = day - first + 1
                if end >= self.min_bars:
                    window[coin] = tuple(closes[max(0, end - self.lookback):end])
            key = tuple(window.items())
            if key not in self._memo:
                if len(self._memo) > 2000:
                    self._memo.clear()
                self._memo[key] = self.signal(window) if window else {}
            held = limit(self.decide(held, self._memo[key]))
        return {**flat, **held}
