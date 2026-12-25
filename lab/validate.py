"""Walk-forward backtester for the paper-trading lab. See lab/CONTRACT.md.

Timing     A decision uses bars that have closed and fills at the next bar's open. The first
           decision uses the last close before `start`; the last bar is marked at its close
           with no forced sale (for models and baselines alike).
Leakage    Each strategy gets its own lists, which grow by one bar as bars close, so later
           bars are never in the objects it is given. fit() gets copies. Opening files, sockets
           or processes inside fit() or target() is an error.
Costs      A fill pays `slip_bps` on the price and `fee_bps` on the filled value. Every change
           in holding pays, whether from a new target or from putting a drifted one back.
Band       A coin is traded back to target only when its weight is off by more than 2 points
           of equity or a tenth of the target, whichever is smaller. Without a band the engine
           would pay for hundreds of tiny trades a year that no one would place; a tighter band
           adds cost, a wider one lets risk drift. Entries and full exits always trade. Limits
           (0.25 a coin, 0.80 total) bind on targets; if drift takes the total over 0.82,
           every coin is put back on target. It is a constant, not a knob to tune.
Coins      Aligned on a UTC time grid. A coin joins once it has min_bars closed bars (and the
           model is fitted again then). A coin with no bar cannot trade; it keeps its last
           close, its share counts against the 0.80, and orders for it lapse.
Sharpe     Per bar, no risk-free rate, annualised for 365 days (2190 4h bars, 365 daily bars).
"""
import argparse
import hashlib
import inspect
import json
import math
import os
import sys
import threading
import time
from bisect import bisect_left, bisect_right
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from statistics import NormalDist, variance

DAY = 86_400
YEAR = 365 * DAY
STEPS = {"4h": 4 * 3600, "1d": DAY}
COINS = ("BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT")
HOLDOUT_START = 1_735_689_600          # 2025-01-01 UTC
HOLDOUT_LOG = Path(__file__).with_name("holdout_log.jsonl")
MAX_COIN, MAX_TOTAL = 0.25, 0.80
BAND, BAND_SHARE = 0.02, 0.10
EPS = 1e-9


class HoldoutLocked(RuntimeError):
    """The window reaches into the locked test period."""


class BadTarget(ValueError):
    """A strategy asked for something the rules do not allow."""


class ImpureStrategy(RuntimeError):
    """A strategy touched files, the network or a process, or edited its history."""


@dataclass
class Result:
    """Money is in units of starting equity (1.0). Ratios are fractions, not percent."""
    name: str
    total_return: float
    cagr: float
    sharpe: float
    max_drawdown: float            # positive; measured on bar closes
    turnover: float                # traded value / equity, both sides, per year
    trades: int                    # number of fills
    fees: float                    # exchange fees only; see slippage
    exposure: float                # average share of equity in coins at bar closes
    equity: list                   # [(time, value)]
    buy_hold_return: float         # equal weight, fully invested, same window and costs
    by_year: dict
    slippage: float = 0.0
    kind: str = "model"            # or "baseline"
    source: str = ""
    interval: str = ""
    start: float = 0.0
    end: float = 0.0
    fee_bps: float = 0.0
    slip_bps: float = 0.0
    refit_days: float | None = None        # as used
    missing_bars: int = 0          # coin-bars absent after a coin's first bar in the window
    deflated_sharpe: float | None = None   # probability, set by compare()
    trials: int | None = None


# ---------------------------------------------------------------- dates and the holdout lock

def epoch(when):
    if isinstance(when, str):
        return datetime.strptime(when, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp()
    return float(when)


def _unlock(end, factory, reason, **detail):
    """Raise if `end` is past the lock. With a reason, log the use first, then allow it."""
    if end <= HOLDOUT_START:
        return
    if not isinstance(reason, str) or not reason.strip():
        raise HoldoutLocked("end is after 2025-01-01, the locked test period; "
                            "only the Risk team opens it, with holdout_reason")
    entry = {"time": datetime.fromtimestamp(time.time(), timezone.utc).isoformat(),
             "model": factory().name, "code_hash": code_hash(factory),
             "reason": reason.strip(), "end": end, **detail}
    with open(HOLDOUT_LOG, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def code_hash(factory):
    """SHA-256 over the strategy's source, the lab modules it uses and its plain settings."""
    strategy = factory()
    queue = [c.__module__ for c in type(strategy).__mro__ if c is not object]
    seen, digest = set(), hashlib.sha256()
    while queue:
        name = queue.pop()
        module = sys.modules.get(name)
        if name in seen or module is None:
            continue
        seen.add(name)
        for value in list(vars(module).values()):
            used = value.__name__ if inspect.ismodule(value) else getattr(value, "__module__", None)
            if isinstance(used, str) and used.startswith("lab."):
                queue.append(used)
    for name in sorted(seen):
        path = getattr(sys.modules[name], "__file__", None)
        if path and os.path.exists(path):
            digest.update(name.encode() + b"\0" + Path(path).read_bytes().replace(b"\r\n", b"\n"))
    plain = {k: v for k, v in vars(strategy).items()
             if isinstance(v, (bool, int, float, str, tuple, type(None)))}
    digest.update(repr((type(strategy).__qualname__, sorted(plain.items()))).encode())
    return digest.hexdigest()


# ---------------------------------------------------------------- strategy purity

_guarded = {}            # thread id -> violations seen during the current strategy call
_hooked = False
_BANNED = {"open", "socket.connect", "socket.getaddrinfo", "urllib.Request",
           "subprocess.Popen", "os.system"}


def _audit(event, args):
    if not _guarded or event not in _BANNED:
        return
    seen = _guarded.get(threading.get_ident())
    if seen is None:
        return
    if event == "open" and (not isinstance(args[0], (str, bytes, os.PathLike)) or
                            os.fsdecode(args[0]).endswith((".py", ".pyc", ".pyd", ".dll", ".so"))):
        return           # an import inside the call
    seen.append(event)
    raise ImpureStrategy(f"strategy used {event}")


@contextmanager
def _pure():
    global _hooked
    if not _hooked:      # audit hooks cannot be removed, so add only one
        sys.addaudithook(_audit)
        _hooked = True
    me = threading.get_ident()
    seen = _guarded[me] = []
    try:
        yield
    finally:
        del _guarded[me]
    if seen:             # the strategy swallowed the exception
        raise ImpureStrategy(f"strategy used {', '.join(seen)}")


def check_targets(raw, allowed):
    """Return clean targets or raise BadTarget. Never clips: a bad target is a bug."""
    if not isinstance(raw, dict):
        raise BadTarget(f"target() returned {type(raw).__name__}, not a dict")
    total = 0.0
    for coin, w in raw.items():
        if coin not in allowed:
            raise BadTarget(f"unknown coin {coin!r}")
        if isinstance(w, bool) or not isinstance(w, (int, float)) or not math.isfinite(w):
            raise BadTarget(f"{coin}: target {w!r} is not a finite number")
        if not 0 <= w <= MAX_COIN + EPS:
            raise BadTarget(f"{coin}: target {w} is outside 0..{MAX_COIN}")
        total += w
    if total > MAX_TOTAL + EPS:
        raise BadTarget(f"total target {total} is over {MAX_TOTAL}")
    return raw


def _schedule(strategy, refit_days):
    """The caller's refit interval, else the one the strategy declares, else fit once."""
    return refit_days if refit_days is not None else getattr(strategy, "refit_days", None)


class _Runner:
    """Calls one strategy over time, showing it closed bars only."""

    def __init__(self, strategy, refit_days, record=None):
        self.strategy, self.record = strategy, record
        self.refit = _schedule(strategy, refit_days)
        self.min_bars = max(1, strategy.min_bars)
        self.fitted, self.fitted_coins = None, frozenset()

    def __call__(self, shown, now):
        ready = {s: bars for s, bars in shown.items() if len(bars) >= self.min_bars}
        if not ready:
            return None
        due = self.refit is not None and self.fitted is not None \
            and now - self.fitted >= self.refit * DAY
        if self.fitted is None or due or ready.keys() - self.fitted_coins:
            with _pure():
                self.strategy.fit({s: bars[:] for s, bars in ready.items()})
            self.fitted, self.fitted_coins = now, frozenset(ready)
        targets = _ask(self.strategy, ready)
        if self.record is not None:
            self.record[now] = (targets, self.fitted)
        return targets


def _ask(strategy, ready):
    ends = {s: (len(bars), bars[-1]) for s, bars in ready.items()}
    with _pure():
        raw = strategy.target(dict(ready))
    for s, bars in ready.items():
        if len(bars) != ends[s][0] or bars[-1] is not ends[s][1]:
            raise ImpureStrategy(f"target() changed the {s} history it was given")
    return dict(check_targets(raw, ready))


# ---------------------------------------------------------------- engine

def _coins(data, interval):
    """`data` is {coin: bars}, or {interval: {coin: bars}} when models differ in interval."""
    return data[interval] if data and all(k in STEPS for k in data) else data


def _prepare(data, interval, end):
    """Checked private lists of the bars that have closed by `end`."""
    if interval not in STEPS:
        raise ValueError(f"interval must be one of {list(STEPS)}, not {interval!r}")
    step, out, closest = STEPS[interval], {}, None
    for coin, bars in _coins(data, interval).items():
        bars = list(bars[:bisect_right(bars, end - step, key=lambda c: c.t)])
        last = None
        for c in bars:
            if c.t % step:
                raise ValueError(f"{coin}: bar at {c.t} is not on the {interval} grid")
            if not (0 < c.o < math.inf and 0 < c.c < math.inf):
                raise ValueError(f"{coin}: bad price at {c.t}")
            if last is not None:
                if c.t <= last:
                    raise ValueError(f"{coin}: bars out of order or repeated at {c.t}")
                closest = c.t - last if closest is None else min(closest, c.t - last)
            last = c.t
        if bars:
            out[coin] = bars
    if closest is not None and closest != step:
        raise ValueError(f"bars are {closest} s apart, not {interval}")
    return out


def _walk(series, step, start):
    """Yield (time, {coin: bar}) for each grid step from the first bar at or after start."""
    at = {s: bisect_left(bars, start, key=lambda c: c.t) for s, bars in series.items()}
    live = [s for s in series if at[s] < len(series[s])]
    if not live:
        raise ValueError("no bars in the window")
    first = int(min(series[s][at[s]].t for s in live))
    last = int(max(series[s][-1].t for s in live))
    for t in range(first, last + 1, step):
        now = {}
        for s in live:
            i, bars = at[s], series[s]
            if i < len(bars) and bars[i].t == t:
                now[s] = bars[i]
                at[s] = i + 1
        yield t, now, t == last


@dataclass
class _Ledger:
    equity: list = field(default_factory=list)
    exposure: float = 0.0
    traded: float = 0.0
    trades: int = 0
    fees: float = 0.0
    slippage: float = 0.0
    missing: int = 0
    cash: float = 1.0
    units: dict = field(default_factory=dict)
    mark: dict = field(default_factory=dict)

    def value(self):
        return self.cash + sum(q * self.mark[s] for s, q in self.units.items())

    def fill(self, coin, qty, price, fee, slip, equity):
        """Buy (qty > 0) or sell at `price` made worse by `slip`, fee on the filled value."""
        paid = qty * price * (1 + slip if qty > 0 else 1 - slip)
        self.cash -= paid + abs(paid) * fee
        self.units[coin] = self.units.get(coin, 0.0) + qty
        self.fees += abs(paid) * fee
        self.slippage += abs(qty) * price * slip
        self.traded += abs(qty) * price / equity
        self.trades += 1

    def close(self, t, bars):
        for s, c in bars.items():
            self.mark[s] = c.c
        self.missing += len(self.mark) - len(bars)
        total = self.value()
        self.equity.append((t, total))
        self.exposure += 1 - self.cash / total


def _simulate(series, step, start, decide, fee, slip, max_total=MAX_TOTAL):
    book, pending = _Ledger(), None
    shown = {s: bars[:bisect_left(bars, start, key=lambda c: c.t)] for s, bars in series.items()}
    for t, bars, last in _walk(series, step, start):
        if not book.equity:
            book.equity.append((t, 1.0))
            pending = decide(shown, t)
        if bars and pending is not None:
            _rebalance(book, bars, pending, fee, slip, max_total)
        book.close(t + step, bars)
        for s, c in bars.items():
            shown[s].append(c)
        if bars and not last:
            pending = decide(shown, t + step)
    return book


def _rebalance(book, bars, targets, fee, slip, max_total):
    for s, c in bars.items():
        book.mark[s] = c.o
    equity = book.value()
    held = {s: q * book.mark[s] / equity for s, q in book.units.items() if q}
    stuck = sum(w for s, w in held.items() if s not in bars)
    want = {s: targets.get(s, 0.0) for s in bars}
    asked, room = sum(want.values()), max(0.0, max_total - stuck)
    if stuck and asked > room:
        want = {s: w * room / asked for s, w in want.items()}
    off = [s for s, w in want.items()
           if abs(w - held.get(s, 0.0)) > min(BAND, BAND_SHARE * w)]
    after = stuck + sum(want[s] if s in off else held.get(s, 0.0) for s in want)
    if after > max_total + BAND:
        off = [s for s, w in want.items() if w != held.get(s, 0.0)]
    for s in off:
        price = bars[s].o
        qty = want[s] * equity / price - book.units.get(s, 0.0)
        book.fill(s, qty, price, fee, slip, equity)
        if want[s] == 0:
            book.units[s] = 0.0        # no rounding dust left behind


def _hold(series, step, start, shares, fee, slip):
    """Buy each coin once, at its first open in the window, and keep it."""
    book = _Ledger()
    for t, bars, _ in _walk(series, step, start):
        if not book.equity:
            book.equity.append((t, 1.0))
        for s, c in bars.items():
            book.mark[s] = c.o
        for s, c in bars.items():
            if s in shares and s not in book.units:
                equity = book.value()
                book.fill(s, shares[s] / (c.o * (1 + slip) * (1 + fee)), c.o, fee, slip, equity)
        book.close(t + step, bars)
    return book


# ---------------------------------------------------------------- measures

def sharpe_ratio(equity, step):
    returns = [b[1] / a[1] - 1 for a, b in zip(equity, equity[1:])]
    if len(returns) < 2:
        return 0.0
    mean = math.fsum(returns) / len(returns)
    sd = math.sqrt(math.fsum((r - mean) ** 2 for r in returns) / (len(returns) - 1))
    return mean / sd * math.sqrt(YEAR / step) if sd > 1e-12 else 0.0


def _result(book, name, step, held, **extra):
    equity = book.equity
    peak = worst = 0.0
    for _, v in equity:
        peak = max(peak, v)
        worst = max(worst, 1 - v / peak)
    years, base = {}, equity[0][1]
    for t, v in equity[1:]:            # a point is a bar's close: 1 Jan 00:00 ends December
        years[datetime.fromtimestamp(t - 1, timezone.utc).year] = v
    by_year = {}
    for year, v in years.items():
        by_year[year], base = v / base - 1, v
    final, span = equity[-1][1], (equity[-1][0] - equity[0][0]) / YEAR
    try:
        cagr = final ** (1 / span) - 1
    except OverflowError:              # a very short window
        cagr = math.inf
    return Result(name=name, total_return=final - 1, cagr=cagr,
                  sharpe=sharpe_ratio(equity, step), max_drawdown=worst,
                  turnover=book.traded / span, trades=book.trades, fees=book.fees,
                  exposure=book.exposure / (len(equity) - 1), equity=equity,
                  buy_hold_return=held, by_year=by_year, slippage=book.slippage,
                  missing_bars=book.missing, **extra)


def _costs(fee_bps, slip_bps):
    if not (0 <= fee_bps < 10_000 and 0 <= slip_bps < 10_000):
        raise ValueError("costs must be 0 or more")
    return fee_bps / 10_000, slip_bps / 10_000


def _equal(series, start):
    live = [s for s, bars in series.items() if bars[-1].t >= start]
    return {s: 1 / len(live) for s in live}


def evaluate(factory, data, start, end, fee_bps=25, slip_bps=5, refit_days=None,
             holdout_reason=None):
    """Run one strategy over start <= t < end. Bars before start are warm-up and training.
    refit_days=None uses the strategy's own refit_days if it has one, else fits once."""
    start, end = epoch(start), epoch(end)
    fee, slip = _costs(fee_bps, slip_bps)
    _unlock(end, factory, holdout_reason, use="evaluate", start=start,
            fee_bps=fee_bps, slip_bps=slip_bps)
    strategy = factory()
    series = _prepare(data, strategy.interval, end)
    step = STEPS[strategy.interval]
    book = _simulate(series, step, start, _Runner(strategy, refit_days), fee, slip)
    held = _hold(series, step, start, _equal(series, start), fee, slip).equity[-1][1] - 1
    return _result(book, strategy.name, step, held, source=getattr(strategy, "source", ""),
                   interval=strategy.interval, start=start, end=end,
                   refit_days=_schedule(strategy, refit_days),
                   fee_bps=fee_bps, slip_bps=slip_bps)


def _baselines(data, interval, start, end, fee_bps, slip_bps):
    fee, slip = _costs(fee_bps, slip_bps)
    series, step = _prepare(data, interval, end), STEPS[interval]
    shares = _equal(series, start)
    books = {"cash": {}, "buy and hold": shares}
    if "BTCUSDT" in shares:
        books["BTC-only buy and hold"] = {"BTCUSDT": 1.0}
    books = {n: _hold(series, step, start, w, fee, slip) for n, w in books.items()}
    held = books["buy and hold"].equity[-1][1] - 1
    return [_result(b, n, step, held, kind="baseline", interval=interval, start=start,
                    end=end, fee_bps=fee_bps, slip_bps=slip_bps) for n, b in books.items()]


def matched_buy_hold(result, data):
    """The gate's yardstick: an equal-weight buy-and-hold basket kept at the model's own
    average exposure, rest in cash, over the same window, engine, band and costs.
    Coins inside the basket drift; a coin that starts later joins at the average holding.
    Takes the window from a Result that evaluate() already allowed, so it logs nothing."""
    series, step = _prepare(data, result.interval, result.end), STEPS[result.interval]
    basket = {}

    def decide(shown, now):
        last = {s: bars[-1].c for s, bars in shown.items() if bars}
        if not last:
            return None
        values = {s: q * last[s] for s, q in basket.items()}
        entry = sum(values.values()) / len(values) if values else 1.0
        for s in last.keys() - basket.keys():
            basket[s], values[s] = entry / last[s], entry
        total = sum(values.values())
        return {s: result.exposure * v / total for s, v in values.items()}

    book = _simulate(series, step, result.start, decide,
                     *_costs(result.fee_bps, result.slip_bps), max_total=0.95)
    return _result(book, f"buy and hold at {result.exposure:.0%}", step, result.buy_hold_return,
                   kind="baseline", interval=result.interval, start=result.start, end=result.end,
                   fee_bps=result.fee_bps, slip_bps=result.slip_bps)


# ---------------------------------------------------------------- deflated Sharpe ratio

def expected_max_sharpe(trials, sharpe_variance):
    """Best Sharpe expected from `trials` skill-less tries whose Sharpes have this variance:
    SR0 = sqrt(V) * ((1 - g) * Z(1 - 1/N) + g * Z(1 - 1/(N*e))),  g = 0.5772..., Z = inverse
    normal CDF. Zero for one trial."""
    if trials <= 1:
        return 0.0
    z, g = NormalDist().inv_cdf, 0.5772156649015329
    return math.sqrt(sharpe_variance) * ((1 - g) * z(1 - 1 / trials)
                                         + g * z(1 - 1 / (trials * math.e)))


def deflated_sharpe(sharpe, observations, skew, kurtosis, trials, sharpe_variance):
    """Bailey and Lopez de Prado (2014), "The Deflated Sharpe Ratio":
        DSR = Phi( (SR - SR0) * sqrt(T - 1) / sqrt(1 - skew*SR + (kurt - 1)/4 * SR^2) )
    SR, SR0 and the variance are per observation, not annualised; kurtosis is 3 for a normal.
    The result is the probability that the true Sharpe is above zero after allowing for the
    best-of-N choice, short samples, skew and fat tails."""
    if observations < 2:
        return 0.0
    spread = 1 - skew * sharpe + (kurtosis - 1) / 4 * sharpe ** 2
    gap = (sharpe - expected_max_sharpe(trials, sharpe_variance)) * math.sqrt(observations - 1)
    return NormalDist().cdf(gap / math.sqrt(max(spread, 1e-12)))


def daily_moments(equity):
    """(Sharpe per day, days, skew, kurtosis). Daily, so 4h and 1d models are comparable."""
    marks = [v for t, v in equity if t % DAY == 0]
    r = [b / a - 1 for a, b in zip(marks, marks[1:])]
    if len(r) < 2:
        return 0.0, len(r), 0.0, 3.0
    mean = math.fsum(r) / len(r)
    m2, m3, m4 = (math.fsum((x - mean) ** k for x in r) / len(r) for k in (2, 3, 4))
    if m2 < 1e-24:
        return 0.0, len(r), 0.0, 3.0
    return mean / math.sqrt(m2), len(r), m3 / m2 ** 1.5, m4 / m2 ** 2


def deflate(results, trials=None):
    """Set deflated_sharpe on each model result. `trials` should count every variant ever
    tried, not just the ones shown; it is never taken as less than the number shown.
    V is the variance of the shown Sharpes, but at least 1/(T-1), what pure chance gives:
    a handful of models can land close together by luck and hide the selection effect."""
    models = [r for r in results if r.kind == "model"]
    trials = max(trials or 0, len(models))
    moments = [daily_moments(r.equity) for r in models]
    across = variance([m[0] for m in moments]) if len(moments) > 1 else 0.0
    for r, (sr, days, skew, kurt) in zip(models, moments):
        r.trials = trials
        r.deflated_sharpe = 0.0 if days < 2 or sr == 0 else deflated_sharpe(
            sr, days, skew, kurt, trials, max(across, 1 / (days - 1)))
    return results


def compare(factories, data, start, end, fee_bps=25, slip_bps=5, refit_days=None,
            trials=None, holdout_reason=None):
    """Models in the order given, each with deflated_sharpe, then the three baselines.
    `factories` is a list, or a dict such as REGISTRY."""
    factories = list(factories.values() if isinstance(factories, dict) else factories)
    results = [evaluate(f, data, start, end, fee_bps, slip_bps, refit_days, holdout_reason)
               for f in factories]
    if not results:
        return results
    results += _baselines(data, results[0].interval, epoch(start), epoch(end), fee_bps, slip_bps)
    return deflate(results, _trial_count(factories, trials))


def _trial_count(factories, trials):
    """At least the number shown and, for the lab's own models, everything they tried."""
    models = sys.modules.get("lab.models")
    ours = any(type(f()).__module__.startswith("lab.models") for f in factories)
    return max(trials or 0, len(factories), getattr(models, "TRIALS", 0) if ours else 0)


# ---------------------------------------------------------------- lookahead check

@dataclass
class LookaheadReport:
    ok: bool                 # removing later bars never changed a target
    pure: bool               # a fresh copy gives the target the run gave (no state, no chance)
    checked: int
    problems: list


@contextmanager
def _without_later_bars(data, interval, now):
    """Cut the caller's own lists at `now`, so a strategy holding on to them loses the future."""
    nested = data and all(k in STEPS for k in data)
    saved = [(bars, bars[:], STEPS[name]) for name, coins in
             (data.items() if nested else [(interval, data)]) for bars in coins.values()]
    try:
        for bars, _, step in saved:
            del bars[bisect_right(bars, now - step, key=lambda c: c.t):]
        yield
    finally:
        for bars, whole, _ in saved:
            bars[:] = whole


def check_lookahead(factory, data, start, end, refit_days=None, cuts=24, holdout_reason=None):
    """Ask fresh copies of the strategy for the same decision with and without later bars.

    Half the decisions checked are spread over the window and half are ones where the target
    changed, since that is where a peek shows. Later bars are removed from the lists in `data`
    itself for the moment of the call and then put back, which catches a strategy that kept a
    reference to them. A strategy holding its own separate copy of the future cannot be caught
    this way; only reading its code can do that. Do not share `data` with another thread."""
    start, end = epoch(start), epoch(end)
    _unlock(end, factory, holdout_reason, use="check_lookahead", start=start)
    strategy = factory()
    series, step, record = _prepare(data, strategy.interval, end), STEPS[strategy.interval], {}
    if not all(isinstance(bars, list) for bars in _coins(data, strategy.interval).values()):
        raise TypeError("bars must be lists, so that later ones can be removed")
    runner = _Runner(strategy, refit_days, record)
    _simulate(series, step, start, runner, 0.0, 0.0)

    times = sorted(record)
    changed = [b for a, b in zip(times, times[1:]) if record[a][0] != record[b][0]]
    chosen = sorted(set(_spread(times, cuts - cuts // 2)) | set(_spread(changed, cuts // 2)))

    def history(now):
        out = {s: bars[:bisect_right(bars, now - step, key=lambda c: c.t)]
               for s, bars in series.items()}
        return {s: bars for s, bars in out.items() if len(bars) >= runner.min_bars}

    def probe(now):
        fresh = factory()
        with _pure():
            fresh.fit(history(record[now][1]))
        return _ask(fresh, history(now))

    ok = pure = True
    problems = []
    for now in chosen:
        when = datetime.fromtimestamp(now, timezone.utc).isoformat()
        whole = probe(now)
        if not _same(whole, record[now][0]):
            pure = False
            problems.append(f"{when}: a fresh copy gives {whole}, the run gave {record[now][0]}")
        try:
            with _without_later_bars(data, strategy.interval, now):
                cut = probe(now)
        except Exception as e:
            ok = False
            problems.append(f"{when}: fails without later bars: {type(e).__name__}: {e}")
            continue
        if not _same(whole, cut):
            ok = False
            cause = "the target changes" if _same(whole, probe(now)) else "the target is random"
            problems.append(f"{when}: {cause}: {whole} became {cut} without later bars")
    if not chosen:
        ok = False
        problems.append("no decisions to check")
    return LookaheadReport(ok, pure, len(chosen), problems)


def _spread(items, n):
    if len(items) <= n:
        return items
    return [items[i * (len(items) - 1) // max(1, n - 1)] for i in range(n)]


def _same(a, b):
    return all(abs(a.get(s, 0.0) - b.get(s, 0.0)) <= EPS for s in a.keys() | b.keys())


# ---------------------------------------------------------------- command line

def _table(rows):
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    return "\n".join("  ".join(c.ljust(w) if i == 0 else c.rjust(w)
                               for i, (c, w) in enumerate(zip(r, widths))) for r in rows)


def main(argv=None):
    from lab import data as prices
    from lab import models
    REGISTRY = models.REGISTRY
    p = argparse.ArgumentParser(prog="python -m lab.validate",
                                description="Development-period table. The holdout stays locked.")
    p.add_argument("model", nargs="*", help="names from lab.models.REGISTRY (default: all)")
    p.add_argument("--start", default="2021-01-01")
    p.add_argument("--end", default="2025-01-01", help="exclusive")
    p.add_argument("--warmup-days", type=int, default=365,
                   help="bars before --start for indicators and the first fit")
    p.add_argument("--refit-days", type=float,
                   help="default: each model's own refit_days, else one fit")
    p.add_argument("--trials", type=int, default=0,
                   help="every variant ever tried, including discarded ones")
    p.add_argument("--checks", action="store_true", help="add the doubled-cost and lookahead checks")
    args = p.parse_args(argv)
    unknown = [m for m in args.model if m not in REGISTRY]
    if unknown:
        p.error(f"unknown model {', '.join(unknown)}; have {', '.join(REGISTRY) or 'none'}")
    if epoch(args.end) > HOLDOUT_START:
        p.error("--end is in the locked test period")
    names = args.model or list(REGISTRY)
    if not names:
        p.error("lab.models.REGISTRY is empty")

    bars = {}
    for interval in {REGISTRY[n]().interval for n in names}:
        first = epoch(args.start) - args.warmup_days * DAY
        bars[interval] = {s: prices.load(s, interval, first, epoch(args.end)) for s in COINS}

    results, failed, extra = [], [], {}
    for name in names:
        began = time.perf_counter()
        try:
            r = evaluate(REGISTRY[name], bars, args.start, args.end, refit_days=args.refit_days)
            matched = matched_buy_hold(r, bars)
            checks = []
            if args.checks:
                dear = evaluate(REGISTRY[name], bars, args.start, args.end, 2 * r.fee_bps,
                                2 * r.slip_bps, args.refit_days)
                seen = check_lookahead(REGISTRY[name], bars, args.start, args.end, args.refit_days)
                checks = [f"{dear.total_return:.1%}",
                          "FAIL" if not seen.ok else "ok" if seen.pure else "ok, has state"]
                failed += [f"{name}: {x}" for x in seen.problems[:3]]
        except Exception as e:         # one broken model must not hide the others
            failed.append(f"{name}: {type(e).__name__}: {e}")
            continue
        results.append(replace(r, name=name))
        extra[name] = [f"{matched.sharpe:.2f}", f"{time.perf_counter() - began:.1f}s"] + checks

    # Asking for one model does not undo having tried the rest.
    trials = max(args.trials, len(REGISTRY), getattr(models, "TRIALS", 0))
    deflate(results, trials)
    interval = results[0].interval if results else next(iter(bars))
    results += _baselines(bars, interval, epoch(args.start), epoch(args.end), 25, 5)
    years = sorted({y for r in results for y in r.by_year})
    rows = [["", "return", "CAGR", "Sharpe", "max DD", "exposure", "turnover/yr", "trades",
             "costs", "DSR", *map(str, years), "matched Sharpe", "time",
             *(["2x costs", "lookahead"] if args.checks else [])]]
    for r in results:
        rows.append([r.name, f"{r.total_return:.1%}", f"{r.cagr:.1%}", f"{r.sharpe:.2f}",
                     f"{r.max_drawdown:.1%}", f"{r.exposure:.0%}", f"{r.turnover:.1f}",
                     str(r.trades), f"{r.fees + r.slippage:.3f}",
                     "" if r.deflated_sharpe is None else f"{r.deflated_sharpe:.2f}",
                     *(f"{r.by_year[y]:.0%}" if y in r.by_year else "" for y in years),
                     *extra.get(r.name, [""] * (len(rows[0]) - 10 - len(years)))])
    print(f"Development period {args.start} to {args.end} (end excluded). Simulated money. "
          f"25 bps fee + 5 bps slippage, {trials} trials counted.")
    print(_table(rows))
    print("costs: fees and slippage as a share of starting equity. DSR: deflated Sharpe "
          "probability, gate 0.90.\nmatched Sharpe: equal-weight buy and hold at the model's "
          "average exposure.")
    missing = max((r.missing_bars for r in results), default=0)
    if missing:
        print(f"{missing} coin-bars are missing in the window.")
    for line in failed:
        print("PROBLEM", line)
    return 1 if failed else 0


if __name__ == "__main__":
    # `-m` runs this file as __main__; use the importable copy so exceptions and the
    # audit hook exist once.
    from lab.validate import main as run
    sys.exit(run())
