"""Simulated (paper) broker with risk limits. There is no real order path here.

Money and quantities are fixed-point Decimals with 8 places, so every cash movement
adds up exactly and pnl == realized + unrealized. Floats appear only at the edges.
"""
import functools
import math
import threading
import time
from collections import deque
from dataclasses import asdict, dataclass, fields, replace
from datetime import datetime, timezone
from decimal import ROUND_DOWN, Context, Decimal, localcontext

UNIT = Decimal("0.00000001")    # smallest step of money and quantity
ZERO, ONE, BPS = Decimal(0), Decimal(1), Decimal(10_000)
DUST_USD = ONE                  # a sale leaving less than this closes the position
MIN_CHANGE = Decimal("0.02")    # rebalance ignores smaller moves, as a share of equity
MAX_ORDERS, MAX_CURVE = 100, 2000
_CTX = Context(prec=60)


@dataclass
class RiskLimits:
    max_position_pct: float = 0.25
    max_gross_pct: float = 0.80
    max_daily_loss_pct: float = 0.03
    max_drawdown_pct: float = 0.10
    max_quote_age_s: float = 10
    min_order_usd: float = 25
    fee_bps: float = 10
    slippage_bps: float = 2


@dataclass
class _Position:
    qty: Decimal
    cost: Decimal   # what was paid for qty, entry fees included
    mark: Decimal   # last good mid price

    @property
    def value(self):
        return _round(self.qty * self.mark)


def _dec(x):
    return Decimal(repr(float(x)))


def _round(x):
    return x.quantize(UNIT)


def _number(x):
    """x as a finite float, or None."""
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        return None
    try:
        x = float(x)
    except OverflowError:
        return None
    return x if math.isfinite(x) else None


def _locked(fn):
    @functools.wraps(fn)
    def wrapper(self, *args, **kwargs):
        with self._lock, localcontext(_CTX):
            return fn(self, *args, **kwargs)
    return wrapper


class PaperBroker:
    def __init__(self, cash=100_000, limits=None, clock=time.time):
        start = _number(cash)
        if start is None or not 0 < start <= 1e12:
            raise ValueError("cash must be a positive number")
        limits = replace(limits) if limits else RiskLimits()
        for f in fields(limits):
            v = _number(getattr(limits, f.name))
            if v is None or v < 0 or (f.name.endswith("_bps") and v >= 10_000):
                raise ValueError(f"invalid limit {f.name}")
        self.limits = limits
        self._clock = clock
        self._lock = threading.RLock()
        self._next_id = 1
        with localcontext(_CTX):
            self._start = _round(_dec(start))
        self.reset()

    # ---- account state -------------------------------------------------

    @_locked
    def reset(self):
        now = float(self._clock())
        self._cash = self._start
        self._realized = self._fees = ZERO
        self._positions = {}
        self._orders = deque(maxlen=MAX_ORDERS)
        self._curve = [[now, float(self._start)]]
        self._peak = self._day_start = self._start
        self._day = self._utc_day(now)
        self._halted, self._halt_reason = False, None

    @_locked
    def halt(self, reason):
        """Block buying. The first reason is kept if already halted."""
        if not self._halted:
            self._halted, self._halt_reason = True, str(reason)

    @_locked
    def resume(self):
        self._halted, self._halt_reason = False, None
        self._peak = self._day_start = self._equity()
        self._day = self._utc_day(self._clock())

    @_locked
    def mark(self, quotes):
        now = float(self._clock())
        self._observe(quotes, now)
        equity = self._equity()
        self._peak = max(self._peak, equity)
        breach = self._breach()
        if breach:
            self.halt(breach)
        if now > self._curve[-1][0]:
            self._curve.append([now, float(equity)])
            if len(self._curve) > MAX_CURVE:
                # Thin older points so the curve still spans the whole session.
                del self._curve[1:-1:2]
        else:
            self._curve[-1][1] = float(equity)

    @staticmethod
    def _utc_day(ts):
        return datetime.fromtimestamp(ts, timezone.utc).toordinal()

    def _gross(self):
        return sum((p.value for p in self._positions.values()), ZERO)

    def _equity(self):
        return self._cash + self._gross()

    def _observe(self, quotes, now):
        """Roll the UTC day, then move marks of held symbols that have a good quote."""
        day = self._utc_day(now)
        if day > self._day:
            # Last equity before the new day, so a gap over midnight still counts.
            self._day, self._day_start = day, self._equity()
        for symbol, pos in self._positions.items():
            book, _ = self._check_quote(symbol, quotes.get(symbol), now)
            if book:
                pos.mark = (book[0] + book[1]) / 2

    def _breach(self):
        """Why a loss limit is hit right now, or None."""
        equity = self._equity()
        for base, limit, name in (
            (self._day_start, self.limits.max_daily_loss_pct, "Daily loss"),
            (self._peak, self.limits.max_drawdown_pct, "Drawdown"),
        ):
            loss = ONE - equity / base if base > 0 else ZERO
            if loss > 0 and loss >= _dec(limit):
                since = "since the start of the UTC day" if name == "Daily loss" else "from the peak"
                return f"{name} limit hit: down {loss:.2%} {since} (limit {_dec(limit):.2%})"
        return None

    def _check_quote(self, symbol, quote, now):
        """((bid, ask), None) for a usable quote, else (None, why not)."""
        if quote is None:
            return None, "No quote"
        if getattr(quote, "symbol", None) != symbol:
            return None, "Quote is for another symbol"
        bid, ask, ts = (_number(getattr(quote, k, None)) for k in ("bid", "ask", "ts"))
        if bid is None or ask is None or not (1e-8 <= bid <= 1e12 and 1e-8 <= ask <= 1e12):
            return None, "Invalid quote price"
        if bid > ask:
            return None, "Crossed quote (bid above ask)"
        # A timestamp far in the future is as untrustworthy as an old one.
        if ts is None or abs(now - ts) > self.limits.max_quote_age_s:
            return None, "Stale quote"
        return (_dec(bid), _dec(ask)), None

    # ---- orders --------------------------------------------------------

    @_locked
    def order(self, symbol, side, usd, reason, quote):
        """Trade about `usd` of notional; the fee comes on top."""
        return self._execute(symbol, side, usd, reason, quote)

    def _execute(self, symbol, side, usd, reason, quote, sell_all=False):
        now = float(self._clock())
        amount = _number(usd)

        def record(status, note="", qty=ZERO, price=ZERO, notional=None, fee=ZERO, pnl=None):
            order = {
                "id": self._next_id, "ts": now, "symbol": str(symbol), "side": str(side),
                "qty": float(qty), "price": float(price),
                "usd": (amount or 0.0) if notional is None else float(notional),
                "fee": float(fee), "pnl": None if pnl is None else float(pnl),
                "status": status, "reason": str(reason or ""), "note": note,
            }
            self._next_id += 1
            self._orders.appendleft(order)
            return dict(order)

        def reject(note):
            return record("REJECTED", note)

        if side not in ("BUY", "SELL"):
            return reject("Side must be BUY or SELL")
        if not isinstance(symbol, str) or not symbol:
            return reject("Invalid symbol")
        if not sell_all and (amount is None or amount <= 0):
            return reject("Amount must be a positive number")
        if side == "BUY" and self._halted:
            return reject(f"Trading halted: {self._halt_reason}")
        if side == "SELL" and symbol not in self._positions:
            return reject("No position to sell")
        book, problem = self._check_quote(symbol, quote, now)
        if problem:
            return reject(problem)
        self._observe({symbol: quote}, now)

        bid, ask = book
        fee_rate = _dec(self.limits.fee_bps) / BPS
        slip = _dec(self.limits.slippage_bps) / BPS
        pos = self._positions.get(symbol)

        if side == "BUY":
            breach = self._breach()     # mark() does the halting; never buy into it
            if breach:
                return reject(breach)
            price, mid = ask * (1 + slip), (bid + ask) / 2
            room, cap = self._buy_room(symbol, price, mid)
            wanted = _dec(amount)
            note = ""
            if wanted > room:
                wanted, note = room, f"Reduced to fit the {cap}"
            if wanted < _dec(self.limits.min_order_usd):
                small = f"Below the ${self.limits.min_order_usd:g} minimum order"
                return reject(f"{small} after applying the {cap}" if note else small)
            qty = (wanted / price).quantize(UNIT, rounding=ROUND_DOWN)
            notional = _round(qty * price)
            fee = _round(notional * fee_rate)
            if qty <= 0 or notional <= 0:
                return reject("Amount is too small to trade")
            self._cash -= notional + fee
            self._fees += fee
            if pos:
                pos.qty += qty
                pos.cost += notional + fee
            else:
                self._positions[symbol] = _Position(qty, notional + fee, mid)
            return record("FILLED", note, qty, price, notional, fee)

        price, note = bid * (1 - slip), ""
        qty = pos.qty
        if not sell_all:
            wanted = (_dec(amount) / price)
            if wanted < pos.qty:
                qty = wanted.quantize(UNIT, rounding=ROUND_DOWN)
                if qty <= 0:
                    return reject("Amount is too small to trade")
                if (pos.qty - qty) * price < DUST_USD:
                    qty, note = pos.qty, "Closed fully; the remainder was dust"
            elif wanted > pos.qty:
                note = "Reduced to the size held"
        notional = _round(qty * price)
        fee = _round(notional * fee_rate)
        cost = pos.cost if qty == pos.qty else _round(pos.cost * qty / pos.qty)
        pnl = notional - fee - cost
        self._cash += notional - fee
        self._fees += fee
        self._realized += pnl
        if qty == pos.qty:
            del self._positions[symbol]
        else:
            pos.qty -= qty
            pos.cost -= cost
        return record("FILLED", note, qty, price, notional, fee, pnl)

    def _buy_room(self, symbol, price, mid):
        """Largest notional that keeps every limit true AFTER the fill, and what binds."""
        fee_rate = _dec(self.limits.fee_bps) / BPS
        equity, gross = self._equity(), self._gross()
        pos = self._positions.get(symbol)
        held = pos.value if pos else ZERO
        kept = mid / price      # value held per dollar of notional

        def fit(limit, used):
            # Costs shrink equity too: used + kept*n <= limit * (equity - (fee + 1 - kept)*n)
            limit = _dec(limit)
            return (limit * equity - used) / max(ONE, kept + limit * (fee_rate + 1 - kept))

        room, cap = min(
            ((self._cash - 2 * UNIT) / (1 + fee_rate), "available cash"),
            (fit(self.limits.max_position_pct, held), "position limit"),
            (fit(self.limits.max_gross_pct, gross), "total exposure limit"),
        )
        return max(room, ZERO), cap

    @_locked
    def rebalance(self, targets, quotes, reason=None):
        """Move towards target weights. Held symbols missing from targets are left alone."""
        now = float(self._clock())
        self._observe(quotes, now)
        equity = self._equity()
        reason = reason or {}
        min_change = MIN_CHANGE * equity
        done, buys = [], []
        for symbol, target in targets.items():
            why, quote = reason.get(symbol, ""), quotes.get(symbol)
            target = _number(target)
            pos = self._positions.get(symbol)
            if target is None or target < 0:
                # Never trade on a garbage target; amount None is recorded as a rejection.
                done.append(self._execute(symbol, "SELL" if pos else "BUY", None, why, quote))
                continue
            if target == 0:
                if pos:
                    done.append(self._execute(symbol, "SELL", None, why, quote, sell_all=True))
                continue
            goal = min(_dec(target), _dec(self.limits.max_position_pct)) * equity
            change = goal - (pos.value if pos else ZERO)
            if abs(change) < min_change:
                continue
            if change < 0:
                done.append(self._execute(symbol, "SELL", float(-change), why, quote))
            elif change > 0:
                buys.append((symbol, change, why, quote))
        floor = max(min_change, _dec(self.limits.min_order_usd))
        for symbol, change, why, quote in buys:
            book, _ = self._check_quote(symbol, quote, now)
            if book and not self._halted:
                price = book[1] * (1 + _dec(self.limits.slippage_bps) / BPS)
                room, _ = self._buy_room(symbol, price, (book[0] + book[1]) / 2)
                if room < floor:
                    continue    # no useful room; a rejection every cycle would be noise
            done.append(self._execute(symbol, "BUY", float(change), why, quote))
        return done

    @_locked
    def flatten(self, quotes, reason):
        """Sell everything that has a usable quote; the rest is returned as REJECTED."""
        return [self._execute(s, "SELL", None, reason, quotes.get(s), sell_all=True)
                for s in list(self._positions)]

    # ---- saving --------------------------------------------------------

    @_locked
    def dump(self):
        """The whole account, exactly, as plain JSON values."""
        return {
            "start": str(self._start), "cash": str(self._cash), "realized": str(self._realized),
            "fees": str(self._fees), "peak": str(self._peak), "day_start": str(self._day_start),
            "day": self._day, "halted": self._halted, "halt_reason": self._halt_reason,
            "next_id": self._next_id,
            "positions": {s: [str(p.qty), str(p.cost), str(p.mark)]
                          for s, p in self._positions.items()},
            "orders": [dict(o) for o in self._orders], "curve": [list(p) for p in self._curve]}

    @_locked
    def load(self, saved):
        """Replace the account with one from dump(). Raises and changes nothing if it is unsound."""
        def money(x):
            x = Decimal(x)
            if not x.is_finite():
                raise ValueError("an amount is not finite")
            return x

        new = {f"_{k}": money(saved[k])
               for k in ("start", "cash", "realized", "fees", "peak", "day_start")}
        new |= {f"_{k}": saved[k] for k in ("day", "halted", "halt_reason", "next_id")}
        new["_positions"] = {s: _Position(*map(money, p)) for s, p in saved["positions"].items()}
        new["_orders"] = deque((dict(o) for o in saved["orders"]), maxlen=MAX_ORDERS)
        new["_curve"] = [[float(t), float(v)] for t, v in saved["curve"]]
        if (new["_start"] <= 0 or new["_cash"] < 0 or not new["_curve"]
                or type(new["_day"]) is not int or type(new["_next_id"]) is not int
                or type(new["_halted"]) is not bool
                or any(p.qty <= 0 or p.mark <= 0 for p in new["_positions"].values())):
            raise ValueError("the account does not add up")
        vars(self).update(new)

    # ---- reporting -----------------------------------------------------

    @_locked
    def snapshot(self):
        gross = self._gross()
        equity = self._cash + gross
        cost = sum((p.cost for p in self._positions.values()), ZERO)
        realized, unrealized = float(self._realized), float(gross - cost)

        def ratio(a, b):
            return float(a / b) if b > 0 else 0.0

        return {
            "cash": float(self._cash), "equity": float(equity), "start_cash": float(self._start),
            "pnl": realized + unrealized,
            "pnl_pct": ratio(equity - self._start, self._start),
            "realized": realized, "unrealized": unrealized, "fees": float(self._fees),
            "drawdown_pct": max(0.0, ratio(self._peak - equity, self._peak)),
            "day_pnl_pct": ratio(equity - self._day_start, self._day_start),
            "gross_pct": ratio(gross, equity),
            "halted": self._halted, "halt_reason": self._halt_reason,
            "limits": asdict(self.limits),
            "positions": [{
                "symbol": s, "qty": float(p.qty), "avg": float(p.cost / p.qty),
                "mark": float(p.mark), "value": float(p.value),
                "pnl": float(p.value - p.cost), "pnl_pct": ratio(p.value - p.cost, p.cost),
                "weight": ratio(p.value, equity),
            } for s, p in self._positions.items()],
            "orders": [dict(o) for o in self._orders],
            "equity_curve": [list(p) for p in self._curve],
        }
