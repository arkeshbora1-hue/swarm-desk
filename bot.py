"""One trading pass of the swarm, for any broker that speaks Alpaca's data shapes.

`api` is Retro's `retro` library in the contest, alpaca_bot.PaperClient on your own PC,
or backtest.SimBroker in a replay. The rules are the same in all three.
"""
from __future__ import annotations

import json
import os
from collections import namedtuple
from datetime import datetime, timedelta, timezone
from decimal import ROUND_DOWN, Decimal

from swarm import Swarm

Bar = namedtuple("Bar", "t o h l c v")
COINS = ("BTC/USD", "ETH/USD", "SOL/USD")
TIMEFRAMES = {15: "15Min", 60: "1Hour", 240: "4Hour"}
HISTORY = 300               # bars given to the swarm
MAX_POSITION = 0.25         # shares of equity
MAX_GROSS = 0.80
MAX_DAILY_LOSS = 0.03
MAX_DRAWDOWN = 0.10
MAX_SPREAD = 0.005          # do not buy into a wider market than this
MAX_QUOTE_AGE_S = 300
MIN_ORDER_USD = 25


def key(symbol):
    """Alpaca writes a coin as BTC/USD in orders and may write BTCUSD in positions."""
    return symbol.replace("/", "")


def when(text):
    """Epoch seconds from the broker's time text (nanoseconds are cut off)."""
    text = text.replace("Z", "+00:00")
    if "." in text:
        head, tail = text.split(".", 1)
        digits = len(tail) - len(tail.lstrip("0123456789"))
        text = head + "." + tail[:digits][:6].ljust(6, "0") + tail[digits:]
    return datetime.fromisoformat(text).timestamp()


def new_state():
    return {"time": 0, "day": None, "day_start": 0, "last_equity": 0, "peak": 0,
            "halted": None, "stopped_day": None, "bars": {}}


def load_state(path, now, backtest=False):
    try:
        with open(path, encoding="utf-8") as f:
            state = {**new_state(), **json.load(f)}
    except FileNotFoundError:
        return new_state()
    # A backtest may leave a file from other dates; a real account's record is always kept.
    if backtest and not 0 <= now - state["time"] <= 3 * 86400:
        return new_state()
    return state


def save_state(path, state):
    with open(path + ".tmp", "w", encoding="utf-8") as f:
        json.dump(state, f)
    os.replace(path + ".tmp", path)


class Bot:
    def __init__(self, api, minutes=60, trade=True, log=print):
        if minutes not in TIMEFRAMES:
            raise ValueError(f"minutes must be one of {sorted(TIMEFRAMES)}")
        self.api, self.minutes, self.trade, self.log = api, minutes, trade, log
        self.swarm = Swarm(COINS, bar_minutes=minutes)
        self.rules = {}

    def run_pass(self, state):
        """Look once, act at most once per coin. Changes `state`; the caller saves it."""
        api, now = self.api, self.api.now()
        ts = now.timestamp()
        account = api.account()
        if account.get("trading_blocked") or account.get("account_blocked"):
            self.log("The broker has blocked trading on this account.")
            return
        equity = float(account["equity"])
        if not equity > 0:
            raise ValueError("The broker returned no usable account value.")
        self._watch_losses(state, equity, now)
        held = {key(p["symbol"]): p for p in api.positions()}
        waiting = {}
        for o in api.orders(status="open"):
            waiting.setdefault(key(o["symbol"]), []).append(o)

        if state["halted"] or state["stopped_day"] == state["day"]:
            self._sell_all(held, waiting, ts)
            return

        cash = min(float(account[k]) for k in ("cash", "non_marginable_buying_power")
                   if account.get(k) is not None)
        gross = sum(abs(float(p["market_value"])) for p in held.values())
        buys = []
        for coin in COINS:
            k = key(coin)
            if k in waiting:
                continue
            bars = self._bars(coin, now)
            if not bars or bars[-1].t == state["bars"].get(k):
                continue
            if ts - (bars[-1].t + 60 * self.minutes) > 60 * self.minutes:
                self.log(f"{coin}: newest price bar is too old, so no decision.")
                continue
            weight = float(held[k]["market_value"]) / equity if k in held else 0.0
            d = self.swarm.decide({coin: bars}, {coin: weight})[coin]
            self.log(f"{coin}: {d.action} score {d.score:+.2f} holding {weight:.1%}")
            if d.action == "SELL":
                if not self._sell(coin, held[k], ts):
                    continue        # not marked as done, so the next pass tries again
            elif d.action == "BUY":
                buys.append((coin, d.target_weight, bars[-1].t))
            state["bars"][k] = bars[-1].t
        for coin, target, bar in buys:
            usd = min(min(target, MAX_POSITION) * equity, MAX_GROSS * equity - gross, cash * 0.99)
            spent = self._buy(coin, usd, bar, ts)
            gross, cash = gross + spent, cash - spent

    # ---- risk ----
    def _watch_losses(self, state, equity, now):
        day = now.astimezone(timezone.utc).date().isoformat()
        if state["day"] != day:
            state["day"], state["day_start"] = day, state["last_equity"] or equity
        state["peak"] = max(state["peak"], equity)
        state["last_equity"], state["time"] = equity, now.timestamp()
        if not state["halted"] and equity <= state["peak"] * (1 - MAX_DRAWDOWN):
            state["halted"] = f"down {1 - equity / state['peak']:.1%} from the peak"
            self.log(f"HALTED: {state['halted']}. Selling everything; no more buying.")
        elif state["stopped_day"] != day and equity <= state["day_start"] * (1 - MAX_DAILY_LOSS):
            state["stopped_day"] = day
            self.log("Daily loss limit reached. Selling everything until the next UTC day.")

    def _sell_all(self, held, waiting, ts):
        for coin in COINS:
            k = key(coin)
            for o in waiting.get(k, ()):
                if o["side"] == "buy" and self.trade:
                    self._try(lambda: self.api.cancel(o["id"]), f"{coin}: cancel")
            if k in held and not any(o["side"] == "sell" for o in waiting.get(k, ())):
                self._sell(coin, held[k], ts)

    # ---- market ----
    def _bars(self, coin, now):
        """Closed bars only, oldest first."""
        size = 60 * self.minutes
        rows = self.api.bars(coin, TIMEFRAMES[self.minutes],
                             start=now - timedelta(seconds=size * (HISTORY + 1)), end=now)
        bars = [Bar(when(b["t"]), *(float(b[k]) for k in "ohlcv")) for b in rows]
        return [b for b in bars if b.t + size <= now.timestamp()][-HISTORY:]

    def _rule(self, coin):
        if coin not in self.rules:
            a = self.api.get("/v2/assets/" + key(coin))
            step, least = Decimal(str(a["min_trade_increment"])), Decimal(str(a["min_order_size"]))
            if not a.get("tradable") or step <= 0:
                raise ValueError(f"{coin} cannot be traded on this account.")
            self.rules[coin] = step, least
        return self.rules[coin]

    # ---- orders ----
    def _buy(self, coin, usd, bar, ts):
        """Dollars committed, or 0."""
        q = self.api.latest_quote(coin)
        bid, ask = (float(q["bp"]), float(q["ap"])) if q else (0, 0)
        if not 0 < bid <= ask or ask / bid - 1 > MAX_SPREAD or abs(ts - when(q["t"])) > MAX_QUOTE_AGE_S:
            self.log(f"{coin}: no buy, the live quote is missing, old or too wide.")
            return 0.0
        if usd < MIN_ORDER_USD:
            self.log(f"{coin}: no buy, no room under the limits.")
            return 0.0
        step, least = self._rule(coin)
        qty = (Decimal(str(usd)) / Decimal(str(ask)) / step).to_integral_value(ROUND_DOWN) * step
        if qty <= 0 or qty < least:
            self.log(f"{coin}: no buy, below the broker's smallest order.")
            return 0.0
        # The id is fixed per bar, so a restart cannot buy the same signal twice.
        sent = self._send(coin, "buy", qty, f"swarm-{key(coin)}-{self.minutes}-{int(bar)}-buy")
        return float(qty) * ask if sent else 0.0

    def _sell(self, coin, position, ts):
        qty = Decimal(str(position.get("qty_available") or position["qty"]))
        return qty > 0 and self._send(coin, "sell", qty, f"swarm-{key(coin)}-{int(ts // 60)}-sell")

    def _send(self, coin, side, qty, order_id):
        text = f"{coin}: {side} {qty:f}"
        if not self.trade:
            self.log(f"{text} (dry run, not sent)")
            return True
        return self._try(lambda: self.api.order(
            symbol=coin, side=side, qty=f"{qty:f}", type="market", time_in_force="gtc",
            client_order_id=order_id), text)

    def _try(self, call, text):
        try:
            call()
        except self.api.Error as e:
            self.log(f"{text} was not accepted: {e}")
            return False
        self.log(f"{text} sent")
        return True
