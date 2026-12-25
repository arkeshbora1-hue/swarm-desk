"""Replay bot.py, unchanged, over real Alpaca prices with Alpaca's costs.

    python backtest.py 2025-01-01 2026-01-01

Decides on closed bars and fills at the next bar's open. 15-minute bars are downloaded
once into data/ and joined into longer ones.
"""
import argparse
import json
import time
from bisect import bisect_right
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

from alpaca_bot import ApiError, PaperClient
from bot import COINS, HISTORY, Bot, key, new_state, when

FEE = 0.0025        # Alpaca's first-tier taker fee, taken from what is received
SLIP = 0.0005       # half the spread plus slippage


def download(coin, start, end):
    path = Path("data") / f"{key(coin)}_{start:%Y%m%d}_{end:%Y%m%d}.json"
    if not path.exists():
        api, rows, a = PaperClient("", ""), [], start
        while a < end:
            b = min(a + timedelta(days=30), end)
            for attempt in range(6):
                try:
                    rows += [[when(r["t"])] + [float(r[k]) for k in "ohlcv"]
                             for r in api.bars(coin, "15Min", a, b - timedelta(seconds=1))]
                    break
                except ApiError:
                    if attempt == 5:
                        raise
                    time.sleep(5 * (attempt + 1))
            a = b
        path.parent.mkdir(exist_ok=True)
        path.write_text(json.dumps(rows))
    return json.loads(path.read_text())


def join(rows, minutes):
    out, size = {}, minutes * 60
    for t, o, h, l, c, v in rows:
        b = out.setdefault(t // size * size, [o, h, l, c, 0.0])
        b[1], b[2], b[3], b[4] = max(b[1], h), min(b[2], l), c, b[4] + v
    return [(t, *b) for t, b in sorted(out.items())]


class SimBroker:
    Error = ApiError

    def __init__(self, data, fee=FEE, slip=SLIP, cash=100_000.0):
        self.fee, self.slip, self.cash, self.ts = fee, slip, cash, 0
        self.rows = data
        self.times = {c: [r[0] for r in rows] for c, rows in data.items()}
        self.json = {c: [{"t": datetime.fromtimestamp(r[0], timezone.utc).isoformat(),
                          **dict(zip("ohlcv", r[1:]))} for r in rows] for c, rows in data.items()}
        self.qty, self.fills, self.fees = {c: 0.0 for c in data}, 0, 0.0

    def price(self, coin):
        i = bisect_right(self.times[coin], self.ts) - 1
        r = self.rows[coin][i]
        return r[1] if r[0] == self.ts else r[4]    # this bar's open, else the last close

    def now(self):
        return datetime.fromtimestamp(self.ts, timezone.utc)

    def equity(self):
        return self.cash + sum(q * self.price(c) for c, q in self.qty.items() if q)

    def account(self):
        return {"equity": str(self.equity()), "cash": str(self.cash)}

    def positions(self):
        return [{"symbol": key(c), "qty": f"{q:.12f}", "market_value": str(q * self.price(c))}
                for c, q in self.qty.items() if q]

    def orders(self, status="open"):
        return []

    def get(self, path):
        return {"tradable": True, "min_trade_increment": "0.000001", "min_order_size": "0.0001"}

    def bars(self, coin, timeframe, start, end):
        i = bisect_right(self.times[coin], self.ts - 1)     # the bar opening now is not visible
        return self.json[coin][max(0, i - HISTORY):i]

    def latest_quote(self, coin):
        p = self.price(coin)
        return {"bp": p, "ap": p, "t": self.now().isoformat()}

    def order(self, symbol, side, qty, **_):
        qty, p = float(qty), self.price(symbol)
        if side == "buy":
            cost = qty * p * (1 + self.slip)
            if cost > self.cash:
                raise ApiError("not enough cash")
            self.cash -= cost
            self.qty[symbol] += qty * (1 - self.fee)
        else:
            cost = qty * p * (1 - self.slip)
            self.cash += cost * (1 - self.fee)
            self.qty[symbol] = 0.0 if abs(self.qty[symbol] - qty) < 1e-9 else self.qty[symbol] - qty
        self.fees += cost * self.fee
        self.fills += 1


def replay(data, minutes, start, end, fee=FEE, slip=SLIP):
    data = {c: join(rows, minutes) for c, rows in data.items()}
    sim = SimBroker(data, fee, slip)
    bot, state, peak, worst = Bot(sim, minutes, log=lambda *_: None), new_state(), 0, 0
    first, halted_on = {}, None
    for ts in range(int(start), int(end), minutes * 60):
        sim.ts = ts
        if not first:
            first = {c: sim.price(c) for c in data}
        bot.run_pass(state)
        if state["halted"] and not halted_on:
            halted_on = f"{sim.now():%Y-%m-%d}"
        e = sim.equity()
        peak = max(peak, e)
        worst = max(worst, 1 - e / peak)
    hold = sum(sim.price(c) / first[c] - 1 for c in data) / len(data)
    return {"minutes": minutes, "return": sim.equity() / 100_000 - 1, "drawdown": worst,
            "fills": sim.fills, "fees": sim.fees, "hold": hold, "halted": halted_on}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("start"), ap.add_argument("end")
    ap.add_argument("--minutes", type=int, default=240)
    ap.add_argument("--no-costs", action="store_true")
    a = ap.parse_args()
    start, end = (datetime.fromisoformat(x).replace(tzinfo=timezone.utc) for x in (a.start, a.end))
    warm = start - timedelta(minutes=a.minutes * HISTORY)
    with ThreadPoolExecutor(3) as pool:
        data = dict(zip(COINS, pool.map(lambda c: download(c, start - timedelta(days=50), end), COINS)))
    assert all(rows[0][0] <= warm.timestamp() + 86400 for rows in data.values()), "history is missing"
    costs = (0, 0) if a.no_costs else (FEE, SLIP)
    r = replay(data, a.minutes, start.timestamp(), end.timestamp(), *costs)
    print(f"{a.start} to {a.end} {a.minutes:>3}-minute bars{' NO COSTS' if a.no_costs else ''}: "
          f"return {r['return']:+.1%}, drawdown {r['drawdown']:.1%}, fills {r['fills']}, "
          f"fees ${r['fees']:,.0f}, buy and hold {r['hold']:+.1%}, halted: {r['halted'] or 'never'}")


if __name__ == "__main__":
    main()
