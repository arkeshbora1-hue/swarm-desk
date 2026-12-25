"""Replay the swarm over recent real 1-minute bars, with costs. Run: python replay.py [days]

Decides on a closed bar and fills at the NEXT bar's open, so it cannot peek ahead.
"""
import json
import sys
import time
import urllib.request

from broker import PaperBroker
from market import Candle, Quote
from server import SYMBOLS
from swarm import Swarm

WINDOW = 300


def history(symbol, days):
    end = int(time.time() // 60 * 60_000)
    start, out = end - int(days * 86_400_000), []
    while start < end:
        url = (f"https://api.binance.com/api/v3/klines?symbol={symbol}&interval=1m"
               f"&limit=1000&startTime={start}&endTime={end - 1}")
        with urllib.request.urlopen(url, timeout=15) as r:
            rows = json.load(r)
        if not rows:
            break
        out += [Candle(k[0] / 1000, *(float(x) for x in k[1:6])) for k in rows]
        start = rows[-1][0] + 60_000
    return out


def replay(data, fees=True):
    maps = {s: {c.t: c for c in cs} for s, cs in data.items()}
    times = sorted(set.intersection(*(set(m) for m in maps.values())))
    now = [times[0]]
    broker = PaperBroker(clock=lambda: now[0])
    # The halt is lifted here on purpose: we want the strategy's full result, not the stop's.
    broker.limits.max_daily_loss_pct = broker.limits.max_drawdown_pct = 9.0
    if not fees:
        broker.limits.fee_bps = broker.limits.slippage_bps = 0
    swarm, worst = Swarm(SYMBOLS), 0.0
    for i in range(WINDOW, len(times)):
        now[0] = times[i]
        quotes = {s: Quote(s, maps[s][times[i]].o, maps[s][times[i]].o, now[0]) for s in SYMBOLS}
        broker.mark(quotes)
        snap = broker.snapshot()
        worst = max(worst, snap["drawdown_pct"])
        bars = {s: [maps[s][t] for t in times[i - WINDOW:i]] for s in SYMBOLS}
        decided = swarm.decide(bars, {p["symbol"]: p["weight"] for p in snap["positions"]})
        acts = {s: d for s, d in decided.items() if d.action != "HOLD"}
        before = broker.snapshot()["fees"]
        filled = broker.rebalance({s: d.target_weight for s, d in acts.items()}, quotes,
                                  {s: d.why for s, d in acts.items()})
        replay.fills += sum(o["status"] == "FILLED" for o in filled)
        assert broker.snapshot()["fees"] >= before
    snap = broker.snapshot()
    hold = sum(maps[s][times[-1]].o / maps[s][times[WINDOW]].o - 1 for s in SYMBOLS) / len(SYMBOLS)
    return snap, worst, hold


if __name__ == "__main__":
    days = float(sys.argv[1]) if len(sys.argv) > 1 else 3
    data = {s: history(s, days) for s in SYMBOLS}
    print(f"{days:g} days, {min(map(len, data.values())):,} bars per coin")
    for label, fees in (("with costs", True), ("no costs", False)):
        replay.fills = 0
        snap, worst, hold = replay(data, fees)
        print(f"{label:11} return {snap['pnl_pct']:+.2%}  max drawdown {worst:.2%}  "
              f"fills {replay.fills}  fees ${snap['fees']:,.0f}")
    print(f"buy & hold  return {hold:+.2%} (equal weight, fully invested, no costs)")
