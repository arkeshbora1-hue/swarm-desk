"""Swarm Desk: live crypto prices, simulated execution. Run: python server.py"""
from __future__ import annotations

import argparse
import json
import math
import threading
import time
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from broker import PaperBroker
from market import MarketFeed
from swarm import Swarm

SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "BNBUSDT"]
INDEX = Path(__file__).parent / "static" / "index.html"


class BadRequest(Exception):
    pass


class Desk:
    """Joins feed -> swarm -> broker. One lock guards every state change."""

    def __init__(self, feed, broker, swarm, running=False, clock=time.time):
        self.feed, self.broker, self.swarm = feed, broker, swarm
        self.running = running
        self.clock = clock
        self.started = clock()
        self.decisions = {}
        self.last_bar = {}          # symbol -> open time of the last bar decided on
        self.last_decision_ts = None
        self.log = deque(maxlen=100)
        self.lock = threading.RLock()
        self._stop = threading.Event()
        self._feed_was_ok = None
        self.say("info", "Desk opened with simulated money.")

    def say(self, level, text):
        self.log.appendleft({"ts": self.clock(), "level": level, "text": text})

    def _log_orders(self, orders):
        for o in orders:
            coin = o["symbol"].removesuffix("USDT")
            if o["status"] == "FILLED":
                verb = "Bought" if o["side"] == "BUY" else "Sold"
                self.say("trade", f"{verb} ${o['usd']:,.0f} of {coin} at {o['price']:,.2f}")
            else:
                self.say("warn", f"{o['side']} {coin} rejected: {o['note']}")

    # ---- loop ----
    def tick(self):
        with self.lock:
            quotes = self.feed.quotes()
            ok = self.feed.status()["connected"]
            if ok != self._feed_was_ok:
                if ok:
                    self.say("info", "Price feed connected.")
                elif self._feed_was_ok:
                    self.say("warn", "Price feed lost. Trading waits until it returns.")
                self._feed_was_ok = ok
            if not ok:
                return
            was_halted = self.broker.snapshot()["halted"]
            self.broker.mark(quotes)
            snap = self.broker.snapshot()
            if snap["halted"]:
                if not was_halted:
                    self.say("warn", f"Trading halted: {snap['halt_reason']}")
                self.running = False
                if snap["positions"]:   # retried each tick until everything is sold
                    self._log_orders(self.broker.flatten(quotes, "Loss limit reached"))
                return
            self._decide(quotes, snap)

    def _decide(self, quotes, snap):
        now = self.clock()
        candles = {s: self.feed.candles(s) for s in SYMBOLS}
        # Only act on a symbol whose newest closed bar is current and not yet used.
        fresh = [s for s in SYMBOLS if candles[s] and now - candles[s][-1].t < 180]
        new = [s for s in fresh if self.last_bar.get(s) != candles[s][-1].t]
        if not new:
            return
        weights = {p["symbol"]: p["weight"] for p in snap["positions"]}
        decided = self.swarm.decide({s: candles[s] for s in new}, weights)
        self.decisions.update(decided)
        for s in new:
            self.last_bar[s] = candles[s][-1].t
        self.last_decision_ts = now
        if self.running:
            # HOLD means leave the position alone, so it never becomes an order.
            acts = {s: d for s, d in decided.items() if d.action != "HOLD"}
            self._log_orders(self.broker.rebalance(
                {s: d.target_weight for s, d in acts.items()}, quotes,
                {s: d.why for s, d in acts.items()}))

    def run(self):
        while not self._stop.wait(1.0):
            try:
                self.tick()
            except Exception as e:  # keep serving, but never trade on through a fault
                with self.lock:
                    self.running = False
                    self.say("warn", f"Swarm paused after an internal error: {type(e).__name__}: {e}")

    def stop(self):
        self._stop.set()

    # ---- controls ----
    def control(self, body):
        if not isinstance(body, dict):
            raise BadRequest("Expected a JSON object.")
        action = body.get("action")
        with self.lock:
            if action == "start":
                if self.broker.snapshot()["halted"]:
                    raise BadRequest("Trading is halted. Resume first.")
                self.running = True
                self.last_bar.clear()   # act on the current bar rather than waiting
                msg = "Swarm started."
            elif action == "pause":
                self.running = False
                msg = "Swarm paused. Open positions are kept."
            elif action == "flatten":
                self.running = False
                self._log_orders(self.broker.flatten(self.feed.quotes(), "Manual flatten"))
                left = len(self.broker.snapshot()["positions"])
                if left:
                    self.say("warn", f"{left} position(s) could not be sold.")
                    raise BadRequest(f"{left} position(s) could not be sold. Check the price feed.")
                msg = "All positions sold. Swarm paused."
            elif action == "resume":
                if self.broker.snapshot()["positions"] and self.broker.snapshot()["halted"]:
                    raise BadRequest("Positions are still being sold. Try again shortly.")
                self.broker.resume()
                msg = "Halt cleared. Press Start to trade."
            elif action == "reset":
                self.running = False
                self.broker.reset()
                msg = "Account reset to its starting cash. Swarm paused."
            elif action == "agent":
                name, on = body.get("name"), body.get("enabled")
                if name not in self.swarm.enabled or not isinstance(on, bool):
                    raise BadRequest("Unknown agent or missing on/off value.")
                self.swarm.set_enabled(name, on)
                msg = f"{name} agent {'on' if on else 'off'} from the next decision."
            elif action == "order":
                return self._manual(body)
            else:
                raise BadRequest("Unknown action.")
            self.say("info", msg)
            return msg

    def _manual(self, body):
        symbol, side, usd = body.get("symbol"), body.get("side"), body.get("usd")
        if symbol not in SYMBOLS or side not in ("BUY", "SELL"):
            raise BadRequest("Choose a listed coin and BUY or SELL.")
        if isinstance(usd, bool) or not isinstance(usd, (int, float)) or not math.isfinite(usd) or usd <= 0:
            raise BadRequest("Enter an amount above zero.")
        quote = self.feed.quotes().get(symbol)
        if quote is None:
            raise BadRequest("No live price yet.")
        order = self.broker.order(symbol, side, float(usd), "Manual order", quote)
        self._log_orders([order])
        if order["status"] != "FILLED":
            raise BadRequest(f"Rejected: {order['note']}")
        return f"{side} filled: ${order['usd']:,.2f} at {order['price']:,.2f}"

    # ---- view ----
    def state(self):
        with self.lock:
            now = self.clock()
            quotes = {}
            for s, q in self.feed.quotes().items():
                bars = self.feed.candles(s)
                change = q.mid / bars[-60].o - 1 if len(bars) >= 60 else None
                quotes[s] = {"bid": q.bid, "ask": q.ask, "mid": q.mid, "ts": q.ts, "change_1h": change}
            return {
                "now": now, "mode": "PAPER", "running": self.running,
                "uptime_s": now - self.started, "next_decision_s": 60 - now % 60,
                "last_decision_ts": self.last_decision_ts,
                "feed": self.feed.status(), "quotes": quotes,
                "account": self.broker.snapshot(),
                "agents": [{"name": a.name, "blurb": a.blurb, "enabled": self.swarm.enabled[a.name]}
                           for a in self.swarm.agents],
                "decisions": {s: {
                    "score": d.score, "target_weight": d.target_weight, "action": d.action, "why": d.why,
                    "votes": [{"agent": v.agent, "score": v.score, "confidence": v.confidence, "why": v.why}
                              for v in d.votes]} for s, d in self.decisions.items()},
                "log": list(self.log),
            }


def make_handler(desk, port):
    hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
    origins = {f"http://{h}" for h in hosts}

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, data, kind="application/json"):
            raw = data if isinstance(data, bytes) else json.dumps(data, allow_nan=False).encode()
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.end_headers()
            self.wfile.write(raw)

        def _local(self):   # blocks other websites from reaching this server
            origin = self.headers.get("Origin")
            if self.headers.get("Host") in hosts and (origin is None or origin in origins):
                return True
            self._send(403, {"ok": False, "message": "Local access only."})
            return False

        def do_GET(self):
            if not self._local():
                return
            url = urlparse(self.path)
            if url.path == "/":
                self._send(200, INDEX.read_bytes(), "text/html; charset=utf-8")
            elif url.path == "/api/state":
                self._send(200, desk.state())
            elif url.path == "/api/candles":
                s = parse_qs(url.query).get("symbol", [""])[0]
                if s not in SYMBOLS:
                    self._send(400, {"ok": False, "message": "Unknown coin."})
                else:
                    self._send(200, {"symbol": s, "candles": [
                        [c.t, c.o, c.h, c.l, c.c, c.v] for c in desk.feed.candles(s)]})
            else:
                self._send(404, {"ok": False, "message": "Not found."})

        def do_POST(self):
            if not self._local():
                return
            if urlparse(self.path).path != "/api/control":
                return self._send(404, {"ok": False, "message": "Not found."})
            if self.headers.get_content_type() != "application/json":
                return self._send(415, {"ok": False, "message": "JSON only."})
            try:
                n = int(self.headers.get("Content-Length") or 0)
                if not 0 < n <= 10_000:
                    raise BadRequest("Bad request size.")
                message = desk.control(json.loads(self.rfile.read(n)))
                self._send(200, {"ok": True, "message": message})
            except (BadRequest, ValueError) as e:
                self._send(400, {"ok": False, "message": str(e)})

    return Handler


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--port", type=int, default=8787)
    ap.add_argument("--cash", type=float, default=100_000)
    ap.add_argument("--start", action="store_true", help="start the swarm immediately")
    args = ap.parse_args()
    feed = MarketFeed(SYMBOLS)
    desk = Desk(feed, PaperBroker(cash=args.cash), Swarm(SYMBOLS), running=args.start)
    httpd = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(desk, args.port))
    feed.start()
    threading.Thread(target=desk.run, daemon=True).start()
    print(f"Swarm Desk (paper money): http://127.0.0.1:{args.port}", flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        desk.stop()
        feed.stop()
        httpd.server_close()


if __name__ == "__main__":
    main()
