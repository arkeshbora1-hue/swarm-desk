"""Tests for mcp_server.py. They use a fake desk on a free port, never the real one.

The end-to-end test starts its own `python server.py --port 8795` and is off by default:
set MCP_E2E=1 to run it (it needs internet access for prices).
"""
import json
import os
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import mcp_server as m

ROOT = Path(__file__).parent
CONTROL = {"pause_trading", "start_trading", "set_agent", "place_simulated_order"}
READ = {"get_account", "get_prices", "get_votes", "get_activity", "get_candles"}
NOW = 1_800_000_000.0


def desk_state():
    order = {"id": 1, "ts": NOW, "symbol": "BTCUSDT", "side": "BUY", "qty": 0.1, "price": 50000.123456789,
             "usd": 5000.0, "fee": 5.0, "pnl": None, "status": "FILLED", "reason": "Manual order", "note": ""}
    return {
        "now": NOW, "mode": "PAPER", "running": True, "uptime_s": 5, "next_decision_s": 9,
        "last_decision_ts": NOW - 20,
        "feed": {"connected": True, "last_update": NOW, "error": None, "source": "Binance"},
        "quotes": {s: {"bid": 99.0, "ask": 101.0, "mid": 100.0, "ts": NOW - 1.5, "change_1h": 0.0123}
                   for s in m.SYMBOLS},
        "account": {
            "cash": 95000.0, "equity": 100100.0, "start_cash": 100000.0, "pnl": 100.0, "pnl_pct": 0.001,
            "realized": 0.0, "unrealized": 100.0, "fees": 5.0, "drawdown_pct": 0.02, "day_pnl_pct": 0.001,
            "gross_pct": 0.05, "halted": False, "halt_reason": None, "limits": {"max_position_pct": 0.25},
            "positions": [{"symbol": "BTCUSDT", "qty": 0.1, "avg": 50000.0, "mark": 51000.0, "value": 5100.0,
                           "pnl": 100.0, "pnl_pct": 0.02, "weight": 0.05}],
            "orders": [order] * 100, "equity_curve": [[NOW, 1.0]] * 2000},
        "agents": [{"name": "Trend", "blurb": "Follows trends", "enabled": True}],
        "decisions": {"BTCUSDT": {
            "score": 0.4, "target_weight": 0.2, "action": "BUY", "why": "Enter",
            "votes": [{"agent": "Trend", "score": 0.5, "confidence": 0.8, "why": "Uptrend"}]}},
        "log": [{"ts": NOW, "level": "info", "text": "Swarm started."}] * 100}


class FakeDesk:
    """Serves whatever `state` and `reply` say, and records every request."""

    def __init__(self):
        self.state, self.reply, self.raw = desk_state(), (200, {"ok": True, "message": "Swarm paused."}), None
        self.candles = [[NOW + 60 * i, 100 + i, 102 + i, 99 + i, 101 + i, 5] for i in range(300)]
        self.seen, self.delay, self.drop_posts = [], 0, False
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def send(self, code, data):
                raw = fake.raw if fake.raw is not None else json.dumps(data).encode()
                self.send_response(code)
                self.send_header("Content-Length", str(len(raw)))
                try:
                    self.end_headers()
                    self.wfile.write(raw)
                except ConnectionError:
                    pass        # the client gave up first, as some tests intend

            def do_GET(self):
                time.sleep(fake.delay)
                fake.seen.append(("GET", self.path, dict(self.headers), None))
                self.send(200, {"candles": fake.candles} if "candles" in self.path else fake.state)

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.seen.append(("POST", self.path, dict(self.headers), body))
                if fake.drop_posts:
                    self.close_connection = True
                    return
                self.send(*fake.reply)

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.httpd.server_address[1]
        threading.Thread(target=self.httpd.serve_forever, args=(0.02,), daemon=True).start()

    def posts(self):
        return [body for verb, _, _, body in self.seen if verb == "POST"]

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def request(method, rid=1, version=m.MODERN, **params):
    meta = {m.META + "protocolVersion": version, m.META + "clientCapabilities": {}}
    return {"jsonrpc": "2.0", "id": rid, "method": method, "params": params | {"_meta": meta}}


def call(name, rid=1, /, **arguments):
    return request("tools/call", rid, name=name, arguments=arguments)


class Base(unittest.TestCase):
    def setUp(self):
        self.fake = FakeDesk()
        self.addCleanup(self.fake.close)
        self.server = m.Server(m.Desk(self.fake.port, timeout=2))

    def ok(self, name, /, **arguments):
        result = self.server.handle(call(name, **arguments))["result"]
        self.assertFalse(result["isError"], result)
        return json.loads(result["content"][0]["text"])

    def bad(self, name, /, **arguments):
        result = self.server.handle(call(name, **arguments))["result"]
        self.assertTrue(result["isError"], result)
        return result["content"][0]["text"]

    def code(self, msg):
        return self.server.handle(msg)["error"]["code"]


class ProtocolTest(Base):
    def test_discover(self):
        r = self.server.handle(request("server/discover"))["result"]
        self.assertEqual((r["resultType"], r["supportedVersions"], r["capabilities"]),
                         ("complete", ["2026-07-28"], {"tools": {}}))
        self.assertIn("ttlMs", r)
        self.assertEqual(r["cacheScope"], "public")
        self.assertEqual(r["_meta"][m.META + "serverInfo"]["name"], "swarm-desk")

    def test_unsupported_version_lists_supported(self):
        e = self.server.handle(request("tools/list", version="1900-01-01"))["error"]
        self.assertEqual(e["code"], -32022)
        self.assertEqual(e["data"], {"supported": ["2026-07-28"], "requested": "1900-01-01"})

    def test_missing_meta_is_invalid_params(self):
        for method in ("tools/list", "server/discover", "tools/call"):
            self.assertEqual(self.code({"jsonrpc": "2.0", "id": 1, "method": method}), -32602)
        for key in ("protocolVersion", "clientCapabilities"):
            msg = request("tools/list")
            del msg["params"]["_meta"][m.META + key]
            self.assertEqual(self.code(msg), -32602)
        self.assertEqual(self.code({"jsonrpc": "2.0", "id": 1, "method": "tools/list",
                                    "params": {"_meta": 5}}), -32602)

    def test_older_handshake(self):
        def init(version):
            return self.server.handle({"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {
                "protocolVersion": version, "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}}})
        self.assertEqual(init("2025-06-18")["result"]["protocolVersion"], "2025-06-18")
        r = init("2024-01-01")["result"]
        self.assertEqual(r["protocolVersion"], "2025-11-25")
        self.assertEqual(r["serverInfo"]["name"], "swarm-desk")
        self.assertIsNone(self.server.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}))
        r = self.server.handle({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})["result"]
        self.assertEqual(set(r), {"tools"})
        self.assertEqual(self.server.handle({"jsonrpc": "2.0", "id": 2, "method": "ping"})["result"], {})
        r = self.server.handle({"jsonrpc": "2.0", "id": 3, "method": "tools/call",
                                "params": {"name": "get_account", "_meta": {"progressToken": 1}}})["result"]
        self.assertFalse(r["isError"])
        self.assertNotIn("resultType", r)

    def test_initialize_needs_a_version(self):
        self.assertEqual(self.code({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}), -32602)

    def test_protocol_errors(self):
        self.assertEqual(self.code(request("nope")), -32601)
        self.assertEqual(self.code(request("ping")), -32601)     # removed in 2026-07-28
        self.assertEqual(self.code(call("reset")), -32602)
        self.assertEqual(self.code(request("tools/call", name="get_account", arguments=[1])), -32602)
        self.assertEqual(self.code(request("tools/call")), -32602)
        self.assertEqual(self.code(request("tools/list", cursor="x")), -32602)
        self.assertEqual(self.code({"id": 1, "method": "tools/list"}), -32600)
        for bad in ([], 5, None, {"jsonrpc": "2.0", "id": None, "method": "ping"},
                    {"jsonrpc": "2.0", "id": True, "method": "ping"}):
            reply = self.server.handle(bad)
            self.assertEqual(reply["error"]["code"], -32600)
            self.assertNotIn("id", reply)

    def test_notifications_and_responses_are_never_answered(self):
        for msg in ({"jsonrpc": "2.0", "method": "notifications/whatever"},
                    {"jsonrpc": "2.0", "method": "tools/call", "params": {"name": "pause_trading"}},
                    {"jsonrpc": "2.0", "id": 1, "result": {}}):
            self.assertIsNone(self.server.handle(msg))
        self.assertEqual(self.fake.seen, [])

    def test_subscription_is_acknowledged_with_nothing(self):
        r = self.server.handle(request("subscriptions/listen", 7, notifications={"toolsListChanged": True}))
        self.assertEqual(r["method"], "notifications/subscriptions/acknowledged")
        self.assertEqual(r["params"], {"_meta": {m.META + "subscriptionId": 7}, "notifications": {}})
        self.assertNotIn("id", r)


class ToolListTest(Base):
    def test_tools_hints_and_wording(self):
        r = self.server.handle(request("tools/list"))["result"]
        self.assertEqual(r["resultType"], "complete")
        tools = {t["name"]: t for t in r["tools"]}
        self.assertEqual(set(tools), CONTROL | READ)
        for name, t in tools.items():
            hints = t["annotations"]
            self.assertEqual(hints["readOnlyHint"], name in READ)
            self.assertFalse(hints["openWorldHint"])
            self.assertEqual(t["inputSchema"]["type"], "object")
            self.assertFalse(t["inputSchema"]["additionalProperties"])
            if name in CONTROL:
                self.assertIn("simulated money", t["description"])
        destructive = {n for n in CONTROL if tools[n]["annotations"]["destructiveHint"]}
        self.assertEqual(destructive, CONTROL - {"pause_trading"})
        self.assertFalse(tools["place_simulated_order"]["annotations"]["idempotentHint"])

    def test_only_harmless_actions_are_reachable(self):
        for name, args in (("pause_trading", {}), ("start_trading", {}),
                           ("set_agent", {"name": "Trend", "enabled": False}),
                           ("place_simulated_order", {"symbol": "BTCUSDT", "side": "BUY", "usd": 100})):
            self.ok(name, **args)
        self.assertEqual(self.fake.posts(), [
            {"action": "pause"}, {"action": "start"}, {"action": "agent", "name": "Trend", "enabled": False},
            {"action": "order", "symbol": "BTCUSDT", "side": "BUY", "usd": 100}])


class ReadToolTest(Base):
    def test_account(self):
        a = self.ok("get_account")
        self.assertEqual((a["money"], a["equity"], a["pnl_pct"], a["drawdown_pct"]), ("simulated", 100100, 0.1, 2))
        self.assertEqual(a["positions"][0]["weight_pct"], 5)
        self.assertEqual(a["limits"], {"max_position_pct": 25})
        self.assertNotIn("equity_curve", a)

    def test_prices(self):
        p = self.ok("get_prices")
        self.assertEqual(set(p["prices"]), set(m.SYMBOLS))
        self.assertEqual(p["prices"]["ETHUSDT"]["change_1h_pct"], 1.23)
        self.assertEqual(p["prices"]["ETHUSDT"]["age_s"], 1.5)
        self.assertEqual(list(self.ok("get_prices", symbol="SOLUSDT")["prices"]), ["SOLUSDT"])

    def test_prices_when_feed_is_down(self):
        self.fake.state["quotes"] = {}
        self.fake.state["feed"].update(connected=False, error="timed out")
        p = self.ok("get_prices")
        self.assertIsNone(p["prices"]["BTCUSDT"])
        self.assertIn("warning", p)
        self.assertEqual(p["feed_error"], "timed out")

    def test_votes(self):
        v = self.ok("get_votes")
        self.assertEqual(v["decisions"]["BTCUSDT"]["votes"][0]["why"], "Uptrend")
        self.assertIsNone(v["decisions"]["ETHUSDT"])
        self.assertEqual(v["agents"][0]["name"], "Trend")

    def test_activity_limit(self):
        self.assertEqual(len(self.ok("get_activity")["orders"]), 10)
        a = self.ok("get_activity", limit=3.0)
        self.assertEqual((len(a["orders"]), len(a["log"])), (3, 3))
        self.assertEqual(a["orders"][0]["time"], "2027-01-15T08:00:00Z")

    def test_candles(self):
        c = self.ok("get_candles", symbol="BTCUSDT", limit=2)
        self.assertEqual((c["count"], c["high"], c["low"]), (2, 401, 397))
        self.assertEqual(c["candles"][-1][1:], [399, 401, 398, 400, 5])
        self.assertEqual(self.ok("get_candles", symbol="BTCUSDT")["count"], 30)
        self.fake.candles = []
        self.assertEqual(self.ok("get_candles", symbol="BTCUSDT")["candles"], [])

    def test_results_stay_compact(self):
        for name in READ - {"get_candles"}:
            self.assertLess(len(json.dumps(self.ok(name))), 5000, name)

    def test_desk_text_is_cleaned_and_shortened(self):
        self.fake.state["log"][0] = {"ts": NOW, "level": "info", "text": "a\n\x1b[31mb\u202ec\ud800" + "x" * 5000}
        text = self.ok("get_activity", limit=1)["log"][0]["text"]
        self.assertTrue(text.startswith("a [31mb c x"))
        self.assertEqual(len(text), 300)


class ValidationTest(Base):
    def test_bad_inputs_never_reach_the_desk(self):
        order = {"symbol": "BTCUSDT", "side": "BUY", "usd": 100}
        for change in ({"symbol": "DOGEUSDT"}, {"symbol": "BTCUSDT&x=1"}, {"symbol": 5}, {"side": "buy"},
                       {"usd": 0}, {"usd": -5}, {"usd": "100"}, {"usd": True}, {"usd": 10 ** 400},
                       {"usd": None}, {"real": True}):
            self.bad("place_simulated_order", **(order | change))
        self.assertIn("Missing input: usd", self.bad("place_simulated_order", symbol="BTCUSDT", side="BUY"))
        for args in ({"name": "Trend", "enabled": "false"}, {"name": "", "enabled": True},
                     {"name": "x" * 41, "enabled": True}, {"name": "Trend"}):
            self.bad("set_agent", **args)
        for limit in (0, 51, 1.5, "3", True):
            self.bad("get_activity", limit=limit)
        self.bad("get_candles")
        self.bad("pause_trading", now=True)
        self.assertEqual(self.fake.seen, [])

    def test_order_rate_limit_never_blocks_pause(self):
        for _ in range(20):
            self.ok("start_trading")
        self.assertIn("Too many calls", self.bad("start_trading"))
        self.ok("pause_trading")
        self.ok("get_account")

    def test_rate_limit_window_moves(self):
        now = [0]
        limit = m.RateLimit(1, clock=lambda: now[0])
        limit.take()
        self.assertRaises(m.ToolError, limit.take)
        now[0] = 60
        limit.take()


class DeskFailureTest(Base):
    def test_refusal_is_passed_on(self):
        self.fake.reply = (400, {"ok": False, "message": "Trading is halted. Resume first."})
        self.assertEqual(self.bad("start_trading"), "The desk refused: Trading is halted. Resume first.")

    def test_not_running(self):
        self.server.desk = m.Desk(free_port(), timeout=2)
        for text in (self.bad("get_account"), self.bad("pause_trading")):
            self.assertIn("not running", text)
            self.assertIn("python server.py", text)

    def test_dropped_action_is_reported_as_uncertain(self):
        self.fake.drop_posts = True
        text = self.bad("place_simulated_order", symbol="BTCUSDT", side="BUY", usd=100)
        self.assertIn("may or may not", text)
        self.assertEqual(len(self.fake.posts()), 1)     # never retried by itself

    def test_slow_desk(self):
        self.server.desk = m.Desk(self.fake.port, timeout=0.1)
        self.fake.delay = 0.4
        self.assertIn("no usable answer", self.bad("get_account"))

    def test_refuses_anything_that_is_not_a_paper_desk(self):
        for mode in ("LIVE", None):
            self.fake.state["mode"] = mode
            self.assertIn("paper-trading desk", self.bad("start_trading"))
        self.assertEqual(self.fake.posts(), [])

    def test_garbage_answers(self):
        for raw in (b"<html>", b"[]", b"", b"\xff", b'{"mode": NaN}', b"[" * 100_000):
            self.fake.raw = raw
            self.assertIn("no usable answer", self.bad("get_account"))
        for raw in (b'{"mode":"PAPER"}', b'{"mode":"PAPER","running":true,"account":[]}'):
            self.fake.raw = raw
            self.assertIn("does not understand", self.bad("get_account"))

    def test_request_goes_only_to_loopback_with_plain_headers(self):
        self.ok("pause_trading")
        for _, path, headers, _ in self.fake.seen:
            self.assertIn(path, ("/api/state", "/api/control"))
            self.assertEqual(headers["Host"], f"127.0.0.1:{self.fake.port}")
        self.assertEqual(m.HOST, "127.0.0.1")


class Client:
    """Runs the real program and talks to it over pipes."""

    def __init__(self, port):
        self.p = subprocess.Popen([sys.executable, str(ROOT / "mcp_server.py"), "--port", str(port)],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)

    def send(self, *msgs):
        for msg in msgs:
            self.p.stdin.write(msg if isinstance(msg, bytes) else json.dumps(msg).encode() + b"\n")
        self.p.stdin.flush()

    def read(self):
        return json.loads(self.p.stdout.readline())

    def close(self):
        self.p.kill()
        self.p.wait(10)
        for pipe in (self.p.stdin, self.p.stdout, self.p.stderr):
            try:
                pipe.close()
            except OSError:
                pass

    def finish(self):
        try:
            out, err = self.p.communicate(timeout=10)
        finally:
            self.close()
        return [json.loads(x) for x in out.splitlines()], err


class StdioTest(unittest.TestCase):
    def setUp(self):
        self.fake = FakeDesk()
        self.addCleanup(self.fake.close)
        self.client = Client(self.fake.port)
        self.addCleanup(self.client.close)

    def test_session_framing_and_clean_exit(self):
        self.client.send(b"not json\n", b"\n", b"\xff\xfe\n", b"[" * 200_000 + b"\n", b"x" * 1_500_000 + b"\n",
                         request("server/discover", "a"), {"jsonrpc": "2.0", "method": "notifications/x"},
                         call("get_account", 2), call("get_account", 3)
                         | {"params": {"name": "get_account"}})
        out, err = self.client.finish()
        self.assertEqual([r.get("error", {}).get("code") for r in out],
                         [-32700, -32700, -32700, -32600, None, None, -32602])
        self.assertEqual([r.get("id") for r in out[4:]], ["a", 2, 3])
        self.assertEqual((self.client.p.returncode, err), (0, b""))

    def test_cancelled_order_is_not_sent(self):
        self.fake.delay = 0.5
        order = {"symbol": "BTCUSDT", "side": "BUY", "usd": 100}
        self.client.send(call("get_account", 1), call("place_simulated_order", 2, **order),
                         {"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": 2}},
                         {"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {"requestId": 99}},
                         call("get_prices", 3))
        out, _ = self.client.finish()
        self.assertEqual([r["id"] for r in out], [1, 3])
        self.assertEqual(self.fake.posts(), [])

    def test_bad_port_is_refused(self):
        p = subprocess.run([sys.executable, str(ROOT / "mcp_server.py"), "--port", "0"], capture_output=True)
        self.assertNotEqual(p.returncode, 0)
        self.assertEqual(p.stdout, b"")


@unittest.skipUnless(os.environ.get("MCP_E2E") == "1", "set MCP_E2E=1 to run against a real desk on port 8795")
class EndToEndTest(unittest.TestCase):
    PORT = 8795

    def test_real_desk(self):
        with socket.socket() as s:
            self.assertNotEqual(s.connect_ex(("127.0.0.1", self.PORT)), 0, "port 8795 is already in use")
        saves = tempfile.TemporaryDirectory()
        self.addCleanup(saves.cleanup)      # runs after the desk below has been stopped
        desk = subprocess.Popen([sys.executable, "server.py", "--port", str(self.PORT),
                                 "--data", saves.name], cwd=ROOT)
        try:
            client = Client(self.PORT)
            self.addCleanup(client.close)

            def use(name, /, **args):
                client.send(call(name, **args))
                r = client.read()["result"]
                return r["isError"], r["content"][0]["text"]

            for _ in range(60):
                bad, text = use("get_candles", symbol="BNBUSDT", limit=1)
                if not bad and json.loads(text)["count"]:
                    break
                time.sleep(0.5)
            else:
                self.fail(f"no live data: {text}")
            order = {"symbol": "BTCUSDT", "side": "BUY", "usd": 1000}
            for name, args in (("place_simulated_order", order), ("get_account", {}),
                               ("get_activity", {"limit": 3}), ("get_candles", {"symbol": "ETHUSDT", "limit": 3}),
                               ("set_agent", {"name": "Trend", "enabled": False}), ("start_trading", {}),
                               ("pause_trading", {}), ("get_votes", {"symbol": "BTCUSDT"})):
                bad, text = use(name, **args)
                print(f"\n{name}: {text}")
                self.assertFalse(bad, text)
            bad, text = use("place_simulated_order", **(order | {"usd": 1}))
            print(f"\nrefusal: {text}")
            self.assertTrue(bad)
            self.assertIn("minimum order", text)
            bad, text = use("set_agent", name="Nobody", enabled=True)
            self.assertIn("Unknown agent", text)
            client.finish()
        finally:
            desk.terminate()        # only the process started above
            desk.wait(10)
        with socket.socket() as s:
            self.assertNotEqual(s.connect_ex(("127.0.0.1", self.PORT)), 0, "the test desk is still running")


if __name__ == "__main__":
    unittest.main()
