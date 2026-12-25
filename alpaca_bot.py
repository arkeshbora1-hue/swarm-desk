"""Run the swarm on your own Alpaca PAPER account.

    python alpaca_bot.py             look and decide, send nothing
    python alpaca_bot.py --trade     send simulated orders to the paper account

Keys are read from APCA_API_KEY_ID and APCA_API_SECRET_KEY, or typed in hidden when it
starts. They are never saved or printed. Use a paper account made only for this bot.
"""
from __future__ import annotations

import argparse
import getpass
import http.client
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone

from bot import TIMEFRAMES, Bot, load_state, save_state

PAPER = "https://paper-api.alpaca.markets"      # the only place orders can go; not a setting
DATA = "https://data.alpaca.markets"            # public prices; keys are not sent here
STATE = "alpaca_state.json"


class ApiError(Exception):
    pass


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args):
        return None     # keys must never follow a redirect to another address


_open = urllib.request.build_opener(_NoRedirect).open


class PaperClient:
    """The few calls the bot needs, named as in Retro's library."""
    Error = ApiError

    def __init__(self, key_id, secret):
        self._keys = {"APCA-API-KEY-ID": key_id, "APCA-API-SECRET-KEY": secret}

    def _call(self, method, base, path, params=None, body=None):
        url = base + path + ("?" + urllib.parse.urlencode(params) if params else "")
        headers = {"User-Agent": "swarm-desk/1.0", "Content-Type": "application/json"}
        if base == PAPER:
            headers.update(self._keys)
        data = json.dumps(body).encode() if body is not None else None
        try:
            with _open(urllib.request.Request(url, data, headers, method=method), timeout=15) as r:
                raw = r.read()
                return json.loads(raw) if raw else None
        except urllib.error.HTTPError as e:
            try:
                detail = json.loads(e.read()).get("message", "")
            except (ValueError, AttributeError, OSError):
                detail = ""
            e.close()
            raise ApiError(f"Alpaca answered {e.code} {detail}".strip()) from None
        except (OSError, http.client.HTTPException, ValueError) as e:
            raise ApiError(f"Cannot reach Alpaca ({type(e).__name__})") from None

    def now(self):
        return datetime.now(timezone.utc)

    def get(self, path, **params):
        return self._call("GET", PAPER, path, params)

    def account(self):
        return self.get("/v2/account")

    def positions(self):
        return self.get("/v2/positions")

    def orders(self, status="open"):
        return self.get("/v2/orders", status=status, limit=500)

    def order(self, **fields):
        return self._call("POST", PAPER, "/v2/orders", body=fields)

    def cancel(self, order_id):
        return self._call("DELETE", PAPER, "/v2/orders/" + urllib.parse.quote(order_id, safe=""))

    def bars(self, symbol, timeframe, start, end):
        rows, token = [], None
        while True:
            params = {"symbols": symbol, "timeframe": timeframe, "limit": 10000,
                      "start": start.isoformat(), "end": end.isoformat()}
            if token:
                params["page_token"] = token
            page = self._call("GET", DATA, "/v1beta3/crypto/us/bars", params)
            rows += page.get("bars", {}).get(symbol, [])
            token = page.get("next_page_token")
            if not token:
                return rows

    def latest_quote(self, symbol):
        page = self._call("GET", DATA, "/v1beta3/crypto/us/latest/quotes", {"symbols": symbol})
        return page.get("quotes", {}).get(symbol)


def say(text):
    print(time.strftime("%H:%M:%S"), text, flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trade", action="store_true", help="send orders to the paper account")
    ap.add_argument("--once", action="store_true", help="one pass, then stop")
    ap.add_argument("--minutes", type=int, default=DEFAULT_MINUTES, choices=sorted(TIMEFRAMES))
    ap.add_argument("--clear-halt", action="store_true", help="start again after the 10%% loss halt")
    args = ap.parse_args()
    api = PaperClient(os.environ.get("APCA_API_KEY_ID") or getpass.getpass("Paper key ID (hidden): "),
                      os.environ.get("APCA_API_SECRET_KEY") or getpass.getpass("Paper secret (hidden): "))
    # A dry run keeps its own record, so it can never use up a real signal.
    path = STATE if args.trade else "dry_" + STATE
    state = load_state(path, time.time())
    if args.clear_halt:
        state.update(halted=None, stopped_day=None, peak=0, last_equity=0, day=None)
    bot = Bot(api, args.minutes, args.trade, say)
    say(f"Alpaca paper account, {args.minutes}-minute bars, "
        + ("sending simulated orders." if args.trade else "dry run: nothing is sent."))
    while True:
        try:
            bot.run_pass(state)
        except (ApiError, KeyError, TypeError, ValueError) as e:
            say(f"Pass skipped: {e if isinstance(e, ApiError) else type(e).__name__ + ': ' + str(e)}")
            if args.once:
                raise SystemExit(1)
        finally:
            save_state(path, state)
        if args.once:
            return
        time.sleep(60 - time.time() % 60 + 5)   # just after each minute


DEFAULT_MINUTES = 240      # chosen on 2025 prices, see README

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        say("Stopped. Open paper positions are kept.")
