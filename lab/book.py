"""A separate simulated account that trades only models the Risk team has approved.

Simulated money only: every fill comes from broker.PaperBroker, and nothing here can reach an
exchange account. It shares nothing with the one-minute desk and never contacts it.

    python -m lab.book --once      # one step, then print the status as JSON
    python -m lab.book --status    # print the status only: no network, no changes

Timing     step() may be called as often as you like; about once a minute suits it. A decision
           is made once per bar close, within GRACE_S of it, at live quotes. If data or quotes
           are not ready, later steps try again until then. After that the bar is missed and
           nothing trades on it.
Models     Each approved model has an equal share of the capital. A share is not handed to the
           others when its model fails or has not decided yet: it stays in cash.
State      data/lab/book_state.json is the truth. Account and decisions are saved together in
           one atomic write, so a crash can neither repeat a decision nor lose half of one.
"""
import argparse
import ast
import functools
import hashlib
import importlib.util
import inspect
import json
import math
import os
import sys
import threading
import time
from collections import deque
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

import market
from broker import MAX_ORDERS, PaperBroker, RiskLimits, _Position
from lab.validate import COINS, DAY, MAX_COIN, MAX_TOTAL, STEPS, check_targets

ROOT = Path(__file__).resolve().parent
APPROVED = ROOT / "approved.json"
FOLDER = ROOT.parent / "data" / "lab"
HISTORY_START = "2021-01-01"
FEE_BPS, SLIP_BPS = 25, 5
GRACE_S = 30 * 60           # how long after a bar's close its decision may still be made
SLOT = min(STEPS.values())  # every daily close is also a 4h close, so one clock serves both
FORMAT = 1
PACKAGE = "lab.models"


class _Wait(Exception):
    """Something needed for the decision is not there yet; try again on the next step."""


def new_broker(clock=time.time):
    return PaperBroker(limits=RiskLimits(max_position_pct=MAX_COIN, max_gross_pct=MAX_TOTAL,
                                         fee_bps=FEE_BPS, slippage_bps=SLIP_BPS), clock=clock)


def _utc(ts):
    return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%d %H:%M UTC")


# ---------------------------------------------------------------- code hash

def code_hash(name, registry=None):
    """SHA-256 over the source of a registered model and the lab.models modules it imports.

    Read from disk, newlines normalised, imports followed to any depth. lab/models/__init__.py
    counts only if the model imports from it, or is built by a function written there (whose
    settings would otherwise escape the hash). The name of the class is included, and so are the
    plain settings of these modules, their classes and a new instance as they stand in memory, so
    a value changed from another file changes the hash.
    """
    if registry is None:
        from lab.models import REGISTRY as registry
    factory = registry[name]
    if not (inspect.isclass(factory) or inspect.isfunction(factory)):
        raise TypeError(f"{name}: the registry entry must be a class or a plain function")
    queue = {c.__module__ for c in type(factory()).__mro__ if c is not object}
    queue.add(factory.__module__)
    files = {}
    while queue:
        module = queue.pop()
        if module not in files:
            files[module] = _source(module)
            queue |= _model_imports(module, files[module])
    # The class name too, so a registry entry cannot be pointed at a neighbour in the same file.
    digest = hashlib.sha256(type(factory()).__qualname__.encode())
    for module in sorted(files):
        digest.update(f"{module}\0{len(files[module])}\0".encode() + files[module])
        digest.update(repr(_settings(module)).encode())
    digest.update(repr(_plain(vars(factory()))).encode())
    return digest.hexdigest()


def _settings(module):
    """Plain values held by a loaded module and by the classes written in it."""
    space = vars(importlib.import_module(module))
    classes = {k: _plain(vars(c)) for k, c in space.items()
               if inspect.isclass(c) and c.__module__ == module}
    return _plain(space), sorted(classes.items())


def _plain(space):
    """Sorted (name, value) pairs for the values whose repr is the same in every process."""
    def text(x):
        if x is None or isinstance(x, (bool, int, float, str, bytes)):
            return repr(x)
        if isinstance(x, (tuple, list)):
            parts = [text(y) for y in x]
        elif isinstance(x, (set, frozenset)):
            parts = [text(y) for y in x]
            parts = None if None in parts else sorted(parts)
        elif isinstance(x, dict):
            parts = [text(y) for pair in x.items() for y in pair]
        else:
            return None
        return None if parts is None or None in parts else f"{type(x).__name__}({','.join(parts)})"
    found = ((k, text(x)) for k, x in space.items() if not k.startswith("__"))
    return sorted((k, t) for k, t in found if t is not None)


def _source(module):
    loaded = sys.modules.get(module)
    path = loaded.__file__ if loaded else importlib.util.find_spec(module).origin
    return Path(path).read_bytes().replace(b"\r\n", b"\n")


def _model_imports(module, source):
    """The lab.models modules named in any import statement of this source."""
    loaded = sys.modules.get(module)
    package = module if hasattr(loaded, "__path__") else module.rpartition(".")[0]
    found = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            found |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                base = importlib.util.resolve_name("." * node.level + base, package)
            if base != PACKAGE and not base.startswith(PACKAGE + ".") and base != "lab":
                continue
            for a in node.names:        # a submodule, or a name defined in base
                full = f"{base}.{a.name}"
                found.add(full if _is_model_module(full) else base)
    return {m for m in found if _is_model_module(m)}


def _is_model_module(name):
    if name != PACKAGE and not name.startswith(PACKAGE + "."):
        return False
    try:
        return importlib.util.find_spec(name) is not None
    except ModuleNotFoundError:         # a parent that is not a package
        return False


# ---------------------------------------------------------------- saving the account

def _dump_broker(b):
    """Exact copy of a PaperBroker. It has no save method, so this knows its private fields."""
    with b._lock:
        return {
            "start": str(b._start), "cash": str(b._cash), "realized": str(b._realized),
            "fees": str(b._fees), "peak": str(b._peak), "day_start": str(b._day_start),
            "day": b._day, "halted": b._halted, "halt_reason": b._halt_reason,
            "next_id": b._next_id,
            "positions": {s: [str(p.qty), str(p.cost), str(p.mark)]
                          for s, p in b._positions.items()},
            "orders": [dict(o) for o in b._orders], "curve": [list(p) for p in b._curve]}


def _load_broker(b, saved):
    new = {f"_{k}": Decimal(saved[k])
           for k in ("start", "cash", "realized", "fees", "peak", "day_start")}
    new |= {f"_{k}": saved[k] for k in ("day", "halted", "halt_reason", "next_id")}
    new["_positions"] = {s: _Position(*map(Decimal, p)) for s, p in saved["positions"].items()}
    new["_orders"] = deque(saved["orders"], maxlen=MAX_ORDERS)
    new["_curve"] = saved["curve"]
    with b._lock:
        vars(b).update(new)


def _patiently(action):
    """Windows refuses file access for a moment while another process has the file."""
    for attempt in range(20):
        try:
            return action()
        except PermissionError:
            if attempt == 19:
                raise
            time.sleep(0.05)


def _digest(state):
    text = json.dumps(state, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()


@contextmanager
def _exclusive(path):
    """Yield True while this process holds the lock file, or False if another one does."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a+b") as f:
        try:
            if os.name == "nt":
                import msvcrt
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            yield False
            return
        try:
            yield True
        finally:
            if os.name == "nt":
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)


def _blank():
    return {"decided": 0, "models": {}, "last": None, "note": None}


# ---------------------------------------------------------------- the book

class Book:
    """load, registry: as lab.data.load and lab.models.REGISTRY. quotes() -> {coin: Quote}."""

    def __init__(self, broker, load, registry, clock=time.time, *, quotes=None,
                 approved=None, folder=None):
        lim = broker.limits
        if lim.max_position_pct > MAX_COIN or lim.max_gross_pct > MAX_TOTAL:
            raise ValueError("the broker's limits are looser than the lab contract")
        if lim.fee_bps < FEE_BPS or lim.slippage_bps < SLIP_BPS:
            raise ValueError(f"the lab pays {FEE_BPS} bps fees and {SLIP_BPS} bps slippage")
        self.broker, self.load, self.registry, self.clock = broker, load, registry, clock
        self.quotes = quotes or functools.partial(market.fetch_quotes, COINS)
        self.approved = Path(approved or APPROVED)
        self.path = Path(folder or FOLDER) / "book_state.json"
        self._lock = threading.RLock()
        self._raw = None        # the state file as last read or written
        self._live = {}         # name -> (code hash, fitted up to, strategy)
        self._blocked = None    # why this step could not run or be saved
        self._feed = None       # what was wrong with the latest quotes, if anything
        self._state = _blank()
        # The code this process is running. Files edited later are not what would trade.
        self._loaded = {}
        for name in registry:
            try:
                self._loaded[name] = code_hash(name, registry)
            except Exception as e:      # an unusable model must not stop the others
                self._loaded[name] = f"unreadable: {e}"
        self._view = self._build()

    # ---- public --------------------------------------------------------

    def step(self):
        """Do whatever is due now. Returns status()."""
        self._run(self._step)
        return self.status()

    def resume(self):
        """Clear a tripped loss limit. For a person to call, never automatic."""
        def clear():
            self.broker.resume()
            self._note("Resumed by hand after a halt; trades again at the next decision.")
        self._run(clear)
        return self.status()

    def status(self):
        """JSON-friendly picture. Never blocks on a running step, uses the network or writes."""
        busy = not self._lock.acquire(blocking=False)
        if not busy:
            try:
                self._view = self._build()
            finally:
                self._lock.release()
        return {**deepcopy(self._view), "now": float(self.clock()), "busy": busy}

    # ---- state ---------------------------------------------------------

    def _run(self, action):
        with self._lock:
            self._blocked = None
            try:
                with _exclusive(self.path.with_suffix(".lock")) as mine:
                    if not mine:
                        self._blocked = "Another process is running this book; nothing was done here."
                    elif self._restore() is None:
                        action()
                        self._save()
            except OSError as e:
                # Whatever was not saved did not happen: go back to the file.
                self._raw, self._state = None, _blank()
                self.broker.reset()
                self._blocked = (f"Trading stopped: the account could not be saved ({e}). "
                                 "Anything done in this step was undone.")

    def _restore(self):
        """Bring memory in line with the state file. Returns what is wrong with it, or None."""
        fix = f"Repair {self.path}, or move it away and restart to open a new account."
        try:
            raw = _patiently(self.path.read_bytes)
        except FileNotFoundError:
            return f"Trading stopped: the saved account has disappeared. {fix}" if self._raw else None
        except OSError as e:
            return f"Trading stopped: cannot read the saved account ({e}). {fix}"
        if raw == self._raw:
            return None
        try:
            saved = json.loads(raw)
            if saved["format"] != FORMAT or saved["sha256"] != _digest(saved["state"]):
                raise ValueError("contents do not match their checksum or version")
            state = saved["state"]
            account = state.pop("account")
            if state.keys() != _blank().keys():
                raise ValueError("unexpected contents")
            _load_broker(self.broker, account)
        except (ValueError, KeyError, TypeError, AttributeError, ArithmeticError,
                RecursionError) as e:
            return f"Trading stopped: the saved account is damaged ({type(e).__name__}: {e}). {fix}"
        self._state, self._raw = state, raw
        return None

    def _save(self):
        state = {**self._state, "account": _dump_broker(self.broker)}
        raw = json.dumps({"format": FORMAT, "sha256": _digest(state), "state": state},
                         allow_nan=False).encode()
        if raw == self._raw:
            return
        temp = self.path.with_suffix(f".{os.getpid()}.tmp")
        try:
            with open(temp, "wb") as f:
                f.write(raw)
                f.flush()
                os.fsync(f.fileno())
            _patiently(lambda: os.replace(temp, self.path))
        except OSError:
            temp.unlink(missing_ok=True)
            raise
        self._raw = raw

    def _note(self, text):
        old = self._state["note"]
        if not old or old["text"] != text:
            self._state["note"] = {"ts": float(self.clock()), "text": text}

    # ---- approval ------------------------------------------------------

    def _approvals(self):
        """([{name, interval, code_hash, problem}], why nothing may trade or None)."""
        try:
            entries = json.loads(_patiently(self.approved.read_bytes))["approved"]
            if not isinstance(entries, list):
                raise ValueError("'approved' is not a list")
            for e in entries:
                if not {"name", "code_hash", "approved_at", "report"} <= e.keys() or \
                        not isinstance(e["name"], str) or not isinstance(e["code_hash"], str):
                    raise ValueError("an entry is incomplete")
            if len({e["name"] for e in entries}) != len(entries):
                raise ValueError("a model is listed twice")
        except FileNotFoundError:
            return [], f"Nothing trades: there is no approval file ({self.approved.name})."
        except (OSError, ValueError, KeyError, TypeError, AttributeError, RecursionError) as e:
            return [], f"Nothing trades: the approval file is unusable ({type(e).__name__}: {e})."
        if not entries:
            return [], "Nothing trades: Risk has approved no model."
        models = [self._check(e["name"], e["code_hash"]) for e in entries]
        wrong = [f"{m['name']}: {m['problem']}" for m in models if m["problem"]]
        return models, "Nothing trades: " + "; ".join(wrong) + "." if wrong else None

    def _check(self, name, digest):
        interval = problem = None
        if name not in self.registry:
            problem = "approved but not in the model registry"
        else:
            try:
                if code_hash(name, self.registry) != digest:
                    problem = "its code is not the code that was approved"
                elif self._loaded[name] != digest:
                    problem = "its code changed while the book was running; restart the book"
                else:
                    interval = self.registry[name]().interval
                    if interval not in STEPS:
                        problem = f"unknown bar interval {interval!r}"
            except Exception as e:
                problem = f"its code cannot be checked ({type(e).__name__}: {e})"
        return {"name": name, "code_hash": digest, "interval": interval, "problem": problem}

    # ---- one step ------------------------------------------------------

    def _step(self):
        broker = self.broker
        if broker.snapshot()["positions"]:
            self._mark(self._usable_quotes())
        if broker.snapshot()["halted"]:
            return
        models, problem = self._approvals()
        if problem:
            return
        now = self.clock()
        close = now // SLOT * SLOT
        due = [m for m in models if close % STEPS[m["interval"]] == 0]
        if not due or close <= self._state["decided"] or now - close > GRACE_S:
            return
        try:
            self._decide(models, due, close)
        except _Wait as e:
            self._note(f"Could not decide on the bars that closed {_utc(close)}: {e}. "
                       f"Retries until {_utc(close + GRACE_S)}, then the bar is skipped.")

    def _usable_quotes(self):
        self._feed = None
        try:
            quotes, now = self.quotes(), self.clock()
            good = {s: q for s, q in quotes.items() if self.broker._check_quote(s, q, now)[0]}
        except Exception as e:
            self._feed, good = f"Live quotes failed ({type(e).__name__}: {e}).", {}
        blind = [p["symbol"] for p in self.broker.snapshot()["positions"] if p["symbol"] not in good]
        if blind:
            self._feed = (f"{self._feed or ''} No fresh quote for {', '.join(blind)}: held at the "
                          "last price, so loss limits may trip late.").strip()
        return good

    def _mark(self, quotes):
        """Update prices. After a loss limit trips, sell what has a live price. True if halted."""
        self.broker.mark(quotes)
        account = self.broker.snapshot()
        if not account["halted"]:
            return False
        for p in account["positions"]:
            if p["symbol"] in quotes:
                self.broker.rebalance({p["symbol"]: 0}, quotes,
                                      {p["symbol"]: account["halt_reason"]})
        self._note(f"Halted: {account['halt_reason']}. Everything with a live price was sold.")
        return True

    def _decide(self, models, due, close):
        history = {i: self._history(i, close) for i in {m["interval"] for m in due}}
        records = {}
        for m in models:
            old = self._state["models"].get(m["name"])
            if old and old["code_hash"] != m["code_hash"]:
                old = None
            if m in due:
                records[m["name"]] = self._ask(m, old, history[m["interval"]], close)
            elif old:
                records[m["name"]] = old

        # Slow work is done. Prices, and the time, must be from now on.
        quotes = self._usable_quotes()
        stale = [c for c in COINS if c not in quotes]
        if stale:
            raise _Wait(f"no fresh quote for {', '.join(stale)}")
        now = self.clock()
        if now - close > GRACE_S:
            raise _Wait("the model and data work finished too late")
        if self._mark(quotes):
            return

        want = {c: min(MAX_COIN, math.fsum(r["targets"].get(c, 0.0) for r in records.values())
                       / len(models)) for c in COINS}
        total = math.fsum(want.values())
        if total > MAX_TOTAL:
            want = {c: w * MAX_TOTAL / total for c, w in want.items()}
        # A model that missed its latest bar still speaks with an old target. It may keep
        # or shrink a holding, but nothing is bought on it.
        late = [m["name"] for m in models if m not in due and m["name"] in records
                and records[m["name"]]["close"] < close // STEPS[m["interval"]] * STEPS[m["interval"]]]
        if late:
            held = {p["symbol"]: p["weight"] for p in self.broker.snapshot()["positions"]}
            want = {c: min(w, held.get(c, 0.0)) for c, w in want.items()}

        why = {c: self._why(c, records, len(models)) for c in COINS}
        orders = self.broker.rebalance(want, quotes, why)
        self.broker.mark(quotes)
        self._state.update(decided=close, models=records, last={
            "bar_close": close, "ts": float(now), "targets": want, "why": why, "orders": orders,
            "models": [m["name"] for m in due], "sell_only_because_late": late})
        filled = sum(o["status"] == "FILLED" for o in orders)
        text = f"Decided on the bars that closed {_utc(close)}: {filled} orders filled"
        text += f", {len(orders) - filled} rejected." if len(orders) > filled else "."
        if late:
            text += f" No buying, because {', '.join(late)} missed its latest bar."
        self._note(text)

    @staticmethod
    def _why(coin, records, shares):
        asks = [f"{n} {r['targets'][coin]:.1%}" for n, r in records.items()
                if r["targets"].get(coin)]
        return f"{', '.join(asks)}; 1/{shares} of capital each" if asks else "No model wants it"

    def _history(self, interval, close):
        """Every coin's bars up to and including the one that has just closed."""
        step, out = STEPS[interval], {}
        for coin in COINS:
            try:
                bars = [b for b in self.load(coin, interval, HISTORY_START, close)
                        if b.t + step <= close]
            except Exception as e:
                raise _Wait(f"{coin} {interval} bars could not be loaded "
                            f"({type(e).__name__}: {e})") from e
            if not bars or bars[-1].t != close - step:
                raise _Wait(f"the newest {coin} {interval} bar is not published")
            if any(a.t >= b.t for a, b in zip(bars, bars[1:])) or \
                    not all(0 < x < math.inf for b in bars for x in (b.o, b.h, b.l, b.c)):
                raise _Wait(f"{coin} {interval} bars are out of order or have bad prices")
            out[coin] = bars
        return out

    def _ask(self, model, old, history, close):
        """The model's record for this bar. A failure is recorded and counts as all cash."""
        name, digest = model["name"], model["code_hash"]
        record = {"code_hash": digest, "close": close, "targets": {}, "error": None,
                  "fitted": old["fitted"] if old else None, "coins": old["coins"] if old else []}
        try:
            fresh = self.registry[name]()
            need, refit = max(1, fresh.min_bars), getattr(fresh, "refit_days", None)
            ready = {c: b for c, b in history.items() if len(b) >= need}
            if not ready:
                raise ValueError(f"fewer than {need} bars of history")
            fitted, coins = record["fitted"], record["coins"]
            if fitted is None or ready.keys() - set(coins) or \
                    (refit is not None and close - fitted >= refit * DAY):
                fitted, coins = close, sorted(ready)
            if self._live.get(name, ())[:2] != (digest, fitted):
                # After a restart this fits on the same bars as before, not on newer ones.
                step = STEPS[model["interval"]]
                fresh.fit({c: [b for b in history[c] if b.t + step <= fitted] for c in coins})
                self._live[name] = (digest, fitted, fresh)
            record.update(fitted=fitted, coins=coins)
            raw = self._live[name][2].target({c: b[:] for c, b in ready.items()})
            record["targets"] = {c: float(w) for c, w in check_targets(raw, ready).items()}
        except Exception as e:
            record["error"] = f"{type(e).__name__}: {e}"
        return record

    # ---- reporting -----------------------------------------------------

    def _build(self):
        now, fault = float(self.clock()), self._restore()
        models, problem = self._approvals()
        account = None if fault else self.broker.snapshot()
        halted = bool(account and account["halted"])
        records = {} if fault else self._state["models"]
        reasons = [r for r in (self._blocked, fault, problem, self._feed) if r]
        if halted:
            reasons.append(f"Halted: {account['halt_reason']}. No buying until a person resumes it.")
        if account and account["positions"] and problem:
            reasons.append("Holdings are kept, not sold; only a loss limit would sell them.")

        shown = []
        for m in models:
            r = records.get(m["name"])
            if r and r["code_hash"] != m["code_hash"]:
                r = None
            step = STEPS.get(m["interval"])
            latest = now // step * step if step else None
            error = m["problem"] or (r and r["error"])
            if m["problem"]:
                state = "blocked"
            elif error:
                state = "failed"
                reasons.append(f"{m['name']} failed on its last bar, so its share is in cash: {error}")
            elif r and r["close"] == latest:
                state = "decided"
            elif now - latest <= GRACE_S:
                state = "due"
            else:
                state = "missed" if r else "waiting"
                if r:
                    reasons.append(f"{m['name']} missed the bar that closed {_utc(latest)}; "
                                   "it is not traded late.")
            shown.append({
                "name": m["name"], "interval": m["interval"], "code_hash": m["code_hash"],
                "state": state, "error": error, "share": 1 / len(models),
                "targets": dict(r["targets"]) if r else {},
                "last_bar_close": r["close"] if r else None,
                "fitted_up_to": r["fitted"] if r else None,
                "next_decision": None if problem else latest + step})
        note, last = (None, None) if fault else (self._state["note"], self._state["last"])
        if note:
            reasons.append(note["text"])
        trading = not (fault or problem or halted or self._blocked)
        return {
            "mode": "PAPER", "now": now, "busy": False, "trading": trading,
            "state": "stopped" if fault or self._blocked else "halted" if halted
                     else "unapproved" if problem else "trading",
            "reasons": reasons, "note": note, "models": shown,
            "last_decision": last["ts"] if last else None, "last": last,
            "next_decision": min(m["next_decision"] for m in shown) if trading else None,
            "targets": dict(last["targets"]) if last else {}, "account": account}


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m lab.book", description="Simulated money only.")
    which = p.add_mutually_exclusive_group(required=True)
    which.add_argument("--once", action="store_true", help="do what is due now, then print status")
    which.add_argument("--status", action="store_true", help="print status; no network, no changes")
    args = p.parse_args(argv)
    from lab.data import load
    from lab.models import REGISTRY
    book = Book(new_broker(), load, REGISTRY, time.time, approved=APPROVED, folder=FOLDER)
    print(json.dumps(book.step() if args.once else book.status(), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
