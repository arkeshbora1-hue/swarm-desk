"""The approval gate. Rules: lab/CONTRACT.md. How to use it: lab/RISK.md.

    python -m lab.risk_gate --rehearse                        # pre-2025 bars only, repeatable
    python -m lab.risk_gate --final --reason TEXT [--frozen DIGEST]      # the holdout, once ever

Order of the final run:
  1. Refuse if any trace of an earlier opening exists.
  2. Freeze: fingerprint code, trial count and gate settings.
  3. Development deflated Sharpe, on bars before 2025 only.
  4. Check the fingerprint again, then create lab/holdout_log.jsonl. Creating that file is
     what opens the holdout; it can succeed only once, whatever happens afterwards.
  5. Load holdout bars, judge every model, saving the report after each one.
  6. Check the fingerprint once more, then write the approvals last. A crash therefore leaves
     the log and an unfinished report, and no approvals.
"""
import argparse
import functools
import hashlib
import json
import math
import os
import shutil
import sys
import tempfile
import time
import traceback
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from lab import book, data as prices, validate as v

ROOT = Path(__file__).resolve().parent
DAY = v.DAY

SETTINGS = {
    # the six rules
    "min_total_return": 0.0,        # 1: above
    "min_sharpe": 0.5,              # 1: above
    "max_drawdown": 0.20,           # 2: below
    "stress_cost_multiple": 2,      # 4: total return still above min_total_return
    "min_dev_deflated_sharpe": 0.90,    # 6: at least
    # how they are measured
    "fee_bps": 25,
    "slip_bps": 5,
    "warmup_days": 365,             # the contract's choice, for development and the judged window
    "judged_history_start": None,   # e.g. "2021-01-01", what the paper account loads; see RISK.md
    "lookahead_cuts": 24,
    "dev_start": "2021-01-01",
    "dev_end": "2025-01-01",
    "holdout_start": "2025-01-01",
    "rehearse_start": "2023-01-01",
    "rehearse_end": "2025-01-01",
    # the paper account's own limits, for the information-only section
    "halt_daily_loss": 0.03,
    "halt_drawdown": 0.10,
}
RULES = {
    "1_profit": "total return > 0 and Sharpe > 0.5",
    "2_drawdown": "max drawdown < 20%",
    "3_beats_matched_buy_hold": "Sharpe above equal-weight buy and hold at the same exposure",
    "4_double_costs": "still positive with costs doubled",
    "5_no_lookahead": "removing or already knowing later bars never changes a target",
    "6_dev_deflated_sharpe": "development deflated Sharpe probability >= 0.90",
}


class Refused(RuntimeError):
    """The gate will not run. Nothing was opened or written by this attempt."""


class Changed(RuntimeError):
    """Something frozen is no longer what it was."""


def _source_files():
    """Everything that can change a verdict or what the paper account would then trade."""
    lab = [p for p in ROOT.glob("*.py") if not p.name.startswith("test_")]
    return sorted([*lab, *(ROOT / "models").rglob("*.py"), ROOT / "CONTRACT.md",
                   ROOT.parent / "market.py", ROOT.parent / "broker.py"])


def _registry():
    from lab.models import REGISTRY
    return REGISTRY


def _trial_log():
    from lab import models
    log = tuple(models.TRIAL_LOG)
    if models.TRIALS != len(log):
        raise Refused(f"TRIALS is {models.TRIALS} but TRIAL_LOG has {len(log)} entries")
    return log


@dataclass
class Lab:
    """What the gate works on. Tests pass their own."""
    registry: dict
    trial_log: Callable = _trial_log
    load: Callable = prices.load
    folder: Path = ROOT             # where the log, report and approvals go
    files: Callable = _source_files
    now: Callable = time.time
    say: Callable = functools.partial(print, flush=True)

    @property
    def log(self):
        return Path(self.folder) / "holdout_log.jsonl"

    @property
    def report(self):
        return Path(self.folder) / "holdout_report.json"

    @property
    def approved(self):
        return Path(self.folder) / "approved.json"


# ---------------------------------------------------------------- freezing

def _plain(x):
    return isinstance(x, (bool, int, float, str, tuple, type(None)))


def _in_force(factory):
    """Settings as they are in memory, including any set from outside the model's own file."""
    model, out = factory(), {}
    for cls in reversed(type(model).__mro__):
        out |= {k: x for k, x in vars(cls).items() if _plain(x) and not k.startswith("__")}
    return {k: repr(x) for k, x in sorted({**out, **vars(model)}.items()) if _plain(x)}


def freeze(lab):
    """The fingerprint that must not change between freezing and approving."""
    trials = lab.trial_log()
    if not lab.registry:
        raise Refused("no models are registered")
    unlisted = sorted(set(lab.registry) - set(trials))
    if unlisted:
        raise Refused(f"registered but missing from TRIAL_LOG: {', '.join(unlisted)}")
    root = ROOT.parent
    frozen = {
        "models": {n: book.code_hash(n, lab.registry) for n in lab.registry},
        "model_settings": {n: _in_force(f) for n, f in lab.registry.items()},
        "trials": len(trials), "trial_log": list(trials),
        "settings": dict(SETTINGS), "rules": dict(RULES),
        "engine": {k: getattr(v, k) for k in ("MAX_COIN", "MAX_TOTAL", "BAND", "BAND_SHARE",
                                              "HOLDOUT_START")},
        "files": {(p.relative_to(root) if p.is_relative_to(root) else p).as_posix():
                  hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                  for p in map(Path, lab.files())},
    }
    text = json.dumps(frozen, sort_keys=True)
    return {**json.loads(text), "digest": hashlib.sha256(text.encode()).hexdigest()}


def _still(lab, frozen):
    try:
        now = freeze(lab)
    except Exception as e:
        raise Changed(f"the frozen state can no longer be read ({type(e).__name__}: {e})") from e
    if now["digest"] != frozen["digest"]:
        parts = [k for k in frozen if k != "digest" and now[k] != frozen[k]]
        raise Changed(f"changed after freezing: {', '.join(parts)}")


# ---------------------------------------------------------------- measuring

def _bars(lab, start, end, history=None):
    """({interval: {coin: bars}}, fingerprint of the bars)."""
    first = v.epoch(history or v.epoch(start) - SETTINGS["warmup_days"] * DAY)
    intervals = sorted({f().interval for f in lab.registry.values()})
    bars = {i: {s: list(lab.load(s, i, first, v.epoch(end))) for s in v.COINS} for i in intervals}
    for i, coins in bars.items():
        for s, b in coins.items():
            if not b:
                raise ValueError(f"no {s} {i} bars")
    digest = hashlib.sha256(repr([[i, s, [tuple(vars(c).values()) if hasattr(c, "__dict__")
                                          else tuple(c) for c in b]]
                                  for i, x in bars.items() for s, b in x.items()]).encode())
    return bars, digest.hexdigest()


def _development(lab):
    """{name: {...}} with the deflated Sharpe ratio. Reads nothing from 2025 on."""
    if v.epoch(SETTINGS["dev_end"]) > v.HOLDOUT_START:
        raise Refused("the development period reaches into the holdout")
    bars, digest = _bars(lab, SETTINGS["dev_start"], SETTINGS["dev_end"])
    done, out = {}, {}
    for name, factory in lab.registry.items():
        try:
            done[name] = v.evaluate(factory, bars, SETTINGS["dev_start"], SETTINGS["dev_end"],
                                    SETTINGS["fee_bps"], SETTINGS["slip_bps"])
        except Exception as e:
            out[name] = {"error": f"{type(e).__name__}: {e}", "deflated_sharpe": None}
        lab.say(f"development: {name} done")
    v.deflate(list(done.values()), max(len(lab.trial_log()), len(lab.registry)))
    for name, r in done.items():
        out[name] = _summary(r) | {"deflated_sharpe": r.deflated_sharpe, "trials": r.trials}
    return {"start": SETTINGS["dev_start"], "end": SETTINGS["dev_end"], "bars_sha256": digest,
            "models": {n: out[n] for n in lab.registry}}


def _summary(r):
    return {k: getattr(r, k) for k in (
        "total_return", "cagr", "sharpe", "max_drawdown", "exposure", "turnover", "trades",
        "fees", "slippage", "buy_hold_return", "by_year", "missing_bars", "interval",
        "refit_days")}


def _judge(facts):
    """The six rules, and nothing else. An absent or non-finite number fails its rule."""
    s = SETTINGS

    def num(key):
        x = facts.get(key)
        return x if isinstance(x, (int, float)) and math.isfinite(x) else None

    ret, sharpe, fall, rival, stressed, dsr = map(num, (
        "total_return", "sharpe", "max_drawdown", "matched_sharpe", "stressed_return",
        "dev_deflated_sharpe"))
    return {
        "1_profit": ret is not None and sharpe is not None
                    and ret > s["min_total_return"] and sharpe > s["min_sharpe"],
        "2_drawdown": fall is not None and fall < s["max_drawdown"],
        "3_beats_matched_buy_hold": None not in (sharpe, rival) and sharpe > rival,
        "4_double_costs": stressed is not None and stressed > s["min_total_return"],
        "5_no_lookahead": facts.get("lookahead_ok") is True and facts.get("replay_ok") is True,
        "6_dev_deflated_sharpe": dsr is not None and dsr >= s["min_dev_deflated_sharpe"],
    }


def _measure(factory, bars, start, end, reason):
    """Everything rules 1 to 5 need. The base run comes first: it is the only one in which the
    model's module cannot already remember bars from an earlier pass over this window."""
    fee, slip, k = SETTINGS["fee_bps"], SETTINGS["slip_bps"], SETTINGS["stress_cost_multiple"]
    base = v.evaluate(factory, bars, start, end, fee, slip, holdout_reason=reason)
    decisions, again = _replay(factory, bars, start, end, reason)
    stress = v.evaluate(factory, bars, start, end, k * fee, k * slip, holdout_reason=reason)
    matched = v.matched_buy_hold(base, bars)
    look = v.check_lookahead(factory, bars, start, end, cuts=SETTINGS["lookahead_cuts"],
                             holdout_reason=reason)
    same = len(again) == len(base.equity) and all(
        a[0] == b[0] and abs(a[1] - b[1]) <= 1e-9 * abs(b[1]) for a, b in zip(again, base.equity))
    facts = {"total_return": base.total_return, "sharpe": base.sharpe,
             "max_drawdown": base.max_drawdown, "matched_sharpe": matched.sharpe,
             "stressed_return": stress.total_return, "lookahead_ok": look.ok, "replay_ok": same}
    return facts, {
        "result": _summary(base), "matched": _summary(matched), "double_costs": _summary(stress),
        "lookahead": {"ok": look.ok, "replay_identical": same, "pure": look.pure,
                      "checked": look.checked, "problems": look.problems[:5]},
        "with_halts": _halts(base, bars, decisions),
        "equity": [[t, round(x, 6)] for t, x in base.equity if t % DAY == 0]}


def _replay(factory, bars, start, end, reason):
    """Run once more, keeping each decision. Same engine, so the equity must match the base run."""
    start, end = v.epoch(start), v.epoch(end)
    v._unlock(end, factory, reason, use="replay", start=start)
    strategy, record = factory(), {}
    series, step = v._prepare(bars, strategy.interval, end), v.STEPS[strategy.interval]
    ledger = v._simulate(series, step, start, v._Runner(strategy, None, record),
                         *v._costs(SETTINGS["fee_bps"], SETTINGS["slip_bps"]))
    return {t: targets for t, (targets, _) in record.items()}, ledger.equity


# ---------------------------------------------------------------- the paper account's halts

def _halts(base, bars, decisions):
    """Information only. The account checks prices about once a minute; bars cannot show the
    path inside a day, so each case is given twice: checked at bar closes only (too kind) and
    also with every coin at its low at the same moment (too harsh)."""
    series = v._prepare(bars, base.interval, base.end)
    return {f"{'resumed_next_day' if resume else 'never_resumed'}_{'lows' if lows else 'closes'}":
            _halted(series, base, decisions, resume, lows)
            for resume in (False, True) for lows in (False, True)}


def _halted(series, base, decisions, resume, lows):
    step = v.STEPS[base.interval]
    fee, slip = v._costs(base.fee_bps, base.slip_bps)
    book_, pending, halted, events = v._Ledger(), None, None, []
    peak = day_start = 1.0

    def tripped(t):
        """Halt on a breach at the current marks. True if it halted just now."""
        nonlocal peak, halted
        worth = book_.value()
        peak = max(peak, worth)
        if halted is not None:
            return False
        if 1 - worth / day_start >= SETTINGS["halt_daily_loss"]:
            why = "daily loss"
        elif 1 - worth / peak >= SETTINGS["halt_drawdown"]:
            why = "drawdown"
        else:
            return False
        halted = t
        events.append({"bar": _iso(t), "reason": why})
        return True

    def sell(now):
        worth = book_.value()
        for s, q in list(book_.units.items()):
            if q and s in now:
                book_.fill(s, -q, book_.mark[s], fee, slip, worth)
                book_.units[s] = 0.0

    for t, now, _ in v._walk(series, step, base.start):
        if not book_.equity:
            book_.equity.append((t, 1.0))
        if t % DAY == 0:
            day_start = book_.value()
            if resume and halted is not None:
                halted, peak = None, day_start
        pending = decisions.get(t, pending)
        for s, c in now.items():
            book_.mark[s] = c.o
        tripped(t)                                  # a gap at the open
        if halted is None and now and pending is not None:
            v._rebalance(book_, now, pending, fee, slip, v.MAX_TOTAL)
        if halted is not None:
            sell(now)
        for price in ("l", "c") if lows else ("c",):
            for s, c in now.items():
                book_.mark[s] = getattr(c, price)
            if tripped(t):
                sell(now)
        book_.close(t + step, now)
    r = v._result(book_, "halts", step, 0.0)
    return {"halts": len(events), "first": events[0] if events else None,
            "total_return": r.total_return, "sharpe": r.sharpe, "max_drawdown": r.max_drawdown}


# ---------------------------------------------------------------- files

def _iso(t):
    return datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _clean(x):
    if isinstance(x, dict):
        return {str(k): _clean(y) for k, y in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(y) for y in x]
    return None if isinstance(x, float) and not math.isfinite(x) else x


def _save(path, content):
    temp = path.with_suffix(".tmp")
    with open(temp, "w", encoding="utf-8") as f:
        json.dump(_clean(content), f, indent=1, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    book._patiently(lambda: os.replace(temp, path))


def _note(lab, mode="a", **entry):
    """One line in the holdout log, on disk before this returns."""
    with open(lab.log, mode, encoding="utf-8") as f:
        f.write(json.dumps({"time": _iso(lab.now()), **entry}) + "\n")
        f.flush()
        os.fsync(f.fileno())


@contextmanager
def _engine_log(path):
    """The backtester logs each use of the holdout itself; keep that beside our own entries."""
    old, v.HOLDOUT_LOG = v.HOLDOUT_LOG, path
    try:
        yield
    finally:
        v.HOLDOUT_LOG = old


# ---------------------------------------------------------------- the two runs

def _judge_all(lab, report, bars, start, end, reason, save):
    for name, factory in lab.registry.items():
        facts, detail = {}, {}
        try:
            facts, detail = _measure(factory, bars, start, end, reason)
        except Exception as e:      # a model that cannot run is rejected; the others go on
            detail = {"error": f"{type(e).__name__}: {e}"}
        facts["dev_deflated_sharpe"] = report["development"]["models"][name]["deflated_sharpe"]
        rules = _judge(facts)
        report["models"][name] = {
            "verdict": "APPROVED" if all(rules.values()) else "REJECTED",
            "failed": [k for k, ok in rules.items() if not ok],
            "code_hash": report["frozen"]["models"][name], "rules": rules, "facts": facts, **detail}
        save()
        lab.say(f"{name}: judged")
    for i in bars:
        report["baselines"][i] = [{"name": b.name} | _summary(b) for b in v._baselines(
            bars, i, v.epoch(start), v.epoch(end), SETTINGS["fee_bps"], SETTINGS["slip_bps"])]


def _approvals(lab, report, where):
    return {"approved": [
        {"name": n, "code_hash": m["code_hash"], "approved_at": _iso(lab.now()), "report": where}
        for n, m in report["models"].items() if m["verdict"] == "APPROVED"]}


def _blank(kind, reason, frozen, start, end):
    return {"kind": kind, "status": "started", "reason": reason, "frozen": frozen,
            "window": {"start": start, "end": end}, "rules": RULES, "development": None,
            "models": {}, "baselines": {},
            "note": "Simulated money. with_halts is information only and decides nothing."}


def rehearse(lab, folder):
    """The same steps on bars before 2025. Writes only in `folder`."""
    start, end = SETTINGS["rehearse_start"], SETTINGS["rehearse_end"]
    if v.epoch(end) > v.HOLDOUT_START:
        raise Refused("the rehearsal window reaches into the holdout")
    lab.folder = Path(folder)
    frozen = freeze(lab)
    report = _blank("rehearsal", "rehearsal", frozen, start, end)
    report["development"] = _development(lab)
    _still(lab, frozen)
    bars, report["window"]["bars_sha256"] = _bars(lab, start, end,
                                                  SETTINGS["judged_history_start"])
    _judge_all(lab, report, bars, start, end, None, lambda: _save(lab.report, report))
    _still(lab, frozen)
    report["status"] = "complete"
    _save(lab.report, report)
    _save(lab.approved, _approvals(lab, report, "rehearsal"))
    return report


def final(lab, reason, expected=None):
    """Open the holdout and judge every registered model. Works once."""
    if not isinstance(reason, str) or not reason.strip():
        raise Refused("--final needs a reason")
    traces = [p.name for p in (lab.log, lab.report, lab.approved) if p.exists()]
    if traces:
        raise Refused(f"the holdout was already opened, or its files exist: {', '.join(traces)}. "
                      "There is no second run")
    frozen = freeze(lab)
    if expected is not None and expected != frozen["digest"]:
        raise Changed(f"the lab is not what was frozen: digest {frozen['digest']}, "
                      f"expected {expected}")
    start = SETTINGS["holdout_start"]
    if v.epoch(start) != v.HOLDOUT_START:
        raise Refused("the holdout start is not the locked date")
    end = float(lab.now() // DAY * DAY)
    report = _blank("holdout", reason.strip(), frozen, start, _iso(end))
    report["development"] = _development(lab)       # before anything is opened
    _still(lab, frozen)

    try:
        _note(lab, "x", event="OPENED", reason=reason.strip(), digest=frozen["digest"],
              models=frozen["models"], trials=frozen["trials"], end=_iso(end))
    except FileExistsError:
        raise Refused("another run opened the holdout first") from None
    stage = "loading holdout bars"
    try:
        with _engine_log(lab.log):
            report["status"] = "opened, not finished"
            _save(lab.report, report)
            bars, _ = _bars(lab, start, end, SETTINGS["judged_history_start"])
            # A coin's newest bars may be missing at the source: end on the last full day of all.
            last = min(b[-1].t + v.STEPS[i] for i, coins in bars.items() for b in coins.values())
            end = min(end, last // DAY * DAY)
            bars, digest = _bars(lab, start, end, SETTINGS["judged_history_start"])
            report["window"] |= {"end": _iso(end), "bars_sha256": digest}
            stage = "judging the models"
            _judge_all(lab, report, bars, start, end, reason, lambda: _save(lab.report, report))
        stage = "publishing"
        _still(lab, frozen)
        report["status"] = "complete"
        _save(lab.report, report)
        approvals = _approvals(lab, report, "lab/holdout_report.json")
        _note(lab, event="COMPLETE", approved=[a["name"] for a in approvals["approved"]],
              verdicts={n: m["verdict"] for n, m in report["models"].items()})
        _save(lab.approved, approvals)
    except BaseException as e:
        problem = f"{type(e).__name__}: {e}"
        report |= {"status": "crashed after the holdout was opened", "crashed_while": stage,
                   "error": problem, "traceback": traceback.format_exc()}
        for m in report["models"].values():
            m["verdict"] = "VOID"
        for write in (lambda: lab.approved.unlink(missing_ok=True),
                      lambda: _note(lab, event="CRASHED", stage=stage, error=problem),
                      lambda: _save(lab.report, report)):
            try:
                write()
            except Exception as also:       # e.g. a full disk; the OPENED line is already safe
                lab.say(f"could not record the crash fully: {also}")
        raise
    return report


def table(report):
    rows = [["model", "verdict", "return", "Sharpe", "max DD", "matched", "2x costs",
             "no peek", "dev DSR", "fails rule"]]

    def f(x, spec):
        return "-" if x is None else format(x, spec)

    for n, m in report["models"].items():
        x = m["facts"]
        rows.append([n, m["verdict"], f(x.get("total_return"), ".1%"), f(x.get("sharpe"), ".2f"),
                     f(x.get("max_drawdown"), ".1%"), f(x.get("matched_sharpe"), ".2f"),
                     f(x.get("stressed_return"), ".1%"),
                     "ok" if m["rules"]["5_no_lookahead"] else "FAIL",
                     f(x["dev_deflated_sharpe"], ".3f"),
                     m.get("error") or " ".join(k[0] for k in m["failed"]) or "none"])
    halts = [["with the account's halts", "first halt", "reason", "return if never resumed",
              "halts if resumed daily", "return if resumed daily"]]
    for n, m in report["models"].items():
        h = m.get("with_halts")
        if h:
            a, b, c, d = (h[k] for k in ("never_resumed_closes", "never_resumed_lows",
                                         "resumed_next_day_closes", "resumed_next_day_lows"))
            pair = lambda get: f"{get(a)} / {get(b)}"
            halts.append([n, pair(lambda h: h["first"]["bar"][:10] if h["first"] else "none"),
                          pair(lambda h: h["first"]["reason"] if h["first"] else "-"),
                          pair(lambda h: f"{h['total_return']:.1%}"),
                          f"{c['halts']} / {d['halts']}",
                          f"{c['total_return']:.1%} / {d['total_return']:.1%}"])
    w = report["window"]
    return (f"{report['kind']}: {w['start'][:10]} to {w['end'][:10]} (end excluded). Simulated "
            f"money. {report['frozen']['trials']} trials counted.\n{v._table(rows)}\n\n"
            f"Information only (checked at closes / also at simultaneous lows):\n{v._table(halts)}")


# ---------------------------------------------------------------- command line

@contextmanager
def _old_bars_only():
    """A temporary folder holding copies of the cached years before 2025, used as the cache.
    Later files are not copied or opened, and any download lands in the temporary folder."""
    with tempfile.TemporaryDirectory(prefix="risk_rehearsal_") as temp:
        cache = Path(temp) / "cache"
        cache.mkdir()
        limit = datetime.fromtimestamp(v.HOLDOUT_START, timezone.utc).year
        real = prices.CACHE_DIR
        for p in real.glob("*_[0-9][0-9][0-9][0-9].json"):
            if int(p.stem[-4:]) < limit:
                shutil.copyfile(p, cache / p.name)
        prices.CACHE_DIR = cache
        try:
            yield Path(temp)
        finally:
            prices.CACHE_DIR = real


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m lab.risk_gate", description="Simulated money only.")
    which = p.add_mutually_exclusive_group(required=True)
    which.add_argument("--rehearse", action="store_true", help="pre-2025 bars, repeatable")
    which.add_argument("--final", action="store_true", help="open the holdout, once ever")
    p.add_argument("--reason", help="required with --final; goes in the log")
    p.add_argument("--frozen", metavar="DIGEST",
                   help="refuse unless the lab still has the digest the rehearsal printed")
    args = p.parse_args(argv)
    try:
        lab = Lab(_registry())
        if args.rehearse:
            with _old_bars_only() as temp:
                report = rehearse(lab, temp)
            print("\nREHEARSAL ONLY. This window overlaps the bars the models were compared on, "
                  "so a pass here means little.")
        else:
            report = final(lab, args.reason, args.frozen)
    except (Refused, Changed) as e:
        print(f"{'REFUSED' if isinstance(e, Refused) else 'STOPPED'}: {e}", file=sys.stderr)
        return 2
    print(table(report))
    print(f"\nfrozen digest {report['frozen']['digest']}")
    return 0


if __name__ == "__main__":
    # `-m` runs this file as __main__; use the importable copy so that it exists only once.
    from lab.risk_gate import main as run
    sys.exit(run())
