# Trading lab: rules shared by every team

Simulated money only. No real-money order path, no account keys, nothing that could place a
live order. Python 3.14 standard library only for now: no pip, no model weights, no downloads
other than price data as JSON from public exchange APIs. Run from the repo root
(`python -m lab.validate`). Reuse `market.Candle` (t, o, h, l, c, v; t = bar open, epoch s).
Coins: BTCUSDT, ETHUSDT, SOLUSDT, BNBUSDT. Bars: "4h" and "1d" (UTC).

## Teams and files (edit only your own)
| Team | Files |
|---|---|
| Research | lab/RESEARCH.md |
| Data | lab/data.py, lab/test_data.py |
| Models | lab/models/*.py, lab/test_models.py |
| Backtesting | lab/validate.py, lab/test_validate.py |
| Risk | lab/RISK.md, lab/risk_gate.py, lab/test_risk.py |
| Trading | lab/book.py, lab/test_book.py |
| Software | mcp_server.py, test_mcp.py, MCP.md |
Lead: everything else.

## Locked test period
HOLDOUT_START = 2025-01-01 UTC. Models are designed, tuned and compared only on bars before
it (development: 2021-01-01 to 2024-12-31). Only the Risk team opens the holdout, once per
frozen model. Nobody else may load, print, chart or summarise a result from it.

## lab/data.py
    load(symbol, interval, start, end) -> list[Candle]   # closed bars, start <= t < end, oldest first
        # start/end: "YYYY-MM-DD" or epoch s. Public Binance JSON API, cached in data/lab/.
    funding(symbol, start, end) -> list[(t, rate)]       # perpetual funding, a signal input only
    quality(symbol, interval, start, end) -> dict        # gaps, duplicates, bad bars, zero volume
Missing bars are reported, never invented.

## lab/models: a strategy
    class Strategy:
        name: str; source: str        # who published the idea, link, licence of any code used
        interval: "4h" | "1d"; min_bars: int
        fit(history: dict[str, list[Candle]]) -> None      # training bars only; may do nothing
        target(history: dict[str, list[Candle]]) -> dict[str, float]
            # wanted share of equity per coin from closed bars. Long or flat: each 0..0.25,
            # total <= 0.80. Pure: no clock, network, files or unseeded randomness.
    lab/models/__init__.py: REGISTRY: dict[str, Callable[[], Strategy]]
Implement ideas in our own code. Copy code only if its licence is MIT, BSD or Apache-2.0,
and then keep its notice.

## lab/validate.py
    evaluate(factory, data, start, end, fee_bps=25, slip_bps=5, refit_days=None) -> Result
        # decide on closed bar i, fill at the open of bar i+1. fit() sees only earlier bars.
    Result: total_return, cagr, sharpe, max_drawdown, turnover, trades, fees, exposure,
        equity [(t, value)], buy_hold_return, by_year {year: return}
    compare(factories, data, start, end) -> list[Result] plus a deflated Sharpe ratio that
        accounts for how many models were tried
Any end after HOLDOUT_START raises HoldoutLocked unless holdout_reason is given; each such
use is appended to lab/holdout_log.jsonl with time, model, code hash and reason.
Baselines always shown beside a model: cash, buy and hold, BTC-only buy and hold.

## Approval gate (fixed before any result was seen)
On the holdout, after costs (25 bps fee + 5 bps slippage), a model is APPROVED only if:
1. total return > 0, and Sharpe > 0.5;
2. max drawdown < 20%;
3. Sharpe is higher than equal-weight buy and hold held at the model's own average exposure;
4. still positive with costs doubled;
5. no lookahead: truncating later bars never changes an earlier target;
6. development-period deflated Sharpe probability >= 0.90.
Otherwise REJECTED. No retuning and retrying on the holdout. "Nothing passed" is a valid result.

## Clarifications (set 2026-12-25, before the holdout was opened; the gate itself is unchanged)
- Refit each model on its own declared `refit_days`, because that is what the paper account does.
  Development runs use a 365-day warm-up. The judged window (2025 on) is given all bars from
  2021-01-01, the same history the paper account loads, so the model judged is the model run.
- Approvals use `lab.book.code_hash(name)`.
- The paper account keeps the broker's 3% daily-loss and 10% drawdown halts. The backtest does
  not model them, so Risk also reports each candidate with those halts applied. That report is
  information only: it can never turn a REJECTED model into an APPROVED one.
- Development deflated Sharpe is recomputed with the final TRIALS count, covering every batch,
  before the holdout is opened. All batches are frozen first, then opened together, once.
