# Swarm Desk: module contract

Live crypto prices, simulated (paper) execution. There is NO real order path, no
API keys, no account connection, and none may be added to these modules. The Alpaca paper
bot (bot.py, alpaca_bot.py) is separate and is described in README.md.

Python 3.14 standard library only. No pip, no node, no CDN. Windows host.
Symbols: BTCUSDT, ETHUSDT, SOLUSDT, BNBUSDT. Times are epoch seconds (float).
Long or flat only; no shorting, no leverage. Only edit the files you own.

## market.py
    @dataclass(frozen=True) Candle: t, o, h, l, c, v     # t = open time, 1-minute bars
    @dataclass(frozen=True) Quote: symbol, bid, ask, ts   # ts = local receipt time; .mid property
    fetch_candles(symbol, limit=300) -> list[Candle]      # CLOSED bars only, oldest first
    class MarketFeed(symbols, poll_s=1.5):
        start(); stop()                 # daemon thread, survives network errors with backoff
        quotes() -> dict[str, Quote]    # thread-safe copies
        candles(symbol) -> list[Candle] # closed bars, up to 500
        status() -> {"connected": bool, "last_update": float|None, "error": str|None, "source": "Binance"}
Binance public REST: GET https://api.binance.com/api/v3/ticker/bookTicker?symbols=[...]
and /api/v3/klines?symbol=&interval=1m&limit=. One batched quote request per poll.
Refresh klines once shortly after each minute boundary; fill gaps after an outage.
connected is False once the last good quote is older than 10 s. Never invent prices.

## broker.py
    @dataclass RiskLimits: max_position_pct=0.25, max_gross_pct=0.80, max_daily_loss_pct=0.03,
        max_drawdown_pct=0.10, max_quote_age_s=10, min_order_usd=25, fee_bps=10, slippage_bps=2
    class PaperBroker(cash=100_000, limits=RiskLimits(), clock=time.time):
        mark(quotes)                    # update marks, equity, peak, day start (UTC); trips halt
        order(symbol, side, usd, reason, quote) -> dict   # "BUY"/"SELL"; fills or rejects
        rebalance(targets: dict[str, float], quotes, reason: dict[str, str]) -> list[dict]
            # targets = fraction of equity. SELLs before BUYs. Skip a change < 2% of equity,
            # except always allow a full exit (target 0).
        flatten(quotes, reason) -> list[dict]
        halt(reason); resume()          # resume resets peak and day start to current equity
        reset()
        snapshot() -> dict
BUY fills at ask*(1+slip), SELL at bid*(1-slip), plus fee on notional. Cash never negative.
BUY is clamped to the limits; rejected if below min_order_usd after clamping. SELL never
exceeds the holding; selling is ALWAYS allowed while halted (reducing risk must not be
blocked), buying never is. Orders on a stale quote or non-finite/non-positive input are rejected.
A tripped loss limit sets halted; the server then flattens. Thread-safe (RLock).
Order dict: {id, ts, symbol, side, qty, price, usd, fee, pnl, status: "FILLED"|"REJECTED", reason, note}
    pnl = realized PnL net of BOTH entry and exit fees for SELL, null for BUY. note = reject cause.
snapshot(): {cash, equity, start_cash, pnl, pnl_pct, realized, unrealized, fees, drawdown_pct, day_pnl_pct,
  gross_pct, halted, halt_reason, limits: {...},
  positions: [{symbol, qty, avg, mark, value, pnl, pnl_pct, weight}],
  orders: [newest first, max 100], equity_curve: [[ts, equity], ... max 2000]}
Percent fields are fractions (0.01 = 1%). avg includes entry fee. pnl == realized + unrealized.

## swarm.py  (pure decisions; no network, no broker access)
    @dataclass(frozen=True) Vote: agent, symbol, score, confidence, why   # score -1..1, confidence 0..1
    class TrendAgent, MeanReversionAgent, BreakoutAgent, VolumeFlowAgent:
        name, blurb ; vote(symbol, candles) -> Vote       # neutral 0/0 if history is too short
    class RiskAgent: name="Risk"; size(symbol, candles) -> (max_weight 0..0.25, why)
        # volatility targeting from realized vol of 1m returns, annualized with 365*24*60
    class Swarm(symbols, threshold=0.25):
        agents ; enabled: dict[name, bool]
        set_enabled(name, bool)
        decide(candles_by_symbol, current_weights) -> dict[symbol, Decision]
    @dataclass(frozen=True) Decision: symbol, score, target_weight, action, why, votes
        # action "BUY"|"SELL"|"HOLD". score = confidence-weighted mean of enabled votes.
        # Hysteresis: enter at score >= threshold, exit at score <= 0, otherwise keep the weight.
        # ALL agents disabled => score 0 and target 0.
No lookahead: decisions depend only on the closed candles passed in. Plain-English `why`.

## server.py  (owned by the lead)
http://127.0.0.1:8787 . GET / -> static/index.html ; GET /api/state -> JSON ; GET /api/candles?symbol=X
-> {"symbol": X, "candles": [[t,o,h,l,c,v], ...]}
POST /api/control, JSON body, header Content-Type: application/json:
  {"action":"start"|"pause"|"flatten"|"resume"|"reset"}
  {"action":"agent","name":str,"enabled":bool}
  {"action":"order","symbol":str,"side":"BUY"|"SELL","usd":number}
-> 200 {"ok":true,"message":str} or 4xx {"ok":false,"message":str}
pause = swarm stops opening or changing positions; flatten = sell everything and pause;
resume = clear a tripped halt (stays paused until start).
/api/state:
  {now, mode:"PAPER", running: bool, uptime_s, next_decision_s, last_decision_ts,
   feed: MarketFeed.status(),
   quotes: {SYM: {bid, ask, mid, ts, change_1h}},      # change_1h fraction or null
   account: PaperBroker.snapshot(),
   agents: [{name, blurb, enabled}],                    # the four voters
   decisions: {SYM: {score, target_weight, action, why, votes:[{agent, score, confidence, why}]}},
   log: [{ts, level:"info"|"trade"|"warn", text}, newest first, max 100]}
