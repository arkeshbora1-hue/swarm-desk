# Swarm Desk

A live crypto **paper-trading** desk. Four small agents vote on BTC, ETH, SOL and
BNB every minute using real Binance prices, a risk agent sizes positions, and a
simulated broker fills the orders. A local dashboard shows it all and lets you steer.

## [Open the live demo](https://arkeshbora1-hue.github.io/swarm-desk/)

It runs in your browser with your own $100,000 of simulated money. Pause the swarm, switch
agents on and off, or place paper orders. Nobody else sees it, and a reload starts it over.

The demo and the dashboard need no account or key. A separate bot can trade an Alpaca
**paper** account, or run on Retro (below), where you must choose a paper floor yourself.
Python standard library only, so there is nothing to install.

## Does it make money?

**No.** The dashboard's one-minute version, in one replay of 7 days of real 1-minute prices (18 to 25 December 2026):

| | Return | Max drawdown |
|---|---|---|
| Swarm, with costs | -15.20% | 15.50% |
| Swarm, no costs | +4.01% | 2.55% |
| Buy and hold, equal weight, no costs | +3.96% | not measured |

It made 888 trades, and fees and slippage ate the gain. The replay fills at the next
bar's open and has the loss limits switched off to show the full result. The settings are
untuned defaults, and one week proves little either way.

## Run

    python server.py --start        # then open http://127.0.0.1:8787
    python replay.py 7              # replay the last 7 days, with and without costs
    python -m unittest              # tests

Developed on Python 3.14. The account lives in memory, so restarting resets it to $100,000.

## Alpaca paper bot

Trades BTC, ETH and SOL with the same agents and limits, on 4-hour bars.

1. Create a free account at alpaca.markets, open a **new paper account** only for this bot,
   and generate its API keys.
2. Start with a dry run, which sends nothing. It asks for the keys and hides what you type:

       python alpaca_bot.py --once

3. Then let it place simulated orders, and leave it running:

       python alpaca_bot.py --trade

Orders can only go to `paper-api.alpaca.markets`; that address is not a setting. Keys are
never saved or printed. After a 10% fall it sells and stays stopped until you run it with
`--clear-halt`.

### Retro

`retro_bot.py` is the same bot as one file for [Retro](https://retrotrading.app/docs).
Paste it into Programs, run it once as a test, backtest it there, then make it a trader on
a **paper** floor, every 60 minutes, around the clock (their Plus or Pro plan). Retro
traders can also be linked to real money, so check that the floor is paper.
Rebuild the file with `python build_retro.py` after changing `swarm.py` or `bot.py`.
It has been tested against a stand-in for Retro's library, not on Retro itself.

### Results

Alpaca prices, 0.25% fee and 0.05% slippage per trade, $100,000 start, loss limits on.
The bar length was chosen on 2025 and then checked once on 2026.

| Period | Bars | Return | Max drawdown | Trades | Buy and hold | Halted |
|---|---|---|---|---|---|---|
| 2025 | 15 min | -8.3% | 10.1% | 220 | -17.1% | 1 Feb |
| 2025 | 1 hour | -6.2% | 10.0% | 78 | -17.0% | 25 Feb |
| 2025 | **4 hours** | +1.7% | 10.7% | 86 | -17.2% | 9 Oct |
| 2026 to 24 Dec | **4 hours** | **-9.4%** | 10.1% | 22 | -48.4% | 27 Mar |

The choice did not hold up on 2026. Losing less than buy and hold comes mostly from holding
cash after the halt, not from skill. Without costs 2026 is also -9.4%, so the signals
themselves are weak, not just the fees.

    python backtest.py 2026-01-01 2026-12-25

## How it works

| File | Job |
|---|---|
| `market.py` | Live quotes and closed 1-minute bars from Binance's public API |
| `swarm.py` | Trend, MeanReversion, Breakout and VolumeFlow voters, plus Risk sizing |
| `broker.py` | Simulated fills, fees, slippage, exact accounting, loss limits |
| `server.py` | Main loop and local web API, reachable only from this computer |
| `static/index.html` | Dashboard |
| `index.html`, `demo.py` | The public demo: the same Python running in the browser with Pyodide |
| `replay.py` | Historical replay without lookahead |
| `bot.py` | One trading pass for Alpaca-style brokers, with its own limits |
| `alpaca_bot.py` | Paper-only Alpaca client and command line |
| `retro_bot.py` | Generated single file for Retro, from `build_retro.py` |
| `backtest.py` | Replays `bot.py` on Alpaca price history |
| `CONTRACT.md` | Interface shared by the dashboard modules |

A coin is bought when the confidence-weighted score reaches +0.25 and sold at 0 or below.
Buys are limited to 25% of equity per coin and 80% in total. The desk sells everything
and halts after a 3% daily loss or a 10% fall from its peak.

## Limits

- Fills assume unlimited size at the best price, with 0.10% fee and 0.02% slippage per side.
- Long or flat only. Correlation between the coins is ignored.
- Long runs and real network outages have not been tested.

Research and education only, not financial advice. Built with Claude Code.
