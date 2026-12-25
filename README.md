# Swarm Desk

A live crypto **paper-trading** desk. Four small agents vote on BTC, ETH, SOL and
BNB every minute using real Binance prices, a risk agent sizes positions, and a
simulated broker fills the orders. A local dashboard shows it all and lets you steer.

## [Open the live demo](https://arkeshbora1-hue.github.io/swarm-desk/)

It runs in your browser with your own $100,000 of simulated money. Pause the swarm, switch
agents on and off, or place paper orders. Nobody else sees it, and a reload starts it over.

There is no real-money order path, no API key and no account connection.
Python standard library only, so there is nothing to install.

## Does it make money?

**No.** One replay of 7 days of real 1-minute prices (18 to 25 December 2026):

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
| `CONTRACT.md` | Interface shared by the modules |

A coin is bought when the confidence-weighted score reaches +0.25 and sold at 0 or below.
Buys are limited to 25% of equity per coin and 80% in total. The desk sells everything
and halts after a 3% daily loss or a 10% fall from its peak.

## Limits

- Fills assume unlimited size at the best price, with 0.10% fee and 0.02% slippage per side.
- Long or flat only. Correlation between the coins is ignored.
- Long runs and real network outages have not been tested.

Research and education only, not financial advice. Built with Claude Code.
