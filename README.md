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

Developed on Python 3.14.

The simulated account is saved in `data/desk_8787.json` after every trade and button press, and
every 30 seconds, so a restart carries on where it stopped. It also stays paused if it was
paused. While the desk is closed nothing trades and the loss limits do not run. To start over,
press Reset. If the file is ever damaged, it is kept and a new, paused account opens.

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

## Model lab

`lab/` tests published trading models the way a cautious firm would. Research, data, models,
backtesting, trading and risk are kept separate, and a model may trade a second simulated
account only if the risk check approves it.

**No model has been approved.** Eleven were built from published papers, some with authors at
Citadel, AQR, Man AHL and CFM. We found no trading firm that has released a trained trading
model; [lab/RESEARCH.md](lab/RESEARCH.md) lists what each one has published.

Design period, 2021 to 2024, 4 coins, after 0.25% fee and 0.05% slippage per trade:

| Model | Return | Sharpe | Holding the coins at the same exposure, Sharpe | Max drawdown | Luck test (needs 0.90) |
|---|---|---|---|---|---|
| `donchian_ensemble` | 90.9% | 1.43 | 1.41 | 13.2% | 0.897 |
| `xsmom_3w` | 269.8% | 1.39 | 1.39 | 36.9% | 0.891 |
| `cfm_trend_5m` | 181.5% | 1.34 | 1.41 | 28.1% | 0.862 |
| `aqr_tsmom_1_3_12m` | 94.6% | 1.25 | 1.43 | 19.8% | 0.815 |
| `ddnm` (machine learning) | 351.9% | 1.21 | 1.43 | 46.4% | 0.788 |
| `tsmom_12m` | 185.4% | 1.20 | 1.41 | 35.2% | 0.785 |
| `ahl_macd` | 67.4% | 1.18 | 1.42 | 16.4% | 0.774 |
| `vol_managed` | 222.4% | 0.90 | 1.42 | 65.8% | 0.567 |
| `dmn_linear_sharpe` (machine learning) | 26.8% | 0.72 | 1.44 | 12.5% | 0.425 |
| `voc_rff_ridge` (machine learning) | 29.7% | 0.58 | 1.40 | 18.3% | 0.321 |
| `ridge_weekly` (machine learning) | -5.2% | -0.04 | 1.44 | 19.8% | 0.045 |

The luck test is the deflated Sharpe probability, which allows for how many models were tried.
Buying and holding all four coins returned 3,690% with a 92% drawdown. The coins were chosen
knowing they did well, so every row is flattered. Prices from 2025 on have not been used to test
any model; they are kept for one final test. The rules are in [lab/CONTRACT.md](lab/CONTRACT.md)
and the risk review in [lab/RISK.md](lab/RISK.md).

    python -m lab.validate            # the table above
    python -m lab.book --status       # the second simulated account

## Use it from an AI assistant

`mcp_server.py` lets an assistant read the desk and place simulated orders. Setup is in
[MCP.md](MCP.md). It has not yet been tried in a real client.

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
