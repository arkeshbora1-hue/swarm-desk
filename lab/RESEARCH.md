# What trading firms and research groups have really released

Research team, checked 2026-12-25. Nothing here is investment advice, and nothing here is expected to be
profitable. Every figure is the source's own claim unless we say otherwise. We ran no backtests.

Evidence labels: **[P]** read in the primary source (repo, licence file, model card, paper).
**[S]** secondary source only. **[U]** unverified.

## 1. Summary

1. **No large trading firm we checked has released a trained trading model.** Public repos from Jane Street,
   HRT, Optiver, Two Sigma, G-Research, IMC, Jump and Man Group are tooling. Useful content is in **papers**.
2. The two best-specified **machine-learning** models from firm-affiliated authors that fit our data are
   the Dynamic Dependence Network Model (co-author at Citadel LLC) and random-feature ridge timing
   (authors at AQR). Neither paper shows results after trading costs for our market.
3. The best-documented **rules** are trend rules: AQR, Man AHL, CFM, Concretum.
4. Our 0.30% per side is far above the costs at which most ML papers still work. The Deep Momentum Network
   paper says its LSTM beats benchmarks only up to 2-3 bps; we pay 30 bps.
5. Independent tests of time-series foundation models on returns are mostly negative (section 5).
6. **Leakage breaks gate rule 6 for most pretrained models.** Kronos (data to June 2024) and Chronos-3 (to
   2025-01-15) have already seen most or all of 2021-2024, so their development Sharpe is not clean evidence.

## 2. (a) Ideas to implement in standard-library Python

Published rules come first. "OURS" marks our adaptation: long or flat, each coin 0..0.25, total <= 0.80, 365 bars
a year. Fix every OURS choice before looking at results. More variants tried means a lower deflated Sharpe.

Common OURS mapping, unless stated: `w = 0.25 * clip(signal,0,1) * min(1, 0.25/annual_vol)`, then scale all
weights down if they sum to more than 0.80.

**Warm-up:** a 12-month lookback needs 2020 bars, or the first signals arrive in 2022. SOL's Binance history starts
only in 2020 [U]. Use bars before 2021 for warm-up only, never for scoring.

### A1. Time-series momentum, 1/3/12 months (AQR authors)
Sources: Moskowitz, Ooi, Pedersen, JFE 104 (2012) 228-250, eq. 1 and sec. 3.2; Hurst, Ooi, Pedersen,
JPM Fall 2017, "Constructing the time-series momentum strategy" [P].
- Signal for each k in {1, 3, 12} months: sign of the past k-month excess return. Equal-weight the three. Rebalance monthly.
- Variance: `s2 = 261 * sum_i (1-d) d^i (r[t-1-i] - rbar)^2`, `d/(1-d) = 60` days, so d = 60/61. Use s[t-1].
- 2012 paper: position `sign * 40%/s`. 2017 paper: the combined portfolio targets 10% volatility.
- OURS: months = 30, 91, 365 daily bars; 365 replaces 261; long/flat signal = share of the three that are positive.
- Evidence: 67 futures markets, 1880-2016, reported net of estimated costs. Not crypto, and long/short.

### A2. Volatility-normalised MACD trend (Man AHL authors)
Source: Baz, Granger, Harvey, Le Roux, Rattray, "Dissecting Investment Strategies..." (2015), ssrn 2695101. We could
not open the original; the formula is as restated in arXiv 1904.04912 sec. III-A, eq. 4-8 [P for the restatement].
- Pairs (S,L) = (8,24), (16,48), (32,96). EWMA half-life `log(0.5)/log(1 - 1/S)`, i.e. alpha = 1/S.
- `q = (EWMA_S - EWMA_L) / std(price, 63 days)`; `Y = q / std(q, 252 days)`.
- Response `phi(y) = y * exp(-y^2/4) / 0.89`. Signal = phi of the mean of the three `Y` values (corrected by Models against eq. 7-8). It falls after |y| = 1.41.
- OURS: daily bars; clip the mean at 0. Trade only when the target moves by a preset band (suggest 0.05 of equity).
- Evidence: original reports futures and swaps, 1990-2015 [S]. In 1904.04912 Exhibit 8, at only 10 bps cost,
  MACD Sharpe was 0.72, sign-of-return 0.86, long-only 0.63.

### A3. Donchian ensemble with midpoint trailing stop (Concretum / Univ. of St. Gallen)
Source: Zarattini, Pagani, Barbon, "Catching Crypto Trends", SFI paper 25-80, ssrn 5209907. SSRN blocked us;
rules are from the CXO Advisory summary [S].
- Lookbacks n = 5, 10, 20, 30, 60, 90, 150, 250, 360 days, on closes. Long only.
- Enter model n when the close breaks above the n-day highest close.
- Stop = max(yesterday's stop, midpoint of the n-day highest and lowest close). Exit on a close below it.
- Size: 25% / annualised 90-day volatility, capped at 200%. Average the nine models equally. Resize daily.
- OURS: signal = share of the nine models that are long. Channel excludes the current bar. The paper has a
  cost-reducing step, but we could not read its rule, so use the A2 band and label it ours.
- Evidence: closest match to us. Authors tested costs of 0.10%, 0.25%, 0.50% and report net Sharpe above 1.5 on a
  rotating **top-20** universe, 2015 to March 2025. We hold four coins, picked with hindsight. Its sample overlaps
  our development period and the first weeks of our holdout, so it is not independent evidence.

### A4. Dynamic Dependence Network Model, "DDNM" (machine learning; Citadel LLC co-author)
Source: Zhao (Citadel LLC), Xie, West (Duke), arXiv 1606.08339; ASMB 32(3), 2016 [P]. An author's paper, not a Citadel product.
- **Architecture (sec. 3, eq. 5):** one Bayesian dynamic linear regression per series, on daily **log prices**:
  `y_j = c_j + sum_{i<=p_j} phi_ji*y_j[t-i] + (parents' same-day y)*gamma_j + noise`. Parents come only from later series in a fixed order.
- **Learning (App. A, no gradient training).** Per model, features F, state m, C, n, s; discounts delta (state), beta (volatility):
  `a=m; R=C/delta; r=beta*n; f=F'a; q=s+F'RF; e=y-f; A=RF/q; z=(r+e^2/q)/(r+1); m=a+A*e; C=(R-A*A'*q)*z; n=r+1; s=s*z`
- **Label and loss:** next value of y; score = Student-t predictive density (r d.o.f., location f, scale q).
- **Model averaging (sec. 4, eq. 9):** `prob_t ∝ prob_{t-1}^alpha * density_t`, over all parent sets, lags and discounts.
- **Settings (Table 2):** delta and beta each in {0.975, 0.98, 0.985, 0.99, 0.995}; alpha 0.95..1.00 step 0.005 (0.98 is their
  worked example); lags 0..2; parent inclusion prior 0.3; 10,000 simulations; after training drop models with probability < 0.001.
- **Training scheme (sec. 6.1):** 1,489 days training, then 1,490 days sequential test.
- **Portfolio (sec. 5, rule 2, "target constraint"):** 5-day forecast mean f, covariance Q; minimise w'Qw with w'f = 0.5%, sum(w)=1, w>=0.
  Long-only; the 1-day version did much worse than the 5-day version.
- **For us:** 4 series gives 15 parent sets x 3 lags x 25 = 1,125 small regressions, feasible in pure Python.
- OURS: coin order, starting priors (paper leaves them unstated in the parts we read), alpha = 0.98 fixed, cash when no weights reach the
  target, caps 0.25/0.80, rebalance every 5 days.
- Evidence: FX, equity-index, gold and oil data, 2006-2011. **The paper does not deduct trading costs.** High turnover is likely.

### A5. Random Fourier feature ridge timing (machine learning; AQR-affiliated authors)
Source: Kelly (Yale, AQR), Malamud (EPFL, AQR consultant), Zhou, "The Virtue of Complexity in Return Prediction",
J. Finance 79(1), 2024, sec. V.A-C, pp. 487-490, eq. 20 [P]. The article is CC BY-NC-ND; write our own code.
- **Inputs:** 15 monthly predictors (Goyal-Welch macro set plus lagged market return), each divided by its expanding-window
  standard deviation, 36 months minimum. **Label:** next-month excess return / trailing 12-month volatility (uncentred).
- **Features:** `[sin(g*w_i'G), cos(g*w_i'G)]`, w_i ~ N(0, I), g = 2, P = 12,000 features (6,000 draws). Scale each by its
  standard deviation inside the training window. No intercept.
- **Loss and training:** ridge, `beta = (zI + S'S/T)^-1 * S'R/T` (rows of S are months), z = 1000, rolling T = 12 (also 60, 120).
  Position = forecast. They average over 1,000 random draws.
- **Cheap equivalent:** `forecast = (1/T) * k'(zI + K/T)^-1 R`, with K = SS' (T x T) and k = S*s_now. Only a 12 x 12 solve.
- OURS: their macro inputs do not exist for us. Fixed replacement list: returns over 1, 3, 6, 12 months; 1- and 3-month volatility;
  volume change; 30-day mean funding. Few fixed-seed draws. Long when forecast > 0, common size mapping.
- **Main criticism:** Nagel (BFI WP 2025-104) shows that with short windows this is mechanically a volatility-timed momentum rule, not
  learning. Expect high overlap with A1. Only 48 development months, so statistical power is poor. No trading costs deducted in the parts we read.

Suggested order: A1, A2, A3, then A4, A5. A1-A3 are close relatives, not three independent bets.

## 3. (b) Would need downloads: for the user to approve

Nothing has been downloaded. Sizes are from the Hugging Face and PyPI APIs. All have Windows files for Python 3.14 unless noted.

| | What | Source and size | Packages | Leakage |
|---|---|---|---|---|
| B1 | **LightGBM**, trained by us on our own features | PyPI `lightgbm` 1.4 MB (MIT); numpy 12.7 MB, scipy 37.4 MB (BSD family) | those three | None if trained walk-forward. No pretrained weights |
| B2 | **FinText yearly checkpoints**, finance-trained Chronos with one model per year 2000-2023 | `FinText/Chronos_Tiny_2020_Global`, 33.6 MB each (Apache-2.0); three or four years needed | torch 132 MB, transformers, chronos-forecasting 0.2 MB, others | **Best design here:** use the 2020 model for 2021, and so on. Card says "up to the year"; exact cut-off date [U] |
| B3 | **Kronos-small** + tokenizer, candle model whose data include Binance | `NeoQuasar/Kronos-small` 99.0 MB, `Kronos-Tokenizer-base` 15.8 MB (MIT) | torch 132 MB, pandas pinned 2.2.2, others | **Trained to June 2024.** 2021 to mid-2024 is contaminated; July 2024 on is after the cut-off |

- B1 is the first choice: G-Research says the top three in its crypto contest all used LightGBM. That contest scored
  short-horizon return forecasts, not trading profit after costs.
- B2: its paper (arXiv 2511.18578) is on daily **stock** returns; net Sharpe "falls sharply" with costs. Crypto use is untested.
- B3: pandas 2.2.2 has no Python 3.14 build, so it needs a separate older Python or changed pins. It also needs repo code.
- CPU is probably enough for all three at our sizes [U]. B2 and B3 need a lead decision on gate rule 6 first.

## 4. (c) What to avoid, and why

1. **Backtesting pretrained models inside their training period** (Kronos before July 2024; Chronos-3 before 2025-01-16, which is all of
   development and the first two weeks of the holdout). Chronos-2, Bolt and TimesFM 2.5: no complete cut-off found.
2. **TimesFM 3.0, Moirai 1.x/2.0 weights:** non-commercial licences. TiRex: custom licence with a EUR 100m revenue clause.
3. **Copying GPL/LGPL code** (Freqtrade and its strategies, pysystemtrade, NautilusTrader): outside our contract's licence rule.
4. **mlfinlab** (proprietary), **vectorbt** (Commons Clause), unlicensed Alpha101 repos.
5. **WorldQuant's 101 alphas as a strategy:** stock-ranking signals, 0.6-6.4 day holding, figures exclude costs. Four coins cannot be ranked usefully.
6. **Kaggle competition data:** "Competition Use only" for G-Research, DRW, Jane Street and Optiver. Do not use or republish it.
7. **LLM trading agents** (TradingAgents, ai-hedge-fund): the language model may remember the test years. FinRL: research framework, seed-sensitive [U].
8. **Anything order-book or minute-scale,** and Hummingbot-style market making: 60 bps round trip removes the point.
9. **Deep Momentum LSTM as published:** unregularised Sharpe was -5.3 at 10 bps.
10. **Headline crypto trend results without costs,** e.g. arXiv 2009.12155 (255% a year) assumes negligible fees and tunes windows in sample.

## 5. Tools, models and datasets checked

Licence read from the repo or card. "OK" = commercial use and redistribution allowed with notice.

| Item | Released by | What it is | Licence | Fit for us |
|---|---|---|---|---|
| [Qlib](https://github.com/microsoft/qlib) | Microsoft (not a trading firm) | ML research platform with model zoo; benchmarks on China stocks | MIT, OK | Platform too heavy; ideas only |
| [FinRL](https://github.com/AI4Finance-Foundation/FinRL) | AI4Finance (community) | Reinforcement-learning framework | MIT, OK | Poor |
| [Kronos](https://github.com/shiyu-coder/Kronos) | Research authors, no trading firm named | Pretrained candle model, 4.1M-102M params; "large" not released | MIT, OK | B3 |
| [Chronos-3](https://huggingface.co/amazon/chronos-3-tiny) | Amazon | General forecaster, 25M-1.5B, 49.5 MB-3.02 GB; base/large need GPU | Apache-2.0, OK | Leaks development; no market prices seen in the source rows we read (list only partly read) |
| [Chronos-2](https://huggingface.co/amazon/chronos-2) / Bolt | Amazon | 120M, 478 MB / Bolt-tiny 34.6 MB | Apache-2.0, OK | Cut-off [U] |
| [TimesFM 2.5](https://huggingface.co/google/timesfm-2.5-200m-pytorch) | Google | General forecaster, 231M, 925 MB | Apache-2.0, OK | Partial cut-offs: Trends end 2022, Wikipedia Nov 2023, rest [U] |
| [TimesFM 3.0](https://github.com/google-research/timesfm) | Google | General forecaster, 331M, 1.32 GB | Weights **non-commercial, non-production** | Avoid |
| [Moirai](https://github.com/SalesforceAIResearch/uni2ts) | Salesforce | General forecaster, 2.0-small 11.4M, 45.6 MB | Code Apache-2.0; weights **CC BY-NC 4.0** | Avoid |
| [TiRex](https://huggingface.co/NX-AI/TiRex) | NX-AI | General forecaster, 141 MB | Custom NXAI licence | Avoid |
| [Toto](https://huggingface.co/Datadog/Toto-Open-Base-1.0) / [Granite TTM r2](https://huggingface.co/ibm-granite/granite-timeseries-ttm-r2) | Datadog / IBM | General forecasters, 605 MB / 3.2 MB | Apache-2.0, OK | No finance evidence found; cut-off [U] |
| [Hummingbot](https://github.com/hummingbot/hummingbot) | Hummingbot | Market-making bot; sample MACD/Bollinger, Supertrend | Apache-2.0, OK | Infrastructure; samples default to minutes |
| [Freqtrade](https://github.com/freqtrade/freqtrade) + strategies | Community | Crypto bot; strategies "for educational purposes only" | GPL-3.0 (copyleft) | Do not copy code |
| [NautilusTrader](https://github.com/nautechsystems/nautilus_trader) | Nautech | Trading/backtest engine | LGPL-3.0 | Infrastructure |
| [Lean](https://github.com/QuantConnect/Lean) / [gs-quant](https://github.com/goldmansachs/gs-quant) | QuantConnect / Goldman Sachs | Engine / toolkit | Apache-2.0, OK | Infrastructure |
| [101 Formulaic Alphas](https://arxiv.org/abs/1601.00991) | Paper, with WorldQuant's "express permission" | 101 stock signals | Formulas "proprietary to WorldQuant"; no open licence found | Avoid |
| [AQR datasets](https://www.aqr.com/Insights/Datasets) | AQR | Monthly factor returns, mostly equity; updated Oct-Nov 2026 | Terms not checked [U] | No crypto; reference only |
| [Binance public data](https://github.com/binance/binance-public-data) | Binance (exchange) | Price and funding files | Own terms document, not reviewed [U] | Data team should check redistribution |

**Independent evidence on foundation models [P]**
- arXiv 2611.12141 (preregistered; Kronos, Chronos-Bolt, Chronos-2, TimesFM 2.5, Moirai 2.0, TiRex; NQ and ES futures): 0 of 160
  intraday cells beat "no change". Kronos's daily NQ signal had information coefficient +0.116, yet earned less than always long, and vanished in
  the later sample.
- arXiv 2511.18578: ready-made Chronos and TimesFM gave unreliable value on daily stock returns; costs cut Sharpe sharply.
- arXiv 2606.27100 (five US stocks): gains over a random walk "sparse and small"; not a trading test.
- We found no independent Kronos test on crypto after costs. Its own backtest is on Chinese stocks. On crypto its paper shows
  information coefficients of about 0.005-0.04 (table layout garbled), without a crypto trading result.

## 6. Firm by firm: machine-learning models

**Where we looked for every firm:** Crossref affiliation search (three topic queries each) and web search. **Where one exists**, the GitHub organisation;
for some, Hugging Face. OpenAlex was rate-limited. "Nothing found" means nothing found there, not proof of absence. Papers
often omit employers, and individual authors' papers do not mean the firm trades the model.

| Firm | Found | Predicts / inputs | Rebuildable? | Licence | Verdict |
|---|---|---|---|---|---|
| **Citadel LLC** | DDNM paper, co-author employed there (A4) | Daily prices of 13 assets; price only | **Yes** | Author copy for non-commercial use; own code | **BUILD** (A4) |
| **AQR** | Virtue of Complexity (A5) | Monthly market return; macro inputs | **Yes**, inputs replaced | CC BY-NC-ND article | **BUILD** (A5, adapted) |
| AQR | Time-series momentum (A1); not ML | Trend; prices | **Yes** | Journal copyright; own code | **BUILD** (A1) |
| AQR | Empirical Asset Pricing via ML; Autoencoder Asset Pricing; Re-Imag(in)ing Price Trends (CNN); ML and the Implementable Efficient Frontier | Cross-section of thousands of stocks | Papers detailed, not reviewed in full | Journal terms | NEEDS DATA (also GPU for CNN) |
| **Man AHL / Man Group** | MACD trend (A2); not ML | Trend; prices | **Yes**, via restatement | Own code | **BUILD** (A2) |
| Man Group | "In Crypto We Trend" (2024): 50/200-day crossover and breakouts, best around 10-15 coins | Crypto trend | Partly; costs not given | Copyright | Evidence for A1-A3; our 4 coins are below that range |
| **Oxford-Man Institute** (funded by Man; university authors, *not* Man AHL) | Deep Momentum Networks, 1904.04912; follow-ups | Position, daily futures prices | **Yes** | arXiv; follow-up code MIT | **BUILD** (linear version, 6.1); LSTM NEEDS DOWNLOAD |
| Oxford-Man (one author also lists Man) | JAX-LOB, order-book simulator | Simulator | n/a | [U] | NEEDS DATA / NOT A TRADING MODEL |
| **CFM** | Two Centuries of Trend Following, 1404.3274; not ML | Trend; monthly prices | **Yes** | arXiv; own code | **BUILD** (6.2) |
| CFM | ENS data challenges: US stock direction from 5-minute returns | Intraday | Benchmark only outlined | Login terms | NEEDS DATA |
| **Two Sigma** | GMM regime article (2021): 4 clusters on 17 in-house factors | Market regime; says it "is not predictive" | No: factor data and fit details missing | Copyright | NEEDS DATA |
| Two Sigma | Modeling Momentum and Reversals (Risks, 2022), one author | Theory of stock vs industry returns; not ML | Theory | CC BY 4.0 | NOT A TRADING MODEL |
| Two Sigma | Kaggle 2016/17 and news 2018 contests; repos (beakerx, flint) | Contest / tooling | No own model found | Rules not read [U]; Apache-2.0 | NEEDS DATA |
| **Jane Street** | Kaggle 2021 and 2024-25 contests; OCaml tooling; Hugging Face puzzle models ("dormant-model") | Anonymised features | No own model | Data competition-only; tooling MIT | NEEDS DATA; rest NOT A TRADING MODEL |
| **Hudson River Trading** | 2022 blog: transformer + VAE on order book; GPT-style model on many instruments' returns | Future book / returns | **No:** size, features, loss, training all omitted | Copyright | NEEDS DATA |
| **Optiver** | Kaggle: Realized Volatility 2021 [U], Trading at the Close 2023; tooling | Closing-auction moves from order books | No own model | Data competition-only | NEEDS DATA |
| **Jump Trading** | NeurIPS 2026 intro slides; staff papers on unrelated ML; infra tools | Nothing about a model | No | n/a | NOT A TRADING MODEL |
| **G-Research** | Kaggle Crypto Forecasting 2021-22; tooling | Short-horizon returns, 14 coins, minute bars | Winners' "LightGBM + features" only | Data competition-only; tooling Apache-2.0 | NEEDS DATA |
| **DRW** | Kaggle Crypto Market Prediction 2025; one 2003 "physics models of markets" chapter (not read) | Short-term crypto moves, market features | No own model | Data competition-only | NEEDS DATA |
| **WorldQuant** | 101 alphas; not ML. Book *Finding Alphas* has an ML chapter [S] | Stock ranks | Formulas yes | Proprietary | NEEDS DATA |
| **XTX Markets** | TernFS file system [S]; Bank of Canada slides on AI (not readable by us) | n/a | No | [U] | NOT A TRADING MODEL |
| **Winton** | Kaggle Stock Market Challenge 2015 [S]; co-author of a general classifier-evaluation chapter | Intraday to 2-day stock returns | No own model | [U] | NEEDS DATA |
| **Millennium** | Distributionally robust end-to-end portfolio (2023), Costa + Columbia | Portfolio weights | Not read in full | Journal | NEEDS DOWNLOAD (likely, [U]) |
| **IMC** | Tooling and training repos | n/a | No | mixed | Nothing public found |
| **Citadel Securities** | Staff papers on unrelated ML; co-author of a textbook, *Intro to ML in Quantitative Finance* | n/a | No model | n/a | Nothing public found |
| **D. E. Shaw** | Hits are mostly D. E. Shaw *Research* (chemistry, computing) | n/a | No | n/a | Nothing public found |
| **SIG (Susquehanna)** | One 2017 electricity-demand paper | Power demand | n/a | n/a | NOT A TRADING MODEL |
| **Qube, Squarepoint, Tower** | Papers on impact, volatility theory, statistics | Execution / theory | Not reviewed | Journal | NOT A TRADING MODEL |
| **Point72** | One convertible-bond pricing paper | Pricing | n/a | Journal | NOT A TRADING MODEL |
| **Virtu, Renaissance, Flow Traders** | None | n/a | n/a | n/a | Nothing public found |
| **Ubiquant** | Kaggle Market Prediction [S]; general LLM and RL papers | Stock returns | No own model | [U] | NEEDS DATA |

**Contest winners are entrants, not the firm.** Jane Street 2021: top entry reported as XGBoost plus a supervised autoencoder-MLP [S].
G-Research: top three used LightGBM [P, firm's own post]. Kaggle rules make *publicly shared* code open-source licensed, but check each
repo's licence. We did not read winners' code. The rules pages we read were DRW, G-Research, Jane Street 2024-25 and Optiver 2023.

### 6.1 Reserve BUILD: linear Deep Momentum Network (Oxford-Man)
arXiv 1904.04912, sec. III-B, IV-A, V-B/C, VI-A, appendix, Exhibit 9 [P].
- Architecture: `X = tanh(w'u + b)` (eq. 17). Eight inputs: returns over 1 day, 1, 3, 6 and 12 months, each / (daily vol * sqrt(days)); three
  A2 `Y` values, plus the same features for the previous 5 days. Winsorise at 5 EWM standard deviations, 252-day half-life.
- Loss: minus annualised Sharpe of `X * (15%/vol) * next-day return` (eq. 16) plus L1 on w (eq. 18). Vol: 60-day-span EW standard deviation.
  For costs, train on returns net of cost times the change in X/vol (sec. VI-A).
- Training: Adam, at most 100 epochs, last 10% of the block for validation, stop after 25 epochs without gain, 50 random searches,
  retrain every 5 years on an expanding window.
- Search grid: minibatch 256-2048; learning rate 1e-5 to 1; gradient norm 1e-4 to 10; L1 1e-5 to 0.1. (Table layout was garbled; confirm in the PDF.)
- Warnings: the linear Sharpe model did **worse** than the simple trend rules before costs in Exhibit 2. A 50-trial search must be counted in our deflated Sharpe.

### 6.2 Reserve BUILD: CFM trend rule
arXiv 1404.3274, sec. 2.1, eq. 1-2 [P]. Monthly closes. `s = (p[t-1] - EMA_n(p)) / sigma`, with the average excluding the current price and
sigma = EMA of absolute monthly price changes, same n; n = 5 months. Position sign(s)/sigma. Costs are explicitly excluded.
OURS: long when s > 0, common mapping. Very close to A1, so it adds a trial but little diversity.

## 7. Limits of this report
- Not opened: original texts of A2 (Man AHL) and A3 (Concretum), Han-Kang-Ryu on crypto momentum under realistic costs, and the CTREND crypto factor
  paper's body. The Han-Kang-Ryu abstract [S] warns that many significant momentum returns become insignificant profits after costs.
- PDF text extraction loses some symbols and table layout. Models team: check equations in A4, A5 and 6.1 against the PDFs.
- Licence notes are our reading of the files, not legal advice.
- Holdout data were not loaded. Some papers cited cover 2025, so their conclusions may indirectly inform choices.

## 8. Main links
[MOP 2012](https://fairmodel.econ.yale.edu/ec439/jpde.pdf) ·
[Hurst 2017](https://fairmodel.econ.yale.edu/ec439/hurst.pdf) ·
[Baz 2015](https://ssrn.com/abstract=2695101) ·
[Deep Momentum](https://arxiv.org/abs/1904.04912) ·
[momentum-transformer code, MIT](https://github.com/kieranjwood/trading-momentum-transformer) ·
[Crypto Trends](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=5209907) ·
[CXO summary](https://www.cxoadvisory.com/technical-trading/crypto-asset-trend-following-strategies/) ·
[DDNM](https://arxiv.org/abs/1606.08339) ·
[Virtue of Complexity](https://doi.org/10.1111/jofi.13298) ·
[Nagel critique](https://bfi.uchicago.edu/wp-content/uploads/2025/08/BFI_WP_2025-104.pdf) ·
[CFM](https://arxiv.org/abs/1404.3274) ·
[Man crypto](https://www.man.com/insights/in-crypto-we-trend) ·
[Two Sigma GMM](https://www.twosigma.com/articles/a-machine-learning-approach-to-regime-modeling) ·
[HRT blog](https://www.hudsonrivertrading.com/hrtbeat/intern-spotlight-2022-hrt-ai-labs-summer-projects/) ·
[Kronos paper](https://arxiv.org/abs/2508.02739) ·
[Foundation-model test](https://arxiv.org/abs/2611.12141) ·
[Finance re-visit](https://arxiv.org/abs/2511.18578) ·
[FinText models](https://huggingface.co/FinText) ·
[G-Research wrap-up](https://www.gresearch.com/news/wrapping-up-the-g-research-crypto-forecasting-competition/) ·
[G-Research rules](https://www.kaggle.com/competitions/g-research-crypto-forecasting/rules) ·
[DRW rules](https://www.kaggle.com/competitions/drw-crypto-market-prediction/rules)
