# Risk: the approval gate

Simulated money only. Risk decides which models the paper account may trade. The rules were
fixed in lab/CONTRACT.md before any result was seen. "Nothing passed" is a valid outcome.

## The six rules
Measured on bars from 2025-01-01 to the last complete UTC day, after a 25 bps fee and 5 bps
slippage on every fill. A model must pass all six.

1. It made money, and its Sharpe ratio is above 0.5.
2. Its worst fall from a peak is under 20%, measured on bar closes.
3. Its Sharpe is higher than equal-weight buy and hold kept at the model's own average exposure.
4. It still made money with all costs doubled.
5. It does not use the future. Removing later bars must not change an earlier decision, and a
   second run in the same process must make the same decisions as the first.
6. On the 2021-2024 development period, its deflated Sharpe probability is at least 0.90,
   counting every variant in TRIAL_LOG.

The report also shows each model with the paper account's halts (3% daily loss, 10% drawdown).
That section is information only and cannot change a verdict.

## How to run it
    python -m lab.risk_gate --rehearse
Applies the same steps to 2023-2024 and prints a digest. It uses a temporary folder with copies
of the pre-2025 price files, so it cannot read later ones. It can be repeated. Its window lies
inside the period the models were compared on, so passing the rehearsal means little.

    python -m lab.risk_gate --final --reason "why" --frozen DIGEST
Opens the holdout once, for every registered model. `--frozen` is optional but recommended: it
refuses to run unless the code, trial count and settings are those the rehearsal used.

- Creating lab/holdout_log.jsonl is what opens the holdout. If that file, the report or the
  approval file exists, the gate refuses to run.
- If anything frozen changes before the opening, nothing is opened. If it changes after, the
  run counts as crashed.
- A model that raises an error is rejected and the others continue.
- After a crash, the log keeps the opening, the report says where it stopped, partial verdicts
  are void, and no approval file is written. There is no automatic retry: people decide what a
  half-seen holdout is still worth.
- Fill the price cache just before the run (`python -m lab.data` prints counts only). A failed
  download after the opening still uses up the single run.

Files: lab/holdout_log.jsonl, lab/holdout_report.json, lab/approved.json.

## Review findings (before the holdout was opened)
All figures use bars before 2025.

| # | Severity | Finding | Suggested fix |
|---|---|---|---|
| 1 | High | **The 365-day warm-up tests a different model from the one the paper account would run**, which loads history from 2021. Over 2023-2024, `dmn_linear_sharpe` returned +14.0% with the warm-up (idle for its first year) and -1.6% with history from 2021. `vol_managed`: 167% against 285%. `voc_rff_ridge` sat idle for its first 11 months. | **Fixed 2026-12-26**, before opening: the gate and contract now use history from 2021-01-01. |
| 2 | Medium | **An approval does not cover lab/models/__init__.py.** A setting changed there, or from any other file, leaves `book.code_hash` unchanged, so an altered model would still trade. The gate catches this up to publication; the book does not catch it afterwards. | **Fixed 2026-12-26:** the hash now covers the settings of the model's modules, classes and instance as loaded. |
| 3 | Medium | **`check_lookahead` misses a model that remembers bars in class or module memory.** A test cheat passed it while returning 240% on its second run. | Fixed inside the gate by the second-run comparison in rule 5. |
| 4 | Medium | **Rule 6 depends on the other models.** Its variance term is the spread of all models' Sharpes. In a simplified 12-trial calculation, a 1.43 Sharpe scored 0.88 beside seven good models and 0.23 beside seven bad ones. | None. It does not bite today: with the 11 registered models the spread is below the formula's floor. Recheck if models are added. |
| 5 | Medium | **The gate will reject many good models.** With 12 trials, a model needs a development Sharpe near 1.47. By a normal approximation of rule 6 and the Sharpe half of rule 1, a true Sharpe of 1.0 passes both about 13% of the time, and zero skill almost never. | None. A rejection is not proof that a model is worthless. |
| 6 | Medium | **The halts can dominate paper results** and are absent from the backtest. | Read the halts section of the report. |
| 7 | Low | **Drawdown is measured on closes.** `tsmom_12m` over 2023-2024: 19.6% on closes, up to 24.3% if all coins hit their lows together. | State it beside rule 2 results. |
| 8 | Low | **The paper account skips trades under 2% of equity**; the backtest also trades moves over a tenth of the target. Results were close (Donchian 50.5% against 48.9%), but the gap grows as capital is split between models. | Use one trading band in both. |
| 9 | Low | **The holdout lock covers the backtester only.** `lab.data.load` will return 2025 bars to anyone, and TRIAL_LOG relies on honest entries. | None; it rests on discipline. |

Checked and found sound: decisions use closed bars and fill at the next open; fees and slippage
are charged on every fill; Sharpe is annualised for 365 days; the deflated Sharpe formula;
matched buy and hold runs through the same engine and costs; training labels end before the
decision; daily bars for 2020-2024 have no gaps or bad bars once each coin is listed.

## Rehearsal (pre-2025 bars, 11 models, 11 trials)
All 11 models were rejected, and all 11 failed rule 6. The closest were `donchian_ensemble`
(0.897), `xsmom_3w` (0.891) and `cfm_trend_5m` (0.862). Rule 6 uses development data only, so
with these models, trial count and settings the final run cannot approve anything, whatever the
holdout shows. Rule 5 passed for all.
Repeated on 2026-12-26 with findings 1 and 2 fixed: again all 11 were rejected and all failed
rule 6. Ten failed rule 3 in the rehearsal window; `vol_managed` passed it but failed rule 2.

The run took about five minutes. With the halts applied and nobody resuming, `tsmom_12m` went
from +107.5% to between -10.2% and -11.3%.

## Final results
Not run yet.
