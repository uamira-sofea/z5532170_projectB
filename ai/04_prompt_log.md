# Prompt log — Coverage-aware sentiment holdout

## What I wanted

Extend the equity sentiment strategy into an investability-aware fund and
evaluate it on a genuinely unseen 2023 sample, while correcting weaknesses in
the existing sentiment and cryptocurrency backtest pipelines.

## Prompt(s)

"Develop a coverage-aware and transaction-cost-aware equity sentiment fund.
Use 2021–2022 exclusively for model and hyperparameter selection, freeze the
selected specification, and reserve 2023 as a genuine holdout period. Report
turnover and performance under 0, 10, 25, and 50 basis-point transaction-cost
assumptions. In addition, correct the sentiment pipeline so that individual
headlines are scored before ticker-day aggregation and signals are lagged to
the next equity trading session, and correct crypto-only portfolio tests to use
their native seven-day calendar with 365-day estimation and annualisation. Add
the resulting evidence to the Streamlit application and Part B report."

## What the assistant produced

The assistant implemented article-level VADER scoring, a complete-market-
calendar lag, and native-calendar crypto backtests. It added rolling ticker and
sector standardisation, article-count confidence `n / (n + k)`, sector
shrinkage, signed exponential tilting, capped-simplex constraint projection,
one-way turnover, and proportional cost deductions. A discovery grid selected
the rolling window, shrinkage parameter, and tilt strength using only
2021–2022 net Sharpe at 25 basis points; the frozen model was then evaluated on
2023. The app, tables, figures, Word report, and PDF were rebuilt around the
holdout evidence.

## What was wrong or risky

The previous implementation scored a concatenated ticker-day headline string,
although VADER is nonlinear and the brief requires article-level scoring before
averaging. Its group-wise row shift moved a score to the next observed news row
rather than the next market session. Crypto-only funds were also evaluated on
the equity calendar and annualised at 252 days. More generally, selecting and
evaluating a sentiment tilt on the same period would overstate credibility, and
ignoring turnover would overstate investable returns. The final 2023 holdout is
only one year, so its modest improvement is evidence rather than proof of a
persistent anomaly.

## What I changed and why

The selected coverage-aware specification uses a 63-session window, `k = 5`,
and a `-0.50` contrarian tilt. At 25 basis points, its untouched 2023 annualised
return is 0.22%, Sharpe ratio is 0.021, and maximum drawdown is -10.06%, compared
with -0.17%, -0.016, and -10.71% for the base minimum-variance fund. Annualised
turnover is 234%, so the report and app retain all four cost scenarios and make
the implementation trade-off explicit. Twenty-two tests, the reproducible data
build, report rendering, and the hand-in checks were used to verify the result.
