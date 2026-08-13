# Prompt log — Rebalance-date sentiment tilt

## What I wanted

Apply the available sector or ticker sentiment signal to optimiser weights at
each portfolio rebalance.

## Prompt(s)

"At each portfolio rebalance, adjust the optimiser-derived weights using the
sector- or ticker-level sentiment signal available on that rebalance date.
Preserve the long-only, fully invested portfolio constraints and ensure that
the procedure does not introduce look-ahead bias."

## What the assistant produced

The assistant revised `apply_sentiment()` so every rebalance uses only the
lagged sentiment signal recorded on that exact rebalance date. A ticker's own
signal takes priority. When the ticker signal is missing, the rule uses the
equal-ticker mean for its sector on the same date; when neither signal exists,
the multiplier is neutral. An exponential tilt preserves non-negative weights,
and renormalisation keeps the portfolio fully invested.

## What was wrong or risky

The earlier implementation selected the last row in the sentiment matrix on or
before the rebalance. That row could be a different date and could contain
missing values for many tickers. Using stale or inconsistently dated scores
would weaken the interpretation of the overlay. The revised rule still depends
on the upstream signal being lagged before the rebalance date, and a sentiment
tilt can move holdings away from the optimiser's original concentration limit.

## What I changed and why

The exact-date rule was retained after tests confirmed that it ignores a prior
day's conflicting score, prefers ticker sentiment, falls back to same-day sector
sentiment, assigns a neutral multiplier when both are unavailable, preserves
long-only weights, and keeps weights summing to one. The rebuilt sentiment-tilt
fund has an annualised return of 5.73%, annualised volatility of 12.73%, a
Sharpe ratio of 0.450, and a maximum drawdown of -15.38%. Nine tests, Ruff, and
all 22 hand-in checks passed.
