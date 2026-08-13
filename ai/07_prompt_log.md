# Prompt log — Maximum-Sharpe fund family

## What I wanted

Complete the baseline fund menu by adding maximum-Sharpe portfolios for the
equity, cryptocurrency and combined asset families.

## Prompt(s)

"Add long-only, fully invested maximum-Sharpe portfolios for the equity,
cryptocurrency and combined universes. Estimate expected returns and covariance
using only the preceding walk-forward window, assume a zero risk-free rate,
rebalance monthly, retain the existing 20% asset cap and native cryptocurrency
calendar, and present the three new funds as baseline comparators rather than
selected winners."

## What the assistant produced

The optimiser minimises the negative estimated Sharpe ratio using SciPy SLSQP,
with non-negative bounds, a fully invested constraint and the existing
concentration cap. The reproducible build now generates all twelve baseline
family-method baseline combinations and exposes the new funds in comparison,
fact-sheet and allocation views.

## What was wrong or risky

Maximum-Sharpe weights depend on noisy sample mean returns and can appear
precise despite substantial estimation error. It would be misleading to tune
windows or suppress weak outcomes after seeing the complete test sample.

## What I changed and why

The implementation uses exactly the same predeclared walk-forward windows and
constraints as the other fund methods. No extra parameter search was performed.
The resulting Sharpe ratios are 0.360 for equities, 0.358 for cryptocurrency
and 0.689 for the combined fund, demonstrating that the method does not
automatically dominate simpler risk-based portfolios.
