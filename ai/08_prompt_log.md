# Prompt log — Covariance-shrinkage robustness

## What I wanted

Test whether minimum-variance performance and portfolio stability depend on a
noisy sample covariance matrix.

## Prompt(s)

"Implement a Ledoit–Wolf identity-shrinkage covariance estimator without adding
a runtime deployment dependency. Re-run each minimum-variance family using the
same walk-forward dates, windows, long-only constraints and 20% asset cap.
Compare sample and shrinkage covariance using out-of-sample return, volatility,
Sharpe ratio, maximum drawdown, annualised turnover, effective number of
holdings and average largest weight. Treat the exercise as a robustness test,
not a tuned model-selection contest."

## What the assistant produced

The assistant added a locally implemented shrinkage estimator, three separately
labelled minimum-variance-shrinkage tracks, portfolio-stability diagnostics and
a precomputed robustness table for the app and report.

## What was wrong or risky

Adding a new covariance estimator only after observing that it improves one
family would create selection bias. Shrinkage can also reduce estimation noise
without improving returns, so performance alone is an incomplete evaluation.

## What I changed and why

The comparison covers all three asset families and reports concentration and
turnover alongside performance. For the combined fund, shrinkage raises the
out-of-sample Sharpe ratio from 0.443 to 0.503, reduces annualised turnover from
168.0% to 152.8%, increases effective holdings from 9.9 to 12.1, and reduces
the average largest weight from 17.3% to 15.1%. Crypto shrinkage instead lowers
Sharpe from 0.806 to 0.776, which is retained as an informative negative result.
