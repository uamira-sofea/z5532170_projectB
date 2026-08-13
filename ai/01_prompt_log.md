# Prompt log — Long-only risk parity

## What I wanted

Implement a long-only risk-parity portfolio optimiser whose weights are fully
invested and whose assets make equal contributions to portfolio risk.

## Prompt(s)

"Implement a long-only risk-parity allocation using
`scipy.optimize.minimize`. The solution must equalise asset-level risk
contributions, prohibit short positions, and constrain the portfolio weights
to sum to one."

## What the assistant produced

The assistant added explicit `risk_parity_weights()` and
`risk_contributions()` functions to `src/portfolios.py`. The optimiser uses
SciPy's SLSQP method, non-negative bounds, a fully-invested equality constraint,
and an objective that minimises deviations from equal variance-contribution
shares. It also added covariance validation, optimisation failure handling, an
optional maximum-weight constraint, and focused tests.

## What was wrong or risky

Risk-parity optimisation can silently return infeasible or poorly converged
weights if the covariance matrix, bounds, or solver result are not checked. A
maximum-weight constraint can also prevent exact equal-risk contributions when
it binds.

## What I changed and why

The generated implementation was retained after checking that weights are
non-negative, sum to one, and produce equal risk-contribution shares on a known
covariance matrix. The Part B outputs were rebuilt so the saved results match
the implementation. Seven tests, Ruff, and all 22 hand-in checks passed.
