# NexusFunds Part B assistant instructions

Read `PROJECT_BRIEF.md`, `context/`, and the Part A project at
`../z5532170_projectA/` before changing the analysis.

- Preserve the Part A calendar rules: calculate crypto returns on its native
  calendar before selecting equity decision dates; cap the sample at 2023-12-31.
- Every backtest must be walk-forward. Estimate weights from past observations
  only, rebalance monthly, and record the first live date and estimation window.
- Use long-only, fully invested weights. State the zero risk-free rate and zero
  transaction-cost assumptions and report turnover as a limitation.
- Lag headline sentiment by at least one trading day. Preserve casing,
  punctuation, negation, and raw headline text for VADER.
- The deployed app reads committed CSVs from `results/`; it must not download raw
  data, run NLTK, optimise portfolios, or backtest at runtime.
- Never commit raw Parquet/source data. Keep reproducible model code in `src/`,
  orchestration in `scripts/`, tests in `tests/`, and outputs in `results/`.
- Treat generated prose as a draft. Verify every numerical statement against
  `results/`, record material AI assistance under `ai/`, and rewrite economic
  interpretation in the student's own words before submission.
- Do not create or update files under `ai/` unless the student explicitly says
  it is okay for that specific log entry.
