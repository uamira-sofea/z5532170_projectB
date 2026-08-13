# Prompt log — Finance-extended sentiment model

## What I wanted

Test whether a transparent finance vocabulary can reduce false-neutral VADER
classifications and improve the investable sentiment signal without using the
2023 holdout for model selection.

## Prompt(s)

"Develop a transparent finance-extended VADER model for the equity headlines.
Use a short, auditable lexicon of finance terms with stable sentiment direction,
exclude context-dependent expressions, and preserve headline casing,
punctuation and negation. Compare the extension with plain VADER at headline
level, report changes in neutral classifications, select each model's tilt
settings using 2021–2022 only, and evaluate the frozen specifications on the
untouched 2023 holdout after 25-basis-point turnover costs."

## What the assistant produced

The assistant added a 24-term finance lexicon, headline-level model-comparison
statistics, separate discovery grids for plain and finance-extended VADER, and
a 2023 cost-adjusted holdout table. The lexicon and all evaluation results are
saved as precomputed CSV artifacts for independent inspection.

## What was wrong or risky

Many finance words are context dependent: a rate "cut" can be positive, while a
dividend "cut" is negative. An unrestricted AI-generated vocabulary would
therefore create arbitrary scores and overstate originality. Selecting the
lexicon or tilt after viewing 2023 would also contaminate the holdout.

## What I changed and why

Ambiguous terms such as "cut" and "raise" were excluded, and the retained terms
were limited to expressions with a comparatively stable direction in market
headlines. Finance VADER reduces the neutral share from 48.85% to 46.71% and
changes 4.78% of scores. Its discovery-selected 21-session, `k = 1`, `+0.50`
specification records a 2023 net Sharpe ratio of 0.159 after 25-basis-point
turnover costs, compared with 0.021 for plain VADER. This one-year improvement
is reported as holdout evidence, not proof of a persistent forecasting edge.
