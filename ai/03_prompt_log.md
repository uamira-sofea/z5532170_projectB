# Prompt log — Streamlit investment application

## What I wanted

Build the customer-facing NexusFunds Streamlit application around the required
fund comparison, fact-sheet, allocation, and sector sentiment workflows.

## Prompt(s)

"Develop a deployment-ready Streamlit application for NexusFunds using the
precomputed Part B artifacts. The application must provide: (1) an interactive
fund-selection and comparison interface; (2) a complete fact sheet for each
fund, including performance, downside risk, and current target holdings; (3) an
allocation tool that combines selected funds over their common out-of-sample
period; and (4) an equity-sector sentiment dashboard with clear date, coverage,
and methodology context. Ensure that the deployed application performs no raw
data downloads, portfolio optimisation, backtesting, or sentiment scoring at
runtime."

## What the assistant produced

The assistant audited and rebuilt `streamlit_app.py` as a four-view investor
dashboard. It added URL-shareable, lazily rendered navigation; typed performance
and holdings tables; Plotly time-series charts; CSV downloads; common-period
allocation calculations; current sentiment date and coverage fields; and
client-facing method and risk explanations. Pure app calculations were moved to
`src/app_data.py`. The Part B build now saves the sentiment-tilt fund's target
holdings so every fund has a complete fact sheet.

## What was wrong or risky

The earlier prototype eagerly rendered every tab, exposed raw dataframe column
names, used native charts with limited inspection controls, and treated missing
pre-inception fund returns as zero in the allocation view. It also omitted
current holdings for the sentiment-tilt fund and did not show the sentiment
index's latest date or coverage. These issues could mislead allocation results,
weaken the investor journey, or leave a required fact sheet incomplete.

## What I changed and why

The revised application was retained after confirming that each of the four
views renders independently without exceptions, invalid shared URLs fall back
safely, the fund picker changes fact sheets correctly, allocations use only the
common live sample, and the sentiment-tilt fact sheet contains current holdings.
Seventeen tests, Ruff, `git diff --check`, and all 22 hand-in checks passed.
