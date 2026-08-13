# Prompt log — Market Fear and Greed index

## What I wanted

Convert the market-wide headline signal into an interpretable Fear and Greed
indicator without falsely treating raw VADER zero as the market's neutral
baseline.

## Prompt(s)

"Build a market-wide Fear and Greed indicator from the lagged ticker sentiment
panel. Equal-weight available ticker signals, smooth the index over 21 equity
sessions, and express the current reading on a 0–100 relative scale. Use only
expanding historical information for every date, state the latest observation
date and supporting coverage, and warn that the index is descriptive rather
than a causal return forecast. Precompute the history for both plain and
finance-extended VADER for the Streamlit application."

## What the assistant produced

The assistant added market-level aggregation, a 21-session rolling signal,
expanding-window z-scores and expanding historical percentiles. The app now
provides a model selector, current 0–100 gauge, verbal Fear/Greed category,
latest signal date, ticker and headline coverage, and complete interactive
history.

## What was wrong or risky

Directly mapping VADER's -1 to +1 range onto 0–100 would label nearly every day
as greedy because financial-news scores have a positive baseline. A full-sample
z-score or percentile would also leak future distribution information into
historical readings. Missing-news equity sessions must remain part of the
21-session clock rather than being compressed out of time.

## What I changed and why

The displayed gauge is the expanding percentile of the 21-session market
average, so 50 means typical relative to information available at that date.
The rolling window is evaluated on the complete equity-session calendar and
does not impute missing daily news. The latest card exposes coverage because a
market reading supported by few tickers should be interpreted cautiously.
