# Prompt log — Fund-holdings interpretation

## What I wanted

Make optimiser decisions interpretable beyond a list of the largest individual
assets.

## Prompt(s)

"Extend every fund fact sheet with the ten smallest current target holdings and
a sector-allocation history. Aggregate equity weights using the audited
ticker-to-sector mapping, retain cryptocurrency as a separate allocation band,
preserve each rebalance date, and precompute the output so the deployed app
performs no model work. Keep the largest-holdings table and complete CSV
download available."

## What the assistant produced

The build now saves a long fund-sector-weight artifact for every baseline,
robustness and sentiment track. The fact sheet displays the largest holdings,
smallest holdings, and an interactive stacked sector-allocation history for the
selected fund.

## What was wrong or risky

Showing only the largest weights hides zero or near-zero exclusions and makes
it difficult to identify persistent sector bets. A sector chart built from raw
ticker names would also be unreliable unless it used the cleaned Part A sector
mapping and preserved the fund's fully invested total.

## What I changed and why

The aggregation uses the deduplicated Part A equity ticker-sector mapping, labels
all cryptocurrency assets as a separate band, and is tested to sum to one at
each rebalance. The smallest table is sorted deterministically by weight and
asset name so exclusions remain visible and reproducible.
