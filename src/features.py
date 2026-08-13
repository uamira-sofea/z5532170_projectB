"""Station 2: returns, calendar alignment, and descriptive text assembly."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

# Transparent counts, not a sentiment score or tradable signal.
OPPORTUNITY_WORDS = frozenset(
    {
        "beat",
        "beats",
        "boost",
        "gain",
        "gains",
        "growth",
        "high",
        "profit",
        "profits",
        "record",
        "rise",
        "rises",
        "strong",
        "surge",
        "upside",
    }
)
RISK_WORDS = frozenset(
    {
        "bankrupt",
        "crash",
        "crisis",
        "cut",
        "cuts",
        "decline",
        "downside",
        "fall",
        "falls",
        "fraud",
        "loss",
        "losses",
        "risk",
        "slump",
        "weak",
    }
)
TOKEN_RE = re.compile(r"[A-Za-z][A-Za-z'-]+")


def daily_returns(prices: pd.DataFrame, price_col: str = "adjClose") -> pd.DataFrame:
    """Return a long panel of simple returns computed within ticker."""
    required = {"ticker", "date", price_col}
    if missing := required.difference(prices.columns):
        raise ValueError(f"prices missing required columns: {sorted(missing)}")
    out = prices.sort_values(["ticker", "date"])[["ticker", "date", price_col]].copy()
    out["return"] = out.groupby("ticker", observed=True)[price_col].pct_change(fill_method=None)
    return out.dropna(subset=["return"]).reset_index(drop=True)


def combined_returns_panel(equities: pd.DataFrame, crypto: pd.DataFrame) -> pd.DataFrame:
    """Compute returns first, then align crypto to the equity trading calendar."""
    eq = daily_returns(equities).pivot(index="date", columns="ticker", values="return")
    cr = daily_returns(crypto).pivot(index="date", columns="ticker", values="return")
    eq.columns = [f"EQ_{ticker}" for ticker in eq.columns]
    cr.columns = [f"CR_{ticker}" for ticker in cr.columns]
    return eq.join(cr, how="left").sort_index()


def descriptive_stats(equity_returns: pd.DataFrame, crypto_returns: pd.DataFrame) -> pd.DataFrame:
    """Pooled daily-return statistics by asset class, in percent units."""
    rows = []
    for label, values in (
        ("Equity", equity_returns["return"]),
        ("Crypto", crypto_returns["return"]),
    ):
        pct = values.dropna() * 100
        rows.append(
            {
                "asset_class": label,
                "observations": len(pct),
                "mean_daily_return_pct": pct.mean(),
                "daily_volatility_pct": pct.std(ddof=1),
                "minimum_daily_return_pct": pct.min(),
                "maximum_daily_return_pct": pct.max(),
                "skewness": pct.skew(),
                "excess_kurtosis": pct.kurt(),
            }
        )
    return pd.DataFrame(rows)


def selected_asset_risk_analysis(
    combined_returns: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return selected correlations and aligned 21-day annualised volatility."""
    selected = {
        "EQ_NVDA": "NVDA",
        "EQ_WMT": "WMT",
        "CR_BTC-USD": "Bitcoin",
        "CR_ETH-USD": "Ethereum",
    }
    if missing := set(selected).difference(combined_returns.columns):
        raise ValueError(f"combined returns missing selected assets: {sorted(missing)}")

    returns = combined_returns[list(selected)].rename(columns=selected)
    correlations = returns.corr()
    rolling_volatility = (
        returns[["NVDA", "Bitcoin"]].rolling(21, min_periods=21).std(ddof=1)
        * np.sqrt(252)
        * 100
    )
    rolling_volatility.index.name = "date"
    return correlations, rolling_volatility.dropna()


def assemble_headline_panel(
    headlines: pd.DataFrame, trading_dates: pd.Series | pd.DatetimeIndex
) -> pd.DataFrame:
    """Map each headline to the same or next equity trading day and aggregate text."""
    mapped, _ = _map_headlines_to_trading_days(headlines, trading_dates)
    mapped = mapped.dropna(subset=["trading_date"])
    panel = (
        mapped.groupby(["trading_date", "ticker", "sector"], observed=True)
        .agg(article_count=("title", "size"), headline_text=("title", " | ".join))
        .reset_index()
    )
    return panel.sort_values(["trading_date", "ticker"]).reset_index(drop=True)


def map_headlines_to_trading_days(
    headlines: pd.DataFrame, trading_dates: pd.Series | pd.DatetimeIndex
) -> pd.DataFrame:
    """Return individual headlines mapped to the same or next trading day.

    Keeping one row per article is important: sentiment must be scored at the
    headline level before ticker-day averaging, because VADER is nonlinear.
    """
    mapped, _ = _map_headlines_to_trading_days(headlines, trading_dates)
    return mapped.dropna(subset=["trading_date"]).reset_index(drop=True)


def _map_headlines_to_trading_days(
    headlines: pd.DataFrame, trading_dates: pd.Series | pd.DatetimeIndex
) -> tuple[pd.DataFrame, np.ndarray]:
    """Map headlines forward and return both mapped rows and the clean calendar."""
    required = {"ticker", "date", "sector", "title"}
    if missing := required.difference(headlines.columns):
        raise ValueError(f"headlines missing required columns: {sorted(missing)}")
    normalised_trading_dates = (
        pd.Series(pd.to_datetime(trading_dates))
        .astype("datetime64[ns]")
        .drop_duplicates()
        .sort_values()
        .to_numpy()
    )
    dates = pd.DataFrame({"trading_date": normalised_trading_dates})
    news = headlines.copy()
    news["date"] = (
        pd.to_datetime(news["date"], utc=True)
        .dt.tz_localize(None)
        .dt.normalize()
        .astype("datetime64[ns]")
    )
    news = news.sort_values("date")
    mapped = pd.merge_asof(
        news, dates, left_on="date", right_on="trading_date", direction="forward"
    )
    return mapped, normalised_trading_dates


def headline_alignment_audit(
    headlines: pd.DataFrame, trading_dates: pd.Series | pd.DatetimeIndex
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Audit forward headline mapping by source weekday and calendar-day shift."""
    mapped, calendar = _map_headlines_to_trading_days(headlines, trading_dates)
    mapped["shift_days"] = (mapped["trading_date"] - mapped["date"]).dt.days
    valid = mapped["trading_date"].notna()
    shifted = valid & mapped["shift_days"].gt(0)
    weekday = mapped["date"].dt.dayofweek
    total = len(mapped)

    outcome_counts = [
        (
            "Source-day outcome",
            "Already on an equity trading day",
            int((valid & mapped["shift_days"].eq(0)).sum()),
        ),
        (
            "Source-day outcome",
            "Shifted from Saturday",
            int((shifted & weekday.eq(5)).sum()),
        ),
        (
            "Source-day outcome",
            "Shifted from Sunday",
            int((shifted & weekday.eq(6)).sum()),
        ),
        (
            "Source-day outcome",
            "Shifted from a market holiday",
            int((shifted & weekday.lt(5)).sum()),
        ),
        (
            "Source-day outcome",
            "Unmapped after the final equity date",
            int((~valid).sum()),
        ),
        (
            "Shift-length outcome",
            "Shifted by one calendar day",
            int(mapped["shift_days"].eq(1).sum()),
        ),
        (
            "Shift-length outcome",
            "Shifted by two calendar days",
            int(mapped["shift_days"].eq(2).sum()),
        ),
        (
            "Shift-length outcome",
            "Shifted by three or more days",
            int(mapped["shift_days"].ge(3).sum()),
        ),
    ]
    outcomes = pd.DataFrame(
        outcome_counts, columns=["view", "mapping_outcome", "headline_count"]
    )
    outcomes["percentage"] = 100 * outcomes["headline_count"] / total

    shifted_rows = mapped.loc[shifted]
    calendar_index = pd.DatetimeIndex(calendar)
    diagnostics = pd.DataFrame(
        [
            ("Headlines audited", float(total), "headlines"),
            (
                "Mean calendar days shifted (shifted headlines)",
                float(shifted_rows["shift_days"].mean()),
                "days",
            ),
            (
                "Maximum calendar-day shift",
                float(shifted_rows["shift_days"].max()),
                "days",
            ),
            (
                "Affected ticker-days",
                float(
                    shifted_rows[["ticker", "trading_date"]].drop_duplicates().shape[0]
                ),
                "ticker-days",
            ),
            (
                "Headlines mapped backwards",
                float((mapped["shift_days"] < 0).sum()),
                "headlines",
            ),
            (
                "All non-missing mapped dates in equity calendar",
                float(mapped.loc[valid, "trading_date"].isin(calendar_index).all()),
                "boolean (1=yes)",
            ),
        ],
        columns=["diagnostic", "value", "unit"],
    )
    return outcomes, diagnostics


def headline_tokens(headlines: pd.DataFrame) -> pd.DataFrame:
    """Count descriptive vocabulary; this deliberately does not score sentiment."""
    counts: dict[str, int] = {}
    opportunity = risk = 0
    for title in headlines["title"].fillna("").astype(str):
        for token in TOKEN_RE.findall(title.lower()):
            counts[token] = counts.get(token, 0) + 1
            opportunity += token in OPPORTUNITY_WORDS
            risk += token in RISK_WORDS
    terms = pd.DataFrame(counts.items(), columns=["term", "count"]).sort_values(
        "count", ascending=False
    )
    terms["vocabulary_group"] = np.select(
        [terms["term"].isin(OPPORTUNITY_WORDS), terms["term"].isin(RISK_WORDS)],
        ["Opportunity", "Risk"],
        default="Other",
    )
    totals = pd.DataFrame(
        {"vocabulary_group": ["Opportunity", "Risk"], "count": [opportunity, risk]}
    )
    return terms.reset_index(drop=True), totals
