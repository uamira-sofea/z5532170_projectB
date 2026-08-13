"""Pure data helpers for the precomputed NexusFunds Streamlit app."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def load_app_results(root: Path) -> tuple[pd.DataFrame, ...]:
    """Load and validate the precomputed app and holdout artifacts."""
    returns = pd.read_csv(root / "results/data/fund_returns.csv", parse_dates=["date"]).set_index(
        "date"
    )
    weights = pd.read_csv(root / "results/data/fund_weights.csv", parse_dates=["rebalance_date"])
    metrics = pd.read_csv(
        root / "results/tables/performance_metrics.csv",
        parse_dates=["first_live_date"],
    )
    sentiment = pd.read_csv(
        root / "results/data/sector_sentiment_index.csv",
        parse_dates=["trading_date"],
    )
    holdout_results = pd.read_csv(root / "results/tables/sentiment_holdout_results.csv")
    holdout_returns = pd.read_csv(
        root / "results/data/sentiment_holdout_returns.csv", parse_dates=["date"]
    ).set_index("date")
    innovation_config = pd.read_csv(
        root / "results/tables/sentiment_innovation_config.csv"
    )
    confidence_panel = pd.read_csv(
        root / "results/data/sentiment_confidence_panel.csv",
        parse_dates=["trading_date"],
    )
    cost_scenario_returns = pd.read_csv(
        root / "results/data/sentiment_cost_scenario_returns.csv",
        parse_dates=["date"],
    )
    fear_greed = pd.read_csv(
        root / "results/data/market_fear_greed_index.csv",
        parse_dates=["trading_date"],
    )
    sentiment_models = pd.read_csv(root / "results/tables/sentiment_model_comparison.csv")
    sentiment_model_holdout = pd.read_csv(
        root / "results/tables/sentiment_model_holdout.csv"
    )
    shrinkage_robustness = pd.read_csv(
        root / "results/tables/covariance_shrinkage_robustness.csv"
    )
    sector_weights = pd.read_csv(
        root / "results/data/fund_sector_weights.csv",
        parse_dates=["rebalance_date"],
    )
    returns = returns.sort_index()
    sentiment = sentiment.sort_values(["trading_date", "sector"])
    if returns.empty or metrics.empty or sentiment.empty:
        raise ValueError("precomputed app artifacts must not be empty")
    return (
        returns,
        weights,
        metrics,
        sentiment,
        holdout_results,
        holdout_returns,
        innovation_config,
        confidence_panel,
        cost_scenario_returns,
        fear_greed,
        sentiment_models,
        sentiment_model_holdout,
        shrinkage_robustness,
        sector_weights,
    )


def growth_of_one(returns: pd.DataFrame | pd.Series) -> pd.DataFrame | pd.Series:
    """Compound returns after discarding dates with no live selected strategy."""
    return (1.0 + returns).cumprod()


def drawdown(returns: pd.Series) -> pd.Series:
    """Calculate drawdown from the preceding wealth peak."""
    growth = growth_of_one(returns.dropna())
    return growth / growth.cummax() - 1.0


def latest_holdings(weights: pd.DataFrame, fund: str) -> pd.DataFrame:
    """Return the most recent target holdings for one fund."""
    selected = weights.loc[weights["fund"].eq(fund)].dropna(subset=["weight"])
    if selected.empty:
        return pd.DataFrame(columns=["asset", "weight", "rebalance_date"])
    latest_date = selected["rebalance_date"].max()
    return (
        selected.loc[selected["rebalance_date"].eq(latest_date)]
        .loc[:, ["asset", "weight", "rebalance_date"]]
        .sort_values("weight", ascending=False)
        .reset_index(drop=True)
    )


def sector_allocation_history(sector_weights: pd.DataFrame, fund: str) -> pd.DataFrame:
    """Return a date-by-sector allocation panel for one precomputed fund."""
    selected = sector_weights.loc[sector_weights["fund"].eq(fund)]
    if selected.empty:
        return pd.DataFrame()
    return selected.pivot(
        index="rebalance_date", columns="sector", values="weight"
    ).sort_index()


def allocated_portfolio(
    returns: pd.DataFrame,
    allocations: dict[str, float],
) -> tuple[pd.Series, pd.Series]:
    """Combine selected funds over their common live sample."""
    positive = {name: float(value) for name, value in allocations.items() if value > 0}
    if not positive:
        raise ValueError("at least one allocation must be positive")
    unknown = set(positive).difference(returns.columns)
    if unknown:
        raise ValueError(f"unknown funds: {sorted(unknown)}")
    weights = pd.Series(positive, dtype=float)
    weights /= weights.sum()
    common = returns.loc[:, weights.index].dropna(how="any")
    if common.empty:
        raise ValueError("selected funds do not share an out-of-sample period")
    return common.mul(weights, axis="columns").sum(axis=1), weights


def portfolio_metrics(returns: pd.Series, periods_per_year: int = 252) -> dict[str, float]:
    """Calculate annualised return, volatility, Sharpe, and maximum drawdown."""
    clean = returns.dropna().astype(float)
    growth = growth_of_one(clean)
    years = len(clean) / periods_per_year
    annual_return = growth.iloc[-1] ** (1 / years) - 1
    annual_volatility = clean.std(ddof=1) * np.sqrt(periods_per_year)
    return {
        "annualised_return": annual_return,
        "annualised_volatility": annual_volatility,
        "sharpe_ratio": annual_return / annual_volatility,
        "maximum_drawdown": float((growth / growth.cummax() - 1).min()),
    }


def sentiment_panel(
    sentiment: pd.DataFrame,
    sectors: list[str],
    window: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return daily and rolling sector sentiment for selected sectors."""
    selected = sentiment.loc[sentiment["sector"].isin(sectors)].copy()
    daily = selected.pivot(
        index="trading_date", columns="sector", values="sentiment_index"
    ).sort_index()
    rolling = daily.rolling(window, min_periods=max(2, window // 4)).mean()
    return daily, rolling


def latest_ticker_evidence(confidence_panel: pd.DataFrame, ticker: str) -> pd.Series:
    """Return the latest article-supported confidence record for a ticker."""
    selected = confidence_panel.loc[
        confidence_panel["ticker"].eq(ticker) & confidence_panel["article_count"].gt(0)
    ].sort_values("trading_date")
    if selected.empty:
        raise ValueError(f"no article-supported sentiment signal for {ticker}")
    return selected.iloc[-1]


def cost_scenario_panel(
    scenario_returns: pd.DataFrame,
    *,
    period: str,
    cost_bps: int,
) -> pd.DataFrame:
    """Return a date-by-model panel for one precomputed period and cost case."""
    selected = scenario_returns.loc[
        scenario_returns["period"].eq(period)
        & scenario_returns["cost_bps"].eq(int(cost_bps))
    ]
    if selected.empty:
        raise ValueError("the selected precomputed cost scenario is unavailable")
    return (
        selected.pivot(index="date", columns="model", values="return")
        .sort_index()
        .dropna(how="all")
    )
