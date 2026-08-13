"""Pure-function tests for the NexusFunds investor calculations."""

import numpy as np
import pandas as pd
import pytest
from src.app_data import (
    allocated_portfolio,
    cost_scenario_panel,
    latest_holdings,
    latest_ticker_evidence,
    portfolio_metrics,
    sector_allocation_history,
)


def test_allocation_uses_common_live_sample_and_normalises_weights():
    dates = pd.date_range("2021-01-01", periods=3)
    returns = pd.DataFrame(
        {"Fund A": [0.01, 0.02, 0.03], "Fund B": [np.nan, -0.01, 0.01]},
        index=dates,
    )
    portfolio, weights = allocated_portfolio(returns, {"Fund A": 25, "Fund B": 75})

    assert portfolio.index.tolist() == dates[1:].tolist()
    assert weights.sum() == pytest.approx(1.0)
    assert weights["Fund B"] == pytest.approx(0.75)


def test_latest_holdings_uses_most_recent_rebalance():
    weights = pd.DataFrame(
        {
            "rebalance_date": pd.to_datetime(
                ["2021-01-01", "2021-01-01", "2021-02-01", "2021-02-01"]
            ),
            "fund": ["Fund A"] * 4,
            "asset": ["EQ_A", "EQ_B", "EQ_A", "EQ_B"],
            "weight": [0.6, 0.4, 0.55, 0.45],
        }
    )
    latest = latest_holdings(weights, "Fund A")

    assert latest["rebalance_date"].nunique() == 1
    assert latest["rebalance_date"].iloc[0] == pd.Timestamp("2021-02-01")
    assert latest["weight"].sum() == pytest.approx(1.0)


def test_portfolio_metrics_reports_drawdown_and_finite_sharpe():
    result = portfolio_metrics(pd.Series([0.10, -0.20, 0.05]), periods_per_year=3)
    assert result["maximum_drawdown"] == pytest.approx(-0.20)
    assert np.isfinite(result["sharpe_ratio"])


def test_latest_ticker_evidence_requires_article_support():
    panel = pd.DataFrame(
        {
            "trading_date": pd.to_datetime(["2023-01-02", "2023-01-03"]),
            "ticker": ["A", "A"],
            "article_count": [2, 0],
            "confidence_adjusted_signal": [0.4, -0.1],
        }
    )
    result = latest_ticker_evidence(panel, "A")
    assert result["trading_date"] == pd.Timestamp("2023-01-02")
    assert result["article_count"] == 2


def test_cost_scenario_panel_filters_precomputed_period_and_cost():
    scenarios = pd.DataFrame(
        {
            "date": pd.to_datetime(["2022-01-03", "2023-01-03", "2023-01-03"]),
            "model": ["Fund A", "Fund A", "Fund B"],
            "return": [0.01, 0.02, 0.03],
            "cost_bps": [25, 25, 25],
            "period": ["Discovery (2021-2022)", "Holdout (2023)", "Holdout (2023)"],
        }
    )
    result = cost_scenario_panel(scenarios, period="Holdout (2023)", cost_bps=25)
    assert result.index.tolist() == [pd.Timestamp("2023-01-03")]
    assert result.loc[pd.Timestamp("2023-01-03"), "Fund B"] == pytest.approx(0.03)


def test_sector_allocation_history_pivots_precomputed_weights():
    panel = pd.DataFrame(
        {
            "rebalance_date": pd.to_datetime(["2023-01-02", "2023-01-02"]),
            "fund": ["Fund A", "Fund A"],
            "sector": ["Tech", "Crypto"],
            "weight": [0.7, 0.3],
        }
    )
    result = sector_allocation_history(panel, "Fund A")
    assert result.loc[pd.Timestamp("2023-01-02"), "Tech"] == pytest.approx(0.7)
    assert result.sum(axis=1).iloc[0] == pytest.approx(1.0)
