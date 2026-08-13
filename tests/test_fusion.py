"""Tests for the look-ahead-safe sentiment overlay."""

import pandas as pd
import pytest
from src.fusion import (
    apply_sentiment,
    apply_signal_matrix,
    deduct_transaction_costs,
    one_way_turnover,
)


def test_tilt_uses_exact_rebalance_date_and_preserves_constraints():
    weights = pd.DataFrame(
        [[0.5, 0.5]],
        index=pd.to_datetime(["2021-02-01"]),
        columns=["EQ_A", "EQ_B"],
    )
    scores = pd.DataFrame(
        {
            "trading_date": pd.to_datetime(
                ["2021-01-29", "2021-01-29", "2021-02-01", "2021-02-01"]
            ),
            "ticker": ["A", "B", "A", "B"],
            "sector": ["Tech", "Health", "Tech", "Health"],
            "signal": [-0.8, 0.8, 0.8, -0.8],
        }
    )

    tilted = apply_sentiment(weights, scores, strength=0.5)

    assert tilted.loc[pd.Timestamp("2021-02-01"), "EQ_A"] > 0.5
    assert tilted.loc[pd.Timestamp("2021-02-01"), "EQ_B"] < 0.5
    assert tilted.iloc[0].sum() == pytest.approx(1.0)
    assert (tilted.iloc[0] >= 0).all()


def test_tilt_uses_same_day_sector_fallback_then_neutral():
    weights = pd.DataFrame(
        [[1 / 3, 1 / 3, 1 / 3]],
        index=pd.to_datetime(["2021-03-01"]),
        columns=["EQ_A", "EQ_B", "EQ_D"],
    )
    scores = pd.DataFrame(
        {
            "trading_date": pd.to_datetime(["2021-02-26", "2021-03-01", "2021-03-01"]),
            "ticker": ["A", "B", "C"],
            "sector": ["Tech", "Health", "Tech"],
            "signal": [0.2, 0.8, -0.8],
        }
    )

    tilted = apply_sentiment(weights, scores, strength=0.5).iloc[0]

    # A lacks a ticker score on 1 March and inherits Tech's same-day score from C.
    assert tilted["EQ_A"] < tilted["EQ_D"]
    # D has no ticker or sector mapping, so it receives a neutral multiplier.
    assert tilted["EQ_D"] < tilted["EQ_B"]


def test_transaction_cost_is_charged_only_on_rebalance_turnover():
    dates = pd.to_datetime(["2023-01-02", "2023-02-01"])
    weights = pd.DataFrame([[0.5, 0.5], [0.7, 0.3]], index=dates, columns=["A", "B"])
    gross = pd.Series(0.01, index=pd.bdate_range("2023-01-02", "2023-02-02"))

    turnover = one_way_turnover(weights)
    net = deduct_transaction_costs(gross, weights, cost_bps=50)

    assert turnover.iloc[0] == 0
    assert turnover.iloc[1] == pytest.approx(0.2)
    assert net.loc["2023-02-01"] == pytest.approx(0.009)
    assert net.loc["2023-01-03"] == pytest.approx(0.01)


def test_coverage_tilt_reprojects_to_long_only_cap_and_full_investment():
    date = pd.Timestamp("2023-01-03")
    weights = pd.DataFrame(
        [[0.2] * 5],
        index=[date],
        columns=[f"EQ_{ticker}" for ticker in "ABCDE"],
    )
    signals = pd.DataFrame(
        [[3.0, -3.0, -3.0, -3.0, -3.0]],
        index=[date],
        columns=list("ABCDE"),
    )

    tilted = apply_signal_matrix(weights, signals, strength=2.0, max_weight=0.25).iloc[0]

    assert tilted.sum() == pytest.approx(1.0)
    assert (tilted >= 0).all()
    assert tilted.max() <= 0.25 + 1e-10
