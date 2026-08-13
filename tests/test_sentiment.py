"""Tests for headline-level scoring and genuine trading-session lags."""

import pandas as pd
import pytest
from src.sentiment import market_fear_greed_index, score_headlines


class StubAnalyzer:
    def polarity_scores(self, text):
        return {"compound": {"good": 1.0, "bad": -0.5, "good | bad": 0.9}[text]}


def test_scores_individual_headlines_before_ticker_day_average():
    headlines = pd.DataFrame(
        {
            "ticker": ["A", "A"],
            "date": pd.to_datetime(["2023-01-02", "2023-01-02"]),
            "sector": ["Tech", "Tech"],
            "title": ["good", "bad"],
        }
    )
    calendar = pd.to_datetime(["2023-01-02", "2023-01-03"])

    result = score_headlines(headlines, calendar, analyzer=StubAnalyzer())

    assert result.loc[0, "sentiment"] == pytest.approx(0.25)
    assert result.loc[0, "article_count"] == 2
    assert result.loc[0, "source_trading_date"] == pd.Timestamp("2023-01-02")
    assert result.loc[0, "trading_date"] == pd.Timestamp("2023-01-03")


def test_lag_moves_to_next_market_session_not_next_ticker_news_row():
    headlines = pd.DataFrame(
        {
            "ticker": ["A"],
            "date": pd.to_datetime(["2023-01-06"]),
            "sector": ["Tech"],
            "title": ["good"],
        }
    )
    calendar = pd.to_datetime(["2023-01-06", "2023-01-09", "2023-01-10"])

    result = score_headlines(headlines, calendar, analyzer=StubAnalyzer())

    assert result.loc[0, "trading_date"] == pd.Timestamp("2023-01-09")


def test_market_fear_greed_uses_a_bounded_expanding_percentile():
    dates = pd.bdate_range("2023-01-02", periods=30)
    scores = pd.DataFrame(
        {
            "trading_date": dates,
            "ticker": "A",
            "signal": range(30),
            "article_count": 1,
        }
    )
    result = market_fear_greed_index(scores, window=5).dropna(
        subset=["relative_index_0_100"]
    )
    assert result["relative_index_0_100"].between(0, 100).all()
    assert result.iloc[-1]["relative_index_0_100"] == pytest.approx(100.0)
