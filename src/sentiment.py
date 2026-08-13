"""Headline-level scoring and look-ahead-safe sentiment indices."""
from __future__ import annotations

import pandas as pd
from nltk.sentiment import SentimentIntensityAnalyzer

from src.features import map_headlines_to_trading_days

# Finance terms are deliberately limited to expressions with a reasonably
# stable direction in market headlines. Ambiguous terms such as "cut" and
# "raise" are excluded because their meaning depends heavily on context.
FINANCE_LEXICON = {
    "bankruptcy": -3.4,
    "bearish": -2.5,
    "beat": 1.8,
    "beats": 1.8,
    "bullish": 2.5,
    "buyback": 1.5,
    "default": -3.1,
    "defaults": -3.1,
    "downgrade": -2.2,
    "downgrades": -2.2,
    "fraud": -3.5,
    "insolvency": -3.4,
    "layoff": -1.8,
    "layoffs": -1.8,
    "miss": -1.8,
    "misses": -1.8,
    "outperform": 2.3,
    "plunge": -2.5,
    "probe": -1.3,
    "rally": 2.2,
    "restatement": -2.4,
    "slump": -2.1,
    "underperform": -2.3,
    "upgrade": 2.2,
}


def finance_sentiment_analyzer() -> SentimentIntensityAnalyzer:
    """Return VADER with a transparent, project-specific finance lexicon."""
    analyzer = SentimentIntensityAnalyzer()
    analyzer.lexicon.update(FINANCE_LEXICON)
    return analyzer


def sentiment_model_summary(
    headlines: pd.DataFrame,
    analyzers: dict[str, SentimentIntensityAnalyzer],
) -> pd.DataFrame:
    """Compare headline-level sentiment models without saving proprietary text."""
    titles = headlines["title"].fillna("").astype(str)
    scored = pd.DataFrame(
        {
            model: titles.map(lambda text: analyzer.polarity_scores(text)["compound"])
            for model, analyzer in analyzers.items()
        }
    )
    plain = scored.iloc[:, 0]
    rows = []
    for model in scored:
        values = scored[model]
        rows.append(
            {
                "model": model,
                "headline_count": len(values),
                "mean_score": values.mean(),
                "neutral_share": values.eq(0).mean(),
                "positive_share": values.gt(0).mean(),
                "negative_share": values.lt(0).mean(),
                "changed_from_plain_share": values.ne(plain).mean(),
                "plain_neutral_reclassified_share": (
                    plain.eq(0) & values.ne(0)
                ).mean(),
            }
        )
    return pd.DataFrame(rows)


def score_headlines(
    headlines: pd.DataFrame,
    trading_dates: pd.Series | pd.DatetimeIndex,
    analyzer: SentimentIntensityAnalyzer | None = None,
) -> pd.DataFrame:
    """Score articles individually, average by ticker-day, then lag one session.

    A headline dated on a weekend or holiday first maps forward to the next
    equity session. The resulting ticker-day score is then assigned to the
    *following* equity session. This is a genuine one-trading-day information
    lag, including when a ticker has no news on intervening sessions.
    """
    mapped = map_headlines_to_trading_days(headlines, trading_dates)
    sia = analyzer or SentimentIntensityAnalyzer()
    mapped["headline_sentiment"] = mapped["title"].fillna("").map(
        lambda text: sia.polarity_scores(str(text))["compound"]
    )
    daily = (
        mapped.groupby(["trading_date", "ticker", "sector"], observed=True)
        .agg(
            article_count=("title", "size"),
            sentiment=("headline_sentiment", "mean"),
            neutral_headline_share=("headline_sentiment", lambda x: x.eq(0).mean()),
        )
        .reset_index()
    )

    calendar = pd.DatetimeIndex(pd.to_datetime(trading_dates)).normalize().unique().sort_values()
    next_session = pd.Series(calendar[1:], index=calendar[:-1])
    daily["source_trading_date"] = daily["trading_date"]
    daily["trading_date"] = daily["source_trading_date"].map(next_session)
    daily = daily.dropna(subset=["trading_date"]).copy()
    daily["signal"] = daily["sentiment"]
    return daily.sort_values(["trading_date", "ticker"]).reset_index(drop=True)


def sector_sentiment_index(scores: pd.DataFrame) -> pd.DataFrame:
    """Equal-weight available ticker signals; missing ticker-days remain missing."""
    idx = (scores.dropna(subset=["signal"])
           .groupby(["trading_date", "sector"], observed=True)
           .agg(sentiment_index=("signal", "mean"), ticker_count=("ticker", "nunique"),
                headline_count=("article_count", "sum"))
           .reset_index())
    return idx


def market_fear_greed_index(
    scores: pd.DataFrame,
    window: int = 21,
    trading_dates: pd.Series | pd.DatetimeIndex | None = None,
) -> pd.DataFrame:
    """Build a look-ahead-safe relative Fear & Greed history.

    The market score equal-weights available ticker signals. A rolling mean
    reduces daily noise, while the expanding z-score and percentile use only
    observations available up to each date. The percentile is the displayed
    0-100 relative Fear & Greed index because raw VADER has a positive baseline.
    """
    market = (
        scores.dropna(subset=["signal"])
        .groupby("trading_date", observed=True)
        .agg(
            market_sentiment=("signal", "mean"),
            ticker_count=("ticker", "nunique"),
            headline_count=("article_count", "sum"),
        )
        .sort_index()
    )
    if trading_dates is not None:
        calendar = (
            pd.DatetimeIndex(pd.to_datetime(trading_dates))
            .normalize()
            .unique()
            .sort_values()
        )
        market = market.reindex(calendar)
        market.index.name = "trading_date"
    market["raw_tone_0_100"] = 50.0 * (market["market_sentiment"] + 1.0)
    market["rolling_sentiment"] = market["market_sentiment"].rolling(
        window, min_periods=max(5, window // 3)
    ).mean()
    expanding_mean = market["rolling_sentiment"].expanding(min_periods=20).mean()
    expanding_std = market["rolling_sentiment"].expanding(min_periods=20).std(ddof=1)
    market["expanding_z"] = (
        (market["rolling_sentiment"] - expanding_mean) / expanding_std.replace(0, float("nan"))
    )
    market["relative_index_0_100"] = (
        market["rolling_sentiment"].expanding(min_periods=20).rank(pct=True) * 100
    )
    market["window_sessions"] = window
    return market.reset_index()
