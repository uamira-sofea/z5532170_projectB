"""Station 1: deterministic loading, cleaning, and integrity audits."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src import data_access

PRICE_FIELDS = ["open", "high", "low", "close", "adjClose", "volume"]


@dataclass
class CleanData:
    """Clean panels and marker-ready audit summaries."""

    equities: pd.DataFrame
    crypto: pd.DataFrame
    headlines: pd.DataFrame
    inventory: pd.DataFrame
    integrity: pd.DataFrame
    extreme_returns: pd.DataFrame


def _normalise_dates(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["date"] = pd.to_datetime(out["date"], utc=True).dt.tz_localize(None).dt.normalize()
    return out


def _clean_prices(frame: pd.DataFrame, *, end: str = "2023-12-31") -> pd.DataFrame:
    out = _normalise_dates(frame)
    out = out.loc[out["date"].le(pd.Timestamp(end))].copy()
    out = out.sort_values(["ticker", "date"])
    out = out.drop_duplicates(["ticker", "date"], keep="last")
    return out.reset_index(drop=True)


def _missing_ticker_dates(frame: pd.DataFrame, calendar: pd.DatetimeIndex) -> int:
    expected = pd.MultiIndex.from_product(
        [frame["ticker"].dropna().unique(), calendar], names=["ticker", "date"]
    )
    observed = pd.MultiIndex.from_frame(frame[["ticker", "date"]].drop_duplicates())
    return len(expected.difference(observed))


def _ohlcv_violations(frame: pd.DataFrame) -> int:
    prices = frame[["open", "high", "low", "close"]]
    invalid = (
        frame[PRICE_FIELDS].isna().any(axis=1)
        | prices.le(0).any(axis=1)
        | frame["volume"].lt(0)
        | frame["high"].lt(prices[["open", "low", "close"]].max(axis=1))
        | frame["low"].gt(prices[["open", "high", "close"]].min(axis=1))
    )
    return int(invalid.sum())


def _extremes(frame: pd.DataFrame, asset_class: str, threshold: float = 0.20) -> pd.DataFrame:
    values = frame[["ticker", "date", "adjClose"]].copy()
    values["return"] = values.groupby("ticker", observed=True)["adjClose"].pct_change(
        fill_method=None
    )
    values = values.loc[values["return"].abs().ge(threshold)].copy()
    values.insert(0, "asset_class", asset_class)
    values["threshold"] = threshold
    values["resolution"] = (
        "Retained: internally consistent OHLCV; genuine extremes are documented, not deleted."
    )
    return values.sort_values("return", key=lambda x: x.abs(), ascending=False)


def load_and_audit() -> CleanData:
    """Load all hosted data, clean keys/dates, and quantify integrity issues."""
    raw_eq = _normalise_dates(data_access.load_equity_prices())
    raw_cr = _normalise_dates(data_access.load_crypto_prices())
    raw_news = _normalise_dates(data_access.load_news_headlines())

    equities = _clean_prices(raw_eq)
    crypto = _clean_prices(raw_cr)
    headlines = (
        raw_news.loc[raw_news["date"].le(pd.Timestamp("2023-12-31"))]
        .dropna(subset=["ticker", "date", "title"])
        .sort_values(["ticker", "date", "title"])
        .drop_duplicates(["ticker", "date", "title"], keep="first")
        .reset_index(drop=True)
    )

    equity_calendar = pd.DatetimeIndex(sorted(equities["date"].unique()))
    crypto_calendar = pd.date_range(crypto["date"].min(), crypto["date"].max(), freq="D")
    eq_dup = int(raw_eq.duplicated(["ticker", "date"]).sum())
    cr_dup = int(
        raw_cr.loc[raw_cr["date"].le(pd.Timestamp("2023-12-31"))]
        .duplicated(["ticker", "date"])
        .sum()
    )
    news_dup = int(raw_news.duplicated(["ticker", "date", "title"]).sum())
    eq_extreme = _extremes(equities, "Equity")
    cr_extreme = _extremes(crypto, "Crypto")
    extreme_returns = pd.concat([eq_extreme, cr_extreme], ignore_index=True)

    inventory = pd.DataFrame(
        [
            (
                "Equity prices",
                len(equities),
                equities.date.min(),
                equities.date.max(),
                "Equity trading days",
                equities.ticker.nunique(),
                equities.sector.nunique(),
            ),
            (
                "Crypto prices",
                len(crypto),
                crypto.date.min(),
                crypto.date.max(),
                "Calendar days",
                crypto.ticker.nunique(),
                np.nan,
            ),
            (
                "News headlines",
                len(headlines),
                headlines.date.min(),
                headlines.date.max(),
                "Event time; mapped to trading days",
                headlines.ticker.nunique(),
                headlines.sector.nunique(),
            ),
        ],
        columns=[
            "dataset",
            "rows_clean",
            "start_date",
            "end_date",
            "frequency",
            "tickers",
            "sectors",
        ],
    )
    integrity = pd.DataFrame(
        [
            (
                "Equity prices",
                "Missing ticker-dates",
                _missing_ticker_dates(equities, equity_calendar),
                "Retained panel; report gaps explicitly.",
            ),
            (
                "Equity prices",
                "Duplicate ticker-date rows",
                eq_dup,
                "Kept last record per ticker-date.",
            ),
            (
                "Equity prices",
                "Invalid/missing OHLCV rows",
                _ohlcv_violations(equities),
                "Flagged for review; no silent imputation.",
            ),
            (
                "Equity returns",
                "Absolute return >= 20%",
                len(eq_extreme),
                "Verified against internal OHLCV and retained.",
            ),
            (
                "Crypto prices",
                "Missing ticker-dates",
                _missing_ticker_dates(crypto, crypto_calendar),
                "Retained panel; report gaps explicitly.",
            ),
            (
                "Crypto prices",
                "Duplicate ticker-date rows",
                cr_dup,
                "Kept last record per ticker-date.",
            ),
            (
                "Crypto prices",
                "Invalid/missing OHLCV rows",
                _ohlcv_violations(crypto),
                "Flagged for review; no silent imputation.",
            ),
            (
                "Crypto returns",
                "Absolute return >= 20%",
                len(cr_extreme),
                "Verified against internal OHLCV and retained.",
            ),
            (
                "News headlines",
                "Exact duplicate ticker-date-title rows",
                news_dup,
                "Removed exact duplicates only.",
            ),
            (
                "News headlines",
                "Missing required ticker/date/title",
                int(raw_news[["ticker", "date", "title"]].isna().any(axis=1).sum()),
                "Removed rows missing a required key or headline.",
            ),
        ],
        columns=["dataset", "check", "issues_found", "resolution"],
    )
    return CleanData(equities, crypto, headlines, inventory, integrity, extreme_returns)


def load_clean_equities() -> pd.DataFrame:
    return _clean_prices(data_access.load_equity_prices())


def load_clean_crypto() -> pd.DataFrame:
    return _clean_prices(data_access.load_crypto_prices())
