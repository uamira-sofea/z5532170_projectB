"""Transparent sentiment tilt for the equity minimum-variance fund."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _project_capped_simplex(values: np.ndarray, cap: float) -> np.ndarray:
    """Euclidean projection onto non-negative weights summing to one."""
    values = np.asarray(values, dtype=float)
    if cap * len(values) < 1 - 1e-12:
        raise ValueError("cap is incompatible with a fully invested portfolio")
    low, high = values.min() - cap, values.max()
    for _ in range(100):
        midpoint = (low + high) / 2
        projected = np.clip(values - midpoint, 0.0, cap)
        if projected.sum() > 1:
            low = midpoint
        else:
            high = midpoint
    projected = np.clip(values - high, 0.0, cap)
    return projected / projected.sum()


def coverage_adjusted_signals(
    scores: pd.DataFrame,
    trading_dates: pd.Series | pd.DatetimeIndex,
    *,
    window: int = 63,
    coverage_k: float = 3.0,
    min_periods: int = 20,
) -> pd.DataFrame:
    """Blend rolling ticker and sector z-scores using article-count confidence.

    Confidence is ``n / (n + k)``. Sparse ticker signals therefore shrink
    toward their sector signal, while a missing sector signal is neutral.
    Rolling location and scale estimates are shifted one row so the current
    observation is never used to standardise itself.
    """
    required = {"trading_date", "ticker", "sector", "signal", "article_count"}
    if missing := required.difference(scores.columns):
        raise ValueError(f"scores is missing required columns: {sorted(missing)}")
    if window < 2 or coverage_k <= 0 or min_periods < 2:
        raise ValueError("window, coverage_k and min_periods must be positive")

    calendar = pd.DatetimeIndex(pd.to_datetime(trading_dates)).normalize().unique().sort_values()
    prepared = scores.copy()
    prepared["trading_date"] = pd.to_datetime(prepared["trading_date"]).dt.normalize()
    raw = prepared.pivot_table(
        index="trading_date", columns="ticker", values="signal", aggfunc="mean"
    ).reindex(calendar)
    counts = prepared.pivot_table(
        index="trading_date", columns="ticker", values="article_count", aggfunc="sum"
    ).reindex(index=calendar, columns=raw.columns)

    prior_mean = raw.shift(1).rolling(window, min_periods=min_periods).mean()
    prior_std = raw.shift(1).rolling(window, min_periods=min_periods).std(ddof=1)
    ticker_z = ((raw - prior_mean) / prior_std.replace(0, np.nan)).clip(-3, 3)

    sector_raw = (
        prepared.groupby(["trading_date", "sector"], observed=True)["signal"]
        .mean()
        .unstack("sector")
        .reindex(calendar)
    )
    sector_mean = sector_raw.shift(1).rolling(window, min_periods=min_periods).mean()
    sector_std = sector_raw.shift(1).rolling(window, min_periods=min_periods).std(ddof=1)
    sector_z = ((sector_raw - sector_mean) / sector_std.replace(0, np.nan)).clip(-3, 3)

    ticker_sector = (
        prepared.dropna(subset=["ticker", "sector"])
        .drop_duplicates("ticker", keep="last")
        .set_index("ticker")["sector"]
    )
    sector_by_ticker = pd.DataFrame(index=calendar, columns=raw.columns, dtype=float)
    for ticker in raw.columns:
        sector = ticker_sector.get(ticker)
        if sector in sector_z.columns:
            sector_by_ticker[ticker] = sector_z[sector]

    confidence = counts.fillna(0) / (counts.fillna(0) + coverage_k)
    adjusted = confidence * ticker_z.fillna(0) + (1 - confidence) * sector_by_ticker.fillna(0)
    adjusted.index.name = "trading_date"
    return adjusted.fillna(0.0)


def apply_signal_matrix(
    weights: pd.DataFrame,
    signals: pd.DataFrame,
    *,
    strength: float,
    max_weight: float = 0.20,
) -> pd.DataFrame:
    """Apply a signed exponential signal tilt and re-project to constraints."""
    signals = signals.copy()
    signals.index = pd.to_datetime(signals.index).normalize()
    rows = []
    for date, base in weights.sort_index().iterrows():
        tickers = pd.Index([column.removeprefix("EQ_") for column in base.index])
        signal = pd.Series(0.0, index=tickers)
        normalised_date = pd.Timestamp(date).normalize()
        if normalised_date in signals.index:
            signal = signals.loc[normalised_date].reindex(tickers).fillna(0).clip(-3, 3)
        raw = base.to_numpy(dtype=float) * np.exp(strength * signal.to_numpy(dtype=float))
        raw /= raw.sum()
        rows.append(
            pd.Series(_project_capped_simplex(raw, max_weight), index=base.index, name=date)
        )
    return pd.DataFrame(rows)


def portfolio_returns(weights: pd.DataFrame, asset_returns: pd.DataFrame) -> pd.Series:
    """Apply rebalance weights to daily asset returns."""
    live = asset_returns.loc[weights.index.min():].fillna(0.0)
    daily_weights = weights.reindex(live.index).ffill()
    return (daily_weights * live).sum(axis=1).rename("return")


def one_way_turnover(weights: pd.DataFrame) -> pd.Series:
    """Return one-way turnover at each rebalance; initial establishment is zero."""
    turnover = 0.5 * weights.sort_index().diff().abs().sum(axis=1)
    if not turnover.empty:
        turnover.iloc[0] = 0.0
    return turnover.rename("turnover")


def deduct_transaction_costs(
    gross_returns: pd.Series, weights: pd.DataFrame, cost_bps: float
) -> pd.Series:
    """Deduct proportional trading costs on rebalance dates."""
    net = gross_returns.copy().astype(float)
    cost = one_way_turnover(weights) * float(cost_bps) / 10_000
    overlap = net.index.intersection(cost.index)
    net.loc[overlap] = net.loc[overlap] - cost.loc[overlap]
    return net.rename(gross_returns.name)


def apply_sentiment(
    weights: pd.DataFrame,
    scores: pd.DataFrame,
    strength: float = 0.25,
) -> pd.DataFrame:
    """Tilt each rebalance using sentiment available on that exact date.

    ``scores['signal']`` is already lagged by the sentiment pipeline, so its
    value on a rebalance date is usable without look-ahead. A ticker's own
    signal takes priority. If it is missing, the function uses the equal-ticker
    mean for that ticker's sector on the same date; if both are unavailable,
    the tilt is neutral. The exponential multiplier preserves non-negative
    weights, after which weights are renormalised to sum to one.
    """
    required = {"trading_date", "ticker", "sector", "signal"}
    missing = required.difference(scores.columns)
    if missing:
        raise ValueError(f"scores is missing required columns: {sorted(missing)}")
    if strength < 0:
        raise ValueError("strength must be non-negative")

    prepared = scores.loc[:, sorted(required)].copy()
    prepared["trading_date"] = pd.to_datetime(prepared["trading_date"]).dt.normalize()

    ticker_sector = (
        prepared.dropna(subset=["ticker", "sector"])
        .drop_duplicates("ticker", keep="last")
        .set_index("ticker")["sector"]
    )
    ticker_daily = prepared.pivot_table(
        index="trading_date",
        columns="ticker",
        values="signal",
        aggfunc="mean",
    ).sort_index()
    sector_daily = (
        prepared.dropna(subset=["signal"])
        .groupby(["trading_date", "sector"], observed=True)["signal"]
        .mean()
        .unstack("sector")
        .sort_index()
    )

    tilted = []
    for date, base_weights in weights.sort_index().iterrows():
        rebalance_date = pd.Timestamp(date).normalize()
        tickers = pd.Index([column.removeprefix("EQ_") for column in base_weights.index])

        ticker_signal = pd.Series(np.nan, index=tickers, dtype=float)
        if rebalance_date in ticker_daily.index:
            ticker_signal = ticker_daily.loc[rebalance_date].reindex(tickers).astype(float)

        sector_signal = pd.Series(np.nan, index=tickers, dtype=float)
        if rebalance_date in sector_daily.index:
            sectors = ticker_sector.reindex(tickers)
            same_day_sector = sector_daily.loc[rebalance_date]
            sector_signal = sectors.map(same_day_sector).astype(float)

        signal = ticker_signal.fillna(sector_signal).fillna(0.0).clip(-1.0, 1.0)
        multiplier = np.exp(strength * signal.to_numpy())
        new_weights = base_weights.to_numpy(dtype=float) * multiplier
        total = new_weights.sum()
        if total <= 0 or not np.isfinite(total):
            raise ValueError("tilted weights must have a positive finite sum")
        tilted.append(pd.Series(new_weights / total, index=base_weights.index, name=date))

    return pd.DataFrame(tilted)
