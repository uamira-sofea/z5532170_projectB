"""Look-ahead-safe portfolio construction and performance measurement."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize


def ledoit_wolf_covariance(history: pd.DataFrame | np.ndarray) -> tuple[np.ndarray, float]:
    """Estimate covariance with data-driven Ledoit-Wolf identity shrinkage.

    The target is ``mu * I``, where ``mu`` is the average sample variance. The
    returned shrinkage intensity is constrained to ``[0, 1]``. Implementing the
    small estimator locally keeps the reproducible build independent of a
    heavyweight machine-learning package.
    """
    observations = np.asarray(history, dtype=float)
    if observations.ndim != 2 or observations.shape[0] < 2:
        raise ValueError("history must contain at least two multivariate observations")
    if not np.isfinite(observations).all():
        raise ValueError("history must contain only finite values")

    observations = observations - observations.mean(axis=0, keepdims=True)
    n_observations, n_assets = observations.shape
    empirical = observations.T @ observations / n_observations
    mu = float(np.trace(empirical) / n_assets)
    target = mu * np.eye(n_assets)
    delta = float(np.square(empirical - target).sum() / n_assets)
    if delta <= np.finfo(float).eps:
        return empirical, 0.0

    squared = observations**2
    empirical_variances = np.diag(empirical)
    beta = float(
        np.sum(
            squared.T @ squared / n_observations
            - np.outer(empirical_variances, empirical_variances)
        )
        / (n_assets * n_observations)
    )
    beta = float(np.clip(beta, 0.0, delta))
    shrinkage = beta / delta
    covariance = (1.0 - shrinkage) * empirical + shrinkage * target
    return covariance, shrinkage


def risk_contributions(weights: np.ndarray, covariance: np.ndarray) -> np.ndarray:
    """Return each asset's share of total portfolio variance.

    The shares sum to one when portfolio variance is positive. Equal-risk
    contribution therefore means every element equals ``1 / n_assets``.
    """
    weights = np.asarray(weights, dtype=float)
    covariance = np.asarray(covariance, dtype=float)
    portfolio_variance = float(weights @ covariance @ weights)
    if portfolio_variance <= 0:
        raise ValueError("covariance must imply positive portfolio variance")
    return weights * (covariance @ weights) / portfolio_variance


def risk_parity_weights(
    covariance: np.ndarray,
    *,
    max_weight: float | None = None,
) -> np.ndarray:
    """Solve for long-only, fully invested equal-risk-contribution weights.

    SciPy's SLSQP optimiser minimises the squared distance between each asset's
    variance contribution and the equal-risk target. Bounds enforce long-only
    weights and the equality constraint enforces a weight sum of one.
    """
    covariance = np.asarray(covariance, dtype=float)
    if covariance.ndim != 2 or covariance.shape[0] != covariance.shape[1]:
        raise ValueError("covariance must be a square matrix")
    if not np.isfinite(covariance).all():
        raise ValueError("covariance must contain only finite values")

    n_assets = covariance.shape[0]
    if n_assets == 0:
        raise ValueError("covariance must contain at least one asset")
    covariance = (covariance + covariance.T) / 2
    if np.linalg.eigvalsh(covariance).min() < -1e-10:
        raise ValueError("covariance must be positive semidefinite")

    upper = 1.0 if max_weight is None else float(max_weight)
    if upper <= 0 or upper * n_assets < 1 - 1e-12:
        raise ValueError("max_weight is incompatible with a fully invested portfolio")

    target = np.repeat(1.0 / n_assets, n_assets)
    initial = target.copy()

    def objective(weights: np.ndarray) -> float:
        contributions = risk_contributions(weights, covariance)
        return float(np.sum((contributions - target) ** 2))

    result = minimize(
        objective,
        initial,
        method="SLSQP",
        bounds=[(0.0, upper)] * n_assets,
        constraints={"type": "eq", "fun": lambda weights: weights.sum() - 1.0},
        options={"maxiter": 1_000, "ftol": 1e-14},
    )
    if not result.success:
        raise RuntimeError(f"risk-parity optimisation failed: {result.message}")

    weights = np.clip(result.x, 0.0, upper)
    return weights / weights.sum()


def performance_metrics(daily_returns: pd.Series, periods_per_year: int = 252) -> dict:
    r = pd.Series(daily_returns).dropna().astype(float)
    growth = (1 + r).cumprod()
    years = len(r) / periods_per_year
    ann_return = growth.iloc[-1] ** (1 / years) - 1 if years > 0 else np.nan
    ann_vol = r.std(ddof=1) * np.sqrt(periods_per_year)
    return {
        "annualised_return": ann_return,
        "annualised_volatility": ann_vol,
        "sharpe_ratio": ann_return / ann_vol if ann_vol > 0 else np.nan,
        "maximum_drawdown": (growth / growth.cummax() - 1).min(),
    }


def _weights(
    history: pd.DataFrame,
    method: str,
    max_weight: float = 0.20,
    periods_per_year: int = 252,
) -> np.ndarray:
    n = history.shape[1]
    if method == "equal_weight":
        return np.repeat(1 / n, n)
    if method == "minimum_variance_shrinkage":
        cov, _ = ledoit_wolf_covariance(history)
        cov *= periods_per_year
    else:
        cov = history.cov().to_numpy() * periods_per_year
    cov += np.eye(n) * 1e-8
    bounds = [(0, max(max_weight, 1 / n))] * n
    x0 = np.repeat(1 / n, n)
    if method in {"minimum_variance", "minimum_variance_shrinkage"}:
        def objective(w):
            return float(w @ cov @ w)
    elif method == "maximum_sharpe":
        expected_returns = history.mean().to_numpy() * periods_per_year

        def objective(w):
            variance = float(w @ cov @ w)
            if variance <= 0:
                return 1e6
            return -float(w @ expected_returns) / np.sqrt(variance)
    elif method == "risk_parity":
        return risk_parity_weights(cov, max_weight=bounds[0][1])
    else:
        raise ValueError(f"unknown method: {method}")
    result = minimize(objective, x0, method="SLSQP", bounds=bounds,
                      constraints={"type": "eq", "fun": lambda w: w.sum() - 1},
                      options={"maxiter": 500, "ftol": 1e-12})
    return result.x / result.x.sum() if result.success else x0


def oos_backtest(returns: pd.DataFrame, method: str = "minimum_variance",
                 window: int = 252, max_weight: float = 0.20,
                 periods_per_year: int = 252):
    """Monthly walk-forward backtest using only the prior estimation window."""
    r = returns.sort_index().dropna(how="all").fillna(0.0)
    live = r.iloc[window:]
    rebalance_dates = live.groupby(live.index.to_period("M")).head(1).index
    weights = []
    for date in rebalance_dates:
        loc = r.index.get_loc(date)
        history = r.iloc[loc-window:loc]
        weights.append(
            pd.Series(
                _weights(history, method, max_weight, periods_per_year),
                index=r.columns,
                name=date,
            )
        )
    w = pd.DataFrame(weights)
    daily_w = w.reindex(live.index).ffill()
    portfolio_return = (daily_w * live).sum(axis=1)
    return portfolio_return.rename("return"), w
