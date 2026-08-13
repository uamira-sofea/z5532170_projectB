"""Smoke test: imports resolve and the data loads.

    python tests/test_smoke.py
"""
import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from src import data_access
from src.portfolios import (
    ledoit_wolf_covariance,
    oos_backtest,
    performance_metrics,
    risk_contributions,
    risk_parity_weights,
)


def test_imports():
    assert hasattr(data_access, "load_equity_prices")


def test_data_loads():
    eq = data_access.load_equity_prices()
    assert eq.shape[0] > 0
    assert {"ticker", "date", "adjClose", "sector"}.issubset(eq.columns)


def test_backtest_starts_after_estimation_window():
    dates = pd.bdate_range("2020-01-01", periods=300)
    returns = pd.DataFrame({"EQ_A": 0.001, "EQ_B": -0.0002}, index=dates)
    daily, weights = oos_backtest(returns, method="equal_weight", window=252)
    assert daily.index.min() == dates[252]
    assert weights.index.min() == dates[252]
    assert (weights.sum(axis=1).round(10) == 1).all()


def test_crypto_style_backtest_accepts_365_day_window():
    dates = pd.date_range("2020-01-01", periods=500)
    returns = pd.DataFrame({"CR_A": 0.001, "CR_B": -0.0002}, index=dates)
    daily, weights = oos_backtest(
        returns, method="equal_weight", window=365, periods_per_year=365
    )
    assert daily.index.min() == dates[365]
    assert weights.index.min() == dates[365]


def test_metrics_capture_drawdown():
    result = performance_metrics(pd.Series([0.10, -0.20, 0.05]), periods_per_year=3)
    assert result["maximum_drawdown"] == pytest.approx(-0.20)


def test_risk_parity_is_long_only_fully_invested_and_equal_risk():
    covariance = pd.DataFrame(
        [[0.04, 0.006, 0.004], [0.006, 0.09, 0.012], [0.004, 0.012, 0.16]]
    ).to_numpy()
    weights = risk_parity_weights(covariance)
    contributions = risk_contributions(weights, covariance)

    assert weights.sum() == pytest.approx(1.0)
    assert (weights >= 0).all()
    assert contributions == pytest.approx([1 / 3] * 3, abs=1e-6)


def test_risk_parity_rejects_infeasible_max_weight():
    with pytest.raises(ValueError, match="incompatible"):
        risk_parity_weights(pd.DataFrame([[1.0, 0.0], [0.0, 1.0]]).to_numpy(), max_weight=0.4)


def test_maximum_sharpe_prefers_the_higher_return_asset_within_cap():
    dates = pd.bdate_range("2020-01-01", periods=80)
    alternating = np.tile([0.01, -0.009], 40)
    returns = pd.DataFrame(
        {"EQ_A": alternating + 0.001, "EQ_B": alternating - 0.001}, index=dates
    )
    _, weights = oos_backtest(
        returns, method="maximum_sharpe", window=60, max_weight=0.75
    )
    assert (weights["EQ_A"] > weights["EQ_B"]).all()
    assert weights.max().max() <= 0.75 + 1e-10


def test_ledoit_wolf_covariance_is_finite_psd_and_reports_valid_intensity():
    history = pd.DataFrame(
        {
            "A": [0.01, -0.02, 0.015, -0.01, 0.005],
            "B": [-0.01, 0.01, -0.005, 0.02, -0.015],
            "C": [0.03, -0.01, 0.01, -0.02, 0.00],
        }
    )
    covariance, intensity = ledoit_wolf_covariance(history)
    assert np.isfinite(covariance).all()
    assert np.linalg.eigvalsh(covariance).min() >= -1e-12
    assert 0 <= intensity <= 1


if __name__ == "__main__":
    test_imports()
    print("imports OK")
    try:
        test_data_loads()
        print("data load OK")
    except Exception as e:
        print("data load skipped/failed (need network or FINS_DATA_ZIP):", e)
