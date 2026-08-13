"""Reproduce Part B funds, sentiment innovation, tables, figures, and app data."""
# ruff: noqa: E402, I001

from __future__ import annotations

import gc
import itertools
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
REPO = ROOT.parents[1]
sys.path[:0] = [str(ROOT), str(REPO)]

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nltk
import numpy as np
import pandas as pd
from nltk.sentiment import SentimentIntensityAnalyzer
from src.etl import load_and_audit
from src.features import combined_returns_panel, daily_returns
from src.fusion import (
    apply_sentiment,
    apply_signal_matrix,
    coverage_adjusted_signals,
    deduct_transaction_costs,
    one_way_turnover,
    portfolio_returns,
)
from src.portfolios import oos_backtest, performance_metrics
from src.sentiment import (
    FINANCE_LEXICON,
    finance_sentiment_analyzer,
    market_fear_greed_index,
    score_headlines,
    sector_sentiment_index,
    sentiment_model_summary,
)

DATA, TABLES, FIGURES = (ROOT / "results" / x for x in ("data", "tables", "figures"))
BASELINE_METHODS = ("equal_weight", "minimum_variance", "maximum_sharpe", "risk_parity")
METHODS = (*BASELINE_METHODS, "minimum_variance_shrinkage")
COST_SCENARIOS = (0, 10, 25, 50)
DISCOVERY_END = pd.Timestamp("2022-12-31")
HOLDOUT_START = pd.Timestamp("2023-01-01")


def _save(fig, name):
    fig.tight_layout()
    fig.savefig(FIGURES / f"{name}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def _wide_returns(prices: pd.DataFrame, prefix: str) -> pd.DataFrame:
    panel = daily_returns(prices).pivot(index="date", columns="ticker", values="return")
    panel.columns = [f"{prefix}{ticker}" for ticker in panel.columns]
    return panel.sort_index()


def _period_metrics(returns: pd.Series, start=None, end=None) -> dict:
    sample = returns.loc[start:end].dropna()
    return performance_metrics(sample, periods_per_year=252)


def _evaluate_costs(
    model: str,
    gross: pd.Series,
    weights: pd.DataFrame,
) -> list[dict]:
    rows = []
    periods = {
        "Discovery (2021-2022)": (None, DISCOVERY_END),
        "Holdout (2023)": (HOLDOUT_START, None),
    }
    turnover = one_way_turnover(weights)
    for cost_bps in COST_SCENARIOS:
        net = deduct_transaction_costs(gross, weights, cost_bps)
        for period, (start, end) in periods.items():
            period_turnover = turnover.loc[start:end]
            rows.append(
                {
                    "model": model,
                    "period": period,
                    "cost_bps": cost_bps,
                    "average_rebalance_turnover": period_turnover.mean(),
                    "annualised_turnover": period_turnover.mean() * 12,
                    **_period_metrics(net, start, end),
                }
            )
    return rows


def _weight_diagnostics(weights: pd.DataFrame) -> dict[str, float]:
    turnover = one_way_turnover(weights)
    effective_holdings = 1.0 / weights.pow(2).sum(axis=1)
    return {
        "average_rebalance_turnover": turnover.mean(),
        "annualised_turnover": turnover.mean() * 12,
        "average_effective_holdings": effective_holdings.mean(),
        "average_largest_weight": weights.max(axis=1).mean(),
    }


def _sector_weight_history(
    weights: pd.DataFrame,
    fund: str,
    ticker_sector: pd.DataFrame,
) -> pd.DataFrame:
    asset_sector = {
        f"EQ_{row.ticker}": row.sector for row in ticker_sector.itertuples(index=False)
    }
    long = (
        weights.rename_axis("rebalance_date")
        .reset_index()
        .melt("rebalance_date", var_name="asset", value_name="weight")
    )
    long["sector"] = long["asset"].map(asset_sector).fillna("Crypto")
    history = (
        long.groupby(["rebalance_date", "sector"], observed=True)["weight"]
        .sum()
        .reset_index()
    )
    history.insert(1, "fund", fund)
    return history


def main():
    for folder in (DATA, TABLES, FIGURES):
        folder.mkdir(parents=True, exist_ok=True)
    clean = load_and_audit()

    equity_returns = _wide_returns(clean.equities, "EQ_")
    crypto_returns = _wide_returns(clean.crypto, "CR_")
    combined_returns = combined_returns_panel(clean.equities, clean.crypto)
    for panel in (equity_returns, crypto_returns, combined_returns):
        panel.index = pd.to_datetime(panel.index)

    families = {
        "Equity": (equity_returns, 252, 252),
        "Crypto": (crypto_returns, 365, 365),
        "Combined": (combined_returns, 252, 252),
    }
    ticker_sector = clean.equities[["ticker", "sector"]].drop_duplicates("ticker")
    fund_returns, fund_weights, sector_weight_frames, metrics = {}, [], [], []
    weight_lookup = {}
    for family, (panel, window, periods_per_year) in families.items():
        for method in METHODS:
            name = f"{family} {method.replace('_', ' ').title()}"
            daily, weights = oos_backtest(
                panel,
                method=method,
                window=window,
                periods_per_year=periods_per_year,
            )
            fund_returns[name] = daily
            weight_lookup[name] = weights
            sector_weight_frames.append(
                _sector_weight_history(weights, name, ticker_sector)
            )
            long = (
                weights.rename_axis("rebalance_date")
                .reset_index()
                .melt("rebalance_date", var_name="asset", value_name="weight")
            )
            long.insert(1, "fund", name)
            fund_weights.append(long)
            metrics.append(
                {
                    "fund": name,
                    "family": family,
                    "method": method,
                    "first_live_date": daily.index.min(),
                    "estimation_window_days": window,
                    "periods_per_year": periods_per_year,
                    **performance_metrics(daily, periods_per_year),
                }
            )

    # Score every article before ticker-day averaging, then move to the next
    # equity trading session. This implements the brief's information timing.
    try:
        plain_scores = score_headlines(clean.headlines, clean.equities["date"])
        finance_analyzer = finance_sentiment_analyzer()
    except LookupError:
        nltk.download("vader_lexicon", quiet=True)
        plain_scores = score_headlines(clean.headlines, clean.equities["date"])
        finance_analyzer = finance_sentiment_analyzer()
    finance_scores = score_headlines(
        clean.headlines, clean.equities["date"], analyzer=finance_analyzer
    )
    score_models = {"Plain VADER": plain_scores, "Finance VADER": finance_scores}
    model_summary = sentiment_model_summary(
        clean.headlines,
        {
            "Plain VADER": SentimentIntensityAnalyzer(),
            "Finance VADER": finance_analyzer,
        },
    )
    model_summary.to_csv(TABLES / "sentiment_model_comparison.csv", index=False)
    pd.DataFrame(
        sorted(FINANCE_LEXICON.items()), columns=["term", "sentiment_score"]
    ).to_csv(TABLES / "finance_lexicon.csv", index=False)

    sector_frames = []
    fear_greed_frames = []
    for model_name, model_scores in score_models.items():
        model_sector = sector_sentiment_index(model_scores)
        model_sector.insert(0, "model", model_name)
        sector_frames.append(model_sector)
        model_market = market_fear_greed_index(
            model_scores, trading_dates=clean.equities["date"]
        )
        model_market.insert(0, "model", model_name)
        fear_greed_frames.append(model_market)
    sector_models = pd.concat(sector_frames, ignore_index=True)
    fear_greed = pd.concat(fear_greed_frames, ignore_index=True)
    sector = sector_models.loc[sector_models["model"].eq("Plain VADER")].drop(
        columns="model"
    )
    sector_models.to_csv(DATA / "sector_sentiment_models.csv", index=False)
    fear_greed.to_csv(DATA / "market_fear_greed_index.csv", index=False)
    sector.to_csv(DATA / "sector_sentiment_index.csv", index=False)
    plain_scores.to_csv(DATA / "ticker_sentiment_signal.csv", index=False)

    base_name = "Equity Minimum Variance"
    base_weights = weight_lookup[base_name]
    base_returns = fund_returns[base_name]

    # A transparent raw-sentiment benchmark retained for comparison.
    raw_weights = apply_sentiment(base_weights, plain_scores)
    raw_returns = portfolio_returns(raw_weights, equity_returns).rename("Equity Sentiment Tilt")
    fund_returns[raw_returns.name] = raw_returns
    raw_long = (
        raw_weights.rename_axis("rebalance_date")
        .reset_index()
        .melt("rebalance_date", var_name="asset", value_name="weight")
    )
    raw_long.insert(1, "fund", raw_returns.name)
    fund_weights.append(raw_long)
    sector_weight_frames.append(
        _sector_weight_history(raw_weights, raw_returns.name, ticker_sector)
    )
    metrics.append(
        {
            "fund": raw_returns.name,
            "family": "Equity",
            "method": "sentiment_tilt",
            "first_live_date": raw_returns.index.min(),
            "estimation_window_days": 252,
            "periods_per_year": 252,
            **performance_metrics(raw_returns),
        }
    )

    # Tune only on 2021-2022 net Sharpe at 25 bps. The chosen configuration is
    # frozen before the untouched 2023 holdout is evaluated.
    tuning_rows = []
    signal_cache = {}
    for sentiment_model, model_scores in score_models.items():
        for window, coverage_k in itertools.product((21, 63), (1.0, 3.0, 5.0)):
            key = (sentiment_model, window, coverage_k)
            signal_cache[key] = coverage_adjusted_signals(
                model_scores,
                equity_returns.index,
                window=window,
                coverage_k=coverage_k,
                min_periods=max(10, window // 3),
            )
            for strength in (-0.50, -0.25, 0.25, 0.50):
                candidate_weights = apply_signal_matrix(
                    base_weights, signal_cache[key], strength=strength
                )
                candidate_gross = portfolio_returns(candidate_weights, equity_returns)
                candidate_net = deduct_transaction_costs(candidate_gross, candidate_weights, 25)
                discovery_metrics = _period_metrics(candidate_net, None, DISCOVERY_END)
                tuning_rows.append(
                    {
                        "sentiment_model": sentiment_model,
                        "window": window,
                        "coverage_k": coverage_k,
                        "strength": strength,
                        "selection_cost_bps": 25,
                        "average_rebalance_turnover": one_way_turnover(candidate_weights)
                        .loc[:DISCOVERY_END]
                        .mean(),
                        **discovery_metrics,
                    }
                )
    tuning = pd.DataFrame(tuning_rows).sort_values(
        ["sharpe_ratio", "annualised_return"], ascending=False
    )
    tuning.to_csv(TABLES / "sentiment_discovery_tuning.csv", index=False)
    selected = tuning.iloc[0]
    selected_key = (
        str(selected["sentiment_model"]),
        int(selected["window"]),
        float(selected["coverage_k"]),
    )
    selected_signals = signal_cache[selected_key]
    coverage_weights = apply_signal_matrix(
        base_weights,
        selected_signals,
        strength=float(selected["strength"]),
    )
    coverage_gross = portfolio_returns(coverage_weights, equity_returns).rename(
        "Coverage-Aware Sentiment Gross"
    )
    coverage_net = deduct_transaction_costs(coverage_gross, coverage_weights, 25).rename(
        "Equity Coverage-Aware Sentiment (25 bp)"
    )

    config = pd.DataFrame(
        [
            {
                "discovery_period": "2021-2022",
                "holdout_period": "2023",
                "selection_objective": "Discovery net Sharpe ratio",
                "selection_cost_bps": 25,
                "sentiment_model": str(selected["sentiment_model"]),
                "window": int(selected["window"]),
                "coverage_k": float(selected["coverage_k"]),
                "strength": float(selected["strength"]),
                "direction": "positive" if selected["strength"] > 0 else "contrarian",
                "max_weight": 0.20,
            }
        ]
    )
    config.to_csv(TABLES / "sentiment_innovation_config.csv", index=False)
    selected_signal_long = (
        selected_signals.stack()
        .rename("confidence_adjusted_signal")
        .rename_axis(["trading_date", "ticker"])
        .reset_index()
    )
    selected_signal_long.rename(
        columns={"confidence_adjusted_signal": "coverage_adjusted_z"}
    ).to_csv(DATA / "coverage_adjusted_signal.csv", index=False)

    # Precompute the signal evidence used by the deployed confidence view.
    selected_scores = score_models[str(selected["sentiment_model"])]
    selected_sector = sector_sentiment_index(selected_scores)
    ticker_evidence = selected_scores[
        ["trading_date", "ticker", "sector", "article_count", "signal"]
    ].rename(columns={"signal": "ticker_sentiment"})
    confidence_panel = selected_signal_long.merge(ticker_sector, on="ticker", how="left")
    confidence_panel = confidence_panel.merge(
        ticker_evidence,
        on=["trading_date", "ticker", "sector"],
        how="left",
    )
    confidence_panel["article_count"] = confidence_panel["article_count"].fillna(0).astype(int)
    confidence_panel["confidence"] = confidence_panel["article_count"] / (
        confidence_panel["article_count"] + float(selected["coverage_k"])
    )
    confidence_panel = confidence_panel.merge(
        selected_sector.rename(columns={"sentiment_index": "sector_sentiment"}),
        on=["trading_date", "sector"],
        how="left",
    )
    universe_count = ticker_sector.groupby("sector", observed=True)["ticker"].nunique()
    confidence_panel["sector_universe_count"] = (
        confidence_panel["sector"].map(universe_count).astype(int)
    )
    confidence_panel["sector_coverage_ratio"] = (
        confidence_panel["ticker_count"] / confidence_panel["sector_universe_count"]
    )
    confidence_panel.to_csv(DATA / "sentiment_confidence_panel.csv", index=False)

    # Compare the best discovery-selected configuration for each lexicon on the
    # untouched 2023 holdout. The 2023 data never select a model or parameter.
    lexicon_evaluation_rows = []
    for sentiment_model, model_tuning in tuning.groupby("sentiment_model", observed=True):
        model_choice = model_tuning.sort_values(
            ["sharpe_ratio", "annualised_return"], ascending=False
        ).iloc[0]
        model_key = (
            sentiment_model,
            int(model_choice["window"]),
            float(model_choice["coverage_k"]),
        )
        model_weights = apply_signal_matrix(
            base_weights,
            signal_cache[model_key],
            strength=float(model_choice["strength"]),
        )
        model_gross = portfolio_returns(model_weights, equity_returns)
        model_net = deduct_transaction_costs(model_gross, model_weights, 25)
        for period, start, end in (
            ("Discovery (2021-2022)", None, DISCOVERY_END),
            ("Holdout (2023)", HOLDOUT_START, None),
        ):
            lexicon_evaluation_rows.append(
                {
                    "sentiment_model": sentiment_model,
                    "period": period,
                    "cost_bps": 25,
                    "window": int(model_choice["window"]),
                    "coverage_k": float(model_choice["coverage_k"]),
                    "strength": float(model_choice["strength"]),
                    "annualised_turnover": one_way_turnover(model_weights).loc[start:end].mean()
                    * 12,
                    **_period_metrics(model_net, start, end),
                }
            )
    pd.DataFrame(lexicon_evaluation_rows).to_csv(
        TABLES / "sentiment_model_holdout.csv", index=False
    )

    evaluation_rows = []
    evaluation_rows.extend(_evaluate_costs("Base minimum variance", base_returns, base_weights))
    evaluation_rows.extend(_evaluate_costs("Raw sentiment tilt", raw_returns, raw_weights))
    evaluation_rows.extend(
        _evaluate_costs("Coverage-aware sentiment", coverage_gross, coverage_weights)
    )
    holdout_results = pd.DataFrame(evaluation_rows)
    holdout_results.to_csv(TABLES / "sentiment_holdout_results.csv", index=False)

    # Save every return/cost combination so deployment performs no backtesting.
    scenario_frames = []
    scenario_models = {
        "Base minimum variance": (base_returns, base_weights),
        "Raw sentiment tilt": (raw_returns, raw_weights),
        "Coverage-aware sentiment": (coverage_gross, coverage_weights),
    }
    for model, (gross_returns, model_weights) in scenario_models.items():
        for cost_bps in COST_SCENARIOS:
            scenario = deduct_transaction_costs(gross_returns, model_weights, cost_bps)
            frame = scenario.rename("return").rename_axis("date").reset_index()
            frame["model"] = model
            frame["cost_bps"] = cost_bps
            frame["period"] = np.where(
                frame["date"].le(DISCOVERY_END),
                "Discovery (2021-2022)",
                "Holdout (2023)",
            )
            scenario_frames.append(frame)
    pd.concat(scenario_frames, ignore_index=True).to_csv(
        DATA / "sentiment_cost_scenario_returns.csv", index=False
    )

    holdout_returns = pd.DataFrame(
        {
            "Base minimum variance (gross)": base_returns,
            "Raw sentiment tilt (net, 25 bp)": deduct_transaction_costs(
                raw_returns, raw_weights, 25
            ),
            "Coverage-aware sentiment (gross)": coverage_gross,
            "Coverage-aware sentiment (net, 25 bp)": coverage_net,
        }
    ).loc[HOLDOUT_START:]
    holdout_returns.rename_axis("date").to_csv(DATA / "sentiment_holdout_returns.csv")

    # Only the untouched holdout is exposed as the investable innovation fund;
    # the discovery track remains clearly labelled as model selection evidence.
    coverage_fund = coverage_net.loc[HOLDOUT_START:]
    fund_returns[coverage_fund.name] = coverage_fund
    coverage_long = (
        coverage_weights.loc[HOLDOUT_START:]
        .rename_axis("rebalance_date")
        .reset_index()
        .melt("rebalance_date", var_name="asset", value_name="weight")
    )
    coverage_long.insert(1, "fund", coverage_fund.name)
    fund_weights.append(coverage_long)
    sector_weight_frames.append(
        _sector_weight_history(
            coverage_weights.loc[HOLDOUT_START:], coverage_fund.name, ticker_sector
        )
    )
    metrics.append(
        {
            "fund": coverage_fund.name,
            "family": "Equity",
            "method": "coverage_aware_sentiment_net",
            "first_live_date": coverage_fund.index.min(),
            "estimation_window_days": 252,
            "periods_per_year": 252,
            **performance_metrics(coverage_fund),
        }
    )

    fusion_metrics = holdout_results.loc[
        (holdout_results["period"] == "Holdout (2023)")
        & (holdout_results["cost_bps"] == 25)
    ].copy()
    fusion_metrics.to_csv(TABLES / "fusion_comparison.csv", index=False)

    all_returns = pd.DataFrame(fund_returns).sort_index()
    all_returns.rename_axis("date").to_csv(DATA / "fund_returns.csv")
    pd.concat(fund_weights, ignore_index=True).to_csv(DATA / "fund_weights.csv", index=False)
    pd.concat(sector_weight_frames, ignore_index=True).to_csv(
        DATA / "fund_sector_weights.csv", index=False
    )
    metric_df = pd.DataFrame(metrics)
    metric_df.to_csv(TABLES / "performance_metrics.csv", index=False)

    robustness_rows = []
    for family in families:
        for method in ("minimum_variance", "minimum_variance_shrinkage"):
            fund = f"{family} {method.replace('_', ' ').title()}"
            robustness_rows.append(
                {
                    "family": family,
                    "method": method,
                    "fund": fund,
                    **metric_df.set_index("fund").loc[
                        fund,
                        [
                            "annualised_return",
                            "annualised_volatility",
                            "sharpe_ratio",
                            "maximum_drawdown",
                        ],
                    ].to_dict(),
                    **_weight_diagnostics(weight_lookup[fund]),
                }
            )
    pd.DataFrame(robustness_rows).to_csv(
        TABLES / "covariance_shrinkage_robustness.csv", index=False
    )

    # Release article text and tuning grids before Matplotlib allocates figure
    # canvases; this keeps the reproducible run within student-laptop memory.
    del clean, plain_scores, finance_scores, signal_cache, selected_signals
    gc.collect()

    growth = all_returns.apply(lambda series: (1 + series.dropna()).cumprod())
    fig, ax = plt.subplots(figsize=(10, 5.5))
    growth.plot(ax=ax, lw=1.25)
    ax.set(title="Out-of-sample growth of $1", xlabel="Date", ylabel="Portfolio value ($)")
    ax.legend(ncol=2, fontsize=8, frameon=False)
    ax.grid(axis="y", alpha=0.25)
    _save(fig, "growth_of_one")

    combined_growth = growth["Combined Minimum Variance"].dropna()
    dd = combined_growth / combined_growth.cummax() - 1
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.fill_between(dd.index, 100 * dd, 0, color="#D95F02", alpha=0.7)
    ax.set(title="Combined minimum-variance drawdown", xlabel="Date", ylabel="Drawdown (%)")
    _save(fig, "combined_minimum_variance_drawdown")

    fig, ax = plt.subplots(figsize=(9, 5.5))
    plotm = metric_df.sort_values("sharpe_ratio")
    ax.barh(plotm.fund, plotm.sharpe_ratio, color="#2F6B8A")
    ax.set(title="Out-of-sample Sharpe ratios", xlabel="Sharpe ratio", ylabel="")
    _save(fig, "fund_sharpe_ratios")

    fig, axes = plt.subplots(len(BASELINE_METHODS), 1, figsize=(10, 11), sharex=True)
    for ax, method in zip(axes, BASELINE_METHODS):
        w = weight_lookup[f"Combined {method.replace('_', ' ').title()}"]
        top = w.mean().nlargest(10).index
        w[top].plot.area(ax=ax, linewidth=0)
        ax.set(title=method.replace("_", " ").title(), ylabel="Weight")
        ax.legend(ncol=5, fontsize=7, frameon=False)
    _save(fig, "combined_weights_over_time")

    fig, ax = plt.subplots(figsize=(10, 5.5))
    for sector_name, group in sector.groupby("sector", observed=True):
        monthly = group.set_index("trading_date")["sentiment_index"].resample("ME").mean()
        ax.plot(monthly.index, monthly, label=sector_name, lw=1.2)
    ax.axhline(0, color="black", lw=0.7)
    ax.set(
        title="Lagged sector news-sentiment index",
        xlabel="Date",
        ylabel="Mean headline-level VADER score",
    )
    ax.legend(ncol=2, fontsize=8, frameon=False)
    _save(fig, "sector_sentiment_index")

    fig, ax = plt.subplots(figsize=(9, 4.8))
    (1 + holdout_returns.dropna()).cumprod().plot(ax=ax, lw=1.7)
    ax.set(
        title="Genuine 2023 holdout: base and sentiment funds",
        xlabel="Date",
        ylabel="Portfolio value (initial = 1.00)",
    )
    _save(fig, "fusion_before_after")

    holdout_sharpe = holdout_results.loc[
        holdout_results["period"].eq("Holdout (2023)")
    ].pivot(index="model", columns="cost_bps", values="sharpe_ratio")
    fig, ax = plt.subplots(figsize=(9, 4.8))
    x = np.arange(len(holdout_sharpe.index))
    width = 0.18
    for position, cost_bps in enumerate(COST_SCENARIOS):
        ax.bar(
            x + (position - 1.5) * width,
            holdout_sharpe[cost_bps],
            width,
            label=f"{cost_bps} bp",
        )
    ax.set_xticks(x, holdout_sharpe.index)
    ax.set(title="2023 holdout Sharpe after transaction costs", ylabel="Sharpe ratio")
    ax.legend(frameon=False, ncol=4)
    ax.axhline(0, color="black", lw=0.7)
    _save(fig, "sentiment_holdout_cost_sensitivity")

    print(config.to_string(index=False))
    print(
        holdout_results.loc[
            (holdout_results["period"] == "Holdout (2023)")
            & (holdout_results["cost_bps"] == 25),
            [
                "model",
                "annualised_return",
                "annualised_volatility",
                "sharpe_ratio",
                "maximum_drawdown",
            ],
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
