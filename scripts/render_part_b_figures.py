"""Render report figures from the precomputed Part B CSV artifacts."""
# ruff: noqa: I001

from __future__ import annotations

import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = ROOT / "results" / "data"
TABLES = ROOT / "results" / "tables"
FIGURES = ROOT / "results" / "figures"
METHODS = ("equal_weight", "minimum_variance", "maximum_sharpe", "risk_parity")


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIGURES / f"{name}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"rendered {name}", flush=True)


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    returns = pd.read_csv(DATA / "fund_returns.csv", parse_dates=["date"]).set_index("date")
    weights = pd.read_csv(DATA / "fund_weights.csv", parse_dates=["rebalance_date"])
    metrics = pd.read_csv(TABLES / "performance_metrics.csv")
    sector = pd.read_csv(DATA / "sector_sentiment_index.csv", parse_dates=["trading_date"])
    holdout_returns = pd.read_csv(
        DATA / "sentiment_holdout_returns.csv", parse_dates=["date"]
    ).set_index("date")
    holdout = pd.read_csv(TABLES / "sentiment_holdout_results.csv")
    fear_greed = pd.read_csv(
        DATA / "market_fear_greed_index.csv", parse_dates=["trading_date"]
    )
    model_holdout = pd.read_csv(TABLES / "sentiment_model_holdout.csv")
    shrinkage = pd.read_csv(TABLES / "covariance_shrinkage_robustness.csv")

    growth = returns.apply(lambda series: (1 + series.dropna()).cumprod())
    fig, ax = plt.subplots(figsize=(10, 5.5))
    growth.plot(ax=ax, lw=1.25)
    ax.set(title="Out-of-sample growth of $1", xlabel="Date", ylabel="Portfolio value ($)")
    ax.legend(ncol=2, fontsize=8, frameon=False)
    ax.grid(axis="y", alpha=0.25)
    save(fig, "growth_of_one")

    combined = growth["Combined Minimum Variance"].dropna()
    drawdown = combined / combined.cummax() - 1
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.fill_between(drawdown.index, 100 * drawdown, 0, color="#D95F02", alpha=0.7)
    ax.set(title="Combined minimum-variance drawdown", xlabel="Date", ylabel="Drawdown (%)")
    save(fig, "combined_minimum_variance_drawdown")

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ordered = metrics.sort_values("sharpe_ratio")
    ax.barh(ordered.fund, ordered.sharpe_ratio, color="#2F6B8A")
    ax.set(title="Out-of-sample Sharpe ratios", xlabel="Sharpe ratio", ylabel="")
    save(fig, "fund_sharpe_ratios")

    fig, axes = plt.subplots(4, 1, figsize=(10, 11), sharex=True)
    for ax, method in zip(axes, METHODS):
        fund = f"Combined {method.replace('_', ' ').title()}"
        wide = weights.loc[weights["fund"].eq(fund)].pivot(
            index="rebalance_date", columns="asset", values="weight"
        )
        top = wide.mean().nlargest(10).index
        wide[top].plot.area(ax=ax, linewidth=0)
        ax.set(title=method.replace("_", " ").title(), ylabel="Weight")
        ax.legend(ncol=5, fontsize=7, frameon=False)
    save(fig, "combined_weights_over_time")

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
    save(fig, "sector_sentiment_index")

    fig, ax = plt.subplots(figsize=(9, 4.8))
    (1 + holdout_returns.dropna()).cumprod().plot(ax=ax, lw=1.7)
    ax.set(
        title="Genuine 2023 holdout: base and sentiment funds",
        xlabel="Date",
        ylabel="Portfolio value (initial = 1.00)",
    )
    save(fig, "fusion_before_after")

    sharpe = holdout.loc[holdout["period"].eq("Holdout (2023)")].pivot(
        index="model", columns="cost_bps", values="sharpe_ratio"
    )
    fig, ax = plt.subplots(figsize=(9, 4.8))
    x = np.arange(len(sharpe.index))
    width = 0.18
    for position, cost_bps in enumerate((0, 10, 25, 50)):
        ax.bar(
            x + (position - 1.5) * width,
            sharpe[cost_bps],
            width,
            label=f"{cost_bps} bp",
        )
    ax.set_xticks(x, sharpe.index)
    ax.set(title="2023 holdout Sharpe after transaction costs", ylabel="Sharpe ratio")
    ax.legend(frameon=False, ncol=4)
    ax.axhline(0, color="black", lw=0.7)
    save(fig, "sentiment_holdout_cost_sensitivity")

    fig, ax = plt.subplots(figsize=(10, 4.8))
    for model, group in fear_greed.groupby("model", observed=True):
        ax.plot(
            group["trading_date"],
            group["relative_index_0_100"],
            label=model,
            lw=1.2,
        )
    ax.axhspan(0, 40, color="#D95F02", alpha=0.10)
    ax.axhspan(60, 100, color="#2F6B8A", alpha=0.10)
    ax.set(
        title="Expanding-window market Fear & Greed index",
        xlabel="Date",
        ylabel="Relative 21-session sentiment (0-100)",
        ylim=(0, 100),
    )
    ax.legend(frameon=False)
    save(fig, "market_fear_greed_index")

    holdout_models = model_holdout.loc[model_holdout["period"].eq("Holdout (2023)")]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(
        holdout_models["sentiment_model"],
        holdout_models["sharpe_ratio"],
        color=["#2F6B8A", "#7A5195"],
    )
    ax.axhline(0, color="black", lw=0.7)
    ax.set(
        title="Finance lexicon: untouched 2023 net holdout",
        xlabel="Discovery-selected sentiment model",
        ylabel="Sharpe ratio after 25 bp costs",
    )
    save(fig, "sentiment_model_holdout")

    robustness = shrinkage.pivot(index="family", columns="method", values="sharpe_ratio")
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    x = np.arange(len(robustness.index))
    ax.bar(x - 0.18, robustness["minimum_variance"], 0.36, label="Sample covariance")
    ax.bar(
        x + 0.18,
        robustness["minimum_variance_shrinkage"],
        0.36,
        label="Ledoit-Wolf shrinkage",
    )
    ax.set_xticks(x, robustness.index)
    ax.set(
        title="Minimum-variance covariance robustness",
        xlabel="Asset family",
        ylabel="Out-of-sample Sharpe ratio",
    )
    ax.legend(frameon=False)
    save(fig, "covariance_shrinkage_robustness")


if __name__ == "__main__":
    main()
