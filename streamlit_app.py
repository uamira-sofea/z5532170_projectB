"""NexusFunds investor dashboard using precomputed Part B artifacts."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from src.app_data import (
    allocated_portfolio,
    cost_scenario_panel,
    drawdown,
    growth_of_one,
    latest_holdings,
    latest_ticker_evidence,
    load_app_results,
    portfolio_metrics,
    sector_allocation_history,
    sentiment_panel,
)

ROOT = Path(__file__).resolve().parent
TAB_SLUGS = {
    "Overview": "overview",
    "Compare funds": "compare",
    "Fact sheet": "fact-sheet",
    "Build allocation": "allocation",
    "News sentiment": "sentiment",
}
SLUG_TABS = {slug: label for label, slug in TAB_SLUGS.items()}
PLOT_CONFIG = {"displaylogo": False, "displayModeBar": False, "responsive": True}

st.set_page_config(page_title="NexusFunds", page_icon="◆", layout="wide")


@st.cache_data(ttl=86_400, show_spinner=False)
def load_results() -> tuple[pd.DataFrame, ...]:
    return load_app_results(ROOT)


def style_figure(fig: go.Figure, *, y_title: str) -> go.Figure:
    """Apply one restrained visual system to investor charts."""
    has_title = bool(fig.layout.title.text)
    layout = dict(
        template="plotly_white",
        height=500,
        margin=dict(l=20, r=20, t=125 if has_title else 75, b=35),
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.13 if has_title else 1.02,
            x=0,
            title_text="",
        ),
        yaxis_title=y_title,
        xaxis_title=None,
    )
    if has_title:
        layout["title"] = dict(x=0, xanchor="left", y=0.98, yanchor="top")
    fig.update_layout(**layout)
    fig.update_xaxes(rangeslider_visible=True)
    return fig


def sync_view() -> None:
    label = st.session_state.get("main_view", "Overview")
    st.query_params["view"] = TAB_SLUGS.get(label, "overview")


def sync_fund() -> None:
    fund = st.session_state.get("fact_sheet_fund")
    if fund:
        st.query_params["fund"] = fund


(
    returns,
    weights,
    metrics,
    sentiment,
    holdout_results,
    holdout_returns,
    innovation_config,
    confidence_panel,
    cost_scenario_returns,
    fear_greed,
    sentiment_models,
    sentiment_model_holdout,
    shrinkage_robustness,
    sector_weights,
) = load_results()
fund_names = metrics["fund"].tolist()
baseline_track_count = int(
    metrics["method"]
    .isin(["equal_weight", "minimum_variance", "maximum_sharpe", "risk_parity"])
    .sum()
)
sample_start = returns.dropna(how="all").index.min()
sample_end = returns.dropna(how="all").index.max()
latest_sentiment_date = sentiment["trading_date"].max()

st.markdown(
    """
    <style>
    .nf-brand {
        align-items: center;
        display: flex;
        gap: 0.85rem;
        margin-bottom: 0.35rem;
    }
    .nf-logo {
        align-items: center;
        background: linear-gradient(135deg, #0f6ec7 0%, #b21f3a 100%);
        border-radius: 12px;
        box-shadow: 0 8px 24px rgba(15, 110, 199, 0.18);
        display: inline-flex;
        height: 58px;
        justify-content: center;
        width: 58px;
    }
    .nf-logo svg {
        height: 38px;
        width: 38px;
    }
    .nf-wordmark {
        color: #262b36;
        font-size: 4.4rem;
        font-weight: 760;
        letter-spacing: 0;
        line-height: 1;
    }
    .nf-subtitle {
        color: #4b5563;
        font-size: 1.18rem;
        line-height: 1.5;
        margin: 0.35rem 0 1.45rem;
        max-width: 980px;
    }
    @media (max-width: 760px) {
        .nf-logo {
            border-radius: 10px;
            height: 46px;
            width: 46px;
        }
        .nf-logo svg {
            height: 30px;
            width: 30px;
        }
        .nf-wordmark {
            font-size: 2.8rem;
        }
        .nf-subtitle {
            font-size: 1rem;
        }
    }
    </style>
    <div class="nf-brand">
        <div class="nf-logo" aria-hidden="true">
            <svg viewBox="0 0 64 64" role="img" aria-label="NexusFunds logo">
                <path d="M15 47V17l34 30V17" fill="none" stroke="white"
                    stroke-width="7" stroke-linecap="round" stroke-linejoin="round"/>
                <path d="M18 47h28" fill="none" stroke="white" stroke-width="7"
                    stroke-linecap="round"/>
                <circle cx="32" cy="32" r="6" fill="white"/>
            </svg>
        </div>
        <div class="nf-wordmark">NexusFunds</div>
    </div>
    <div class="nf-subtitle">
        Systematic fund construction with risk-based allocation, sentiment overlay,
        and 2023 holdout validation.
    </div>
    """,
    unsafe_allow_html=True,
)
st.markdown(
    "Compare baseline equity, crypto, and multi-asset funds, then test whether "
    "a cost-aware sentiment overlay improves out-of-sample outcomes."
)

requested_slug = st.query_params.get("view", "overview")
requested_tab = SLUG_TABS.get(requested_slug, "Overview")
initial_key = "main_view__initial_default"
if initial_key not in st.session_state:
    st.session_state[initial_key] = requested_tab
initial_tab = st.session_state[initial_key]
tabs = st.tabs(
    list(TAB_SLUGS),
    default=initial_tab,
    key="main_view",
    on_change=sync_view,
)
tab_overview, tab_compare, tab_fact, tab_allocate, tab_sentiment = tabs

if tab_overview.open:
    with tab_overview:
        st.subheader("Overview")
        st.markdown(
            "NexusFunds turns four years of equity, cryptocurrency, and financial-news data "
            "into transparent systematic funds with cost-aware sentiment validation."
        )

        evidence = st.columns(4)
        evidence[0].metric(
            "Backtest window", f"{sample_start:%b %Y} to {sample_end:%b %Y}"
        )
        evidence[1].metric(
            "Baseline strategies",
            f"{baseline_track_count}",
            delta=f"{len(fund_names) - baseline_track_count} additional strategies",
            delta_color="off",
        )
        evidence[2].metric(
            "Validation design",
            "2023 holdout",
            delta="2021-2022 discovery",
            delta_color="off",
        )
        evidence[3].metric(
            "Latest signal date", f"{latest_sentiment_date:%d %b %Y}"
        )
        st.caption(
            "Past-only monthly rebalancing. Lagged sentiment. 25 bp costs on the "
            "coverage-aware fund."
        )

        baseline_methods = {
            "equal_weight",
            "minimum_variance",
            "maximum_sharpe",
            "risk_parity",
        }
        baseline_metrics = metrics.loc[metrics["method"].isin(baseline_methods)].copy()
        best_baseline = baseline_metrics.loc[baseline_metrics["sharpe_ratio"].idxmax()]
        holdout_25 = holdout_results.loc[
            holdout_results["period"].eq("Holdout (2023)")
            & holdout_results["cost_bps"].eq(25)
        ].set_index("model")
        coverage_holdout = holdout_25.loc["Coverage-aware sentiment"]
        base_holdout = holdout_25.loc["Base minimum variance"]
        equity_count = weights.loc[
            weights["asset"].str.startswith("EQ_"), "asset"
        ].nunique()
        crypto_count = weights.loc[
            weights["asset"].str.startswith("CR_"), "asset"
        ].nunique()

        overview_cards = st.columns(4)
        overview_cards[0].metric(
            "Underlying assets",
            f"{equity_count + crypto_count}",
            delta=f"{equity_count} equities | {crypto_count} crypto",
            delta_color="off",
        )
        overview_cards[1].metric(
            "Investable baseline funds",
            f"{baseline_track_count}",
            delta=f"{len(metrics) - baseline_track_count} additional strategies",
            delta_color="off",
        )
        overview_cards[2].metric(
            "Best baseline Sharpe | 2021-2023",
            f"{best_baseline['sharpe_ratio']:.2f}",
            help=str(best_baseline["fund"]),
        )
        overview_cards[3].metric(
            "Coverage fund Sharpe | 2023 net 25 bp",
            f"{coverage_holdout['sharpe_ratio']:.3f}",
            delta=f"{coverage_holdout['sharpe_ratio'] - base_holdout['sharpe_ratio']:+.3f} vs base",
        )

        question_col, design_col = st.columns(2)
        with question_col:
            st.markdown("#### What the project delivers")
            st.markdown(
                "- Equity, crypto, and combined fund families.\n"
                "- Equal-weight, minimum-variance, maximum-Sharpe, and risk-parity methods.\n"
                "- Fund fact sheets and an exploratory multi-fund allocation tool.\n"
                "- A sector news index and coverage-aware sentiment fund.\n"
                "- Gross/net results, turnover, cost sensitivity, and downloadable evidence."
            )
        with design_col:
            st.markdown("#### How the evidence is protected")
            st.markdown(
                "- Portfolio weights use only prior observations in monthly walk-forward tests.\n"
                "- Crypto-only funds retain their native 365-day calendar.\n"
                "- Headlines are scored individually and lagged to the next equity session.\n"
                "- Sentiment settings are selected on 2021-2022 only.\n"
                "- The frozen model is evaluated on an untouched 2023 holdout."
            )

        scatter_data = baseline_metrics.assign(
            drawdown_magnitude=baseline_metrics["maximum_drawdown"].abs()
        )
        st.markdown("#### Baseline funds: return, volatility, and drawdown")
        overview_fig = px.scatter(
            scatter_data,
            x="annualised_volatility",
            y="annualised_return",
            color="family",
            size="drawdown_magnitude",
            hover_name="fund",
            hover_data={
                "sharpe_ratio": ":.2f",
                "maximum_drawdown": ":.1%",
                "method": True,
                "drawdown_magnitude": False,
            },
            labels={
                "annualised_volatility": "Annualised volatility",
                "annualised_return": "Annualised return",
                "family": "Asset family",
            },
        )
        overview_fig.update_xaxes(tickformat=".0%")
        overview_fig.update_yaxes(tickformat=".0%")
        overview_fig = style_figure(overview_fig, y_title="Annualised return")
        overview_fig.update_xaxes(rangeslider_visible=False)
        st.plotly_chart(
            overview_fig,
            width="stretch",
            config=PLOT_CONFIG,
            key="overview_risk_return_chart",
        )
        st.caption(
            "Bubble size represents maximum drawdown magnitude. Baseline fund results cover "
            "2021-2023; crypto uses 365-day annualisation, while equity and combined funds use 252."
        )

        st.markdown("#### Main findings")
        findings = st.columns(3)
        findings[0].info(
            f"**Diversification:** {best_baseline['fund']} records the strongest baseline "
            f"Sharpe ratio ({best_baseline['sharpe_ratio']:.2f}) in the full test window."
        )
        crypto_minimum = metrics.loc[metrics["fund"].eq("Crypto Minimum Variance")].iloc[0]
        findings[1].warning(
            "**Tail risk:** Crypto minimum variance has strong returns but still experiences "
            f"a {abs(crypto_minimum['maximum_drawdown']):.1%} maximum drawdown."
        )
        findings[2].info(
            "**Sentiment innovation:** A finance lexicon reclassifies neutral headlines and "
            "is tested separately on 2023 after costs; the result remains sample-dependent."
        )

        st.markdown("#### Explore the evidence")
        navigation = st.columns(4)
        navigation[0].markdown(
            "**Compare funds**  \nRank performance and inspect common-period growth."
        )
        navigation[1].markdown("**Fact sheet**  \nReview one fund's risk, growth, and holdings.")
        navigation[2].markdown(
            "**Build allocation**  \nCombine fund tracks over a shared live sample."
        )
        navigation[3].markdown(
            "**News sentiment**  \nInspect confidence, coverage, costs, and holdouts."
        )

if tab_compare.open:
    with tab_compare:
        st.subheader("Fund Comparison")
        filter_cols = st.columns([1, 2])
        families = filter_cols[0].multiselect(
            "Asset families",
            sorted(metrics["family"].unique()),
            default=sorted(metrics["family"].unique()),
            key="compare_families",
        )
        eligible = metrics.loc[metrics["family"].isin(families), "fund"].tolist()
        default_funds = [
            name
            for name in [
                "Equity Equal Weight",
                "Combined Minimum Variance",
                "Combined Risk Parity",
                "Equity Sentiment Tilt",
            ]
            if name in eligible
        ]
        selected_funds = filter_cols[1].multiselect(
            "Funds to compare",
            eligible,
            default=default_funds,
            key="compare_funds",
        )
        if not selected_funds:
            st.info("Select at least one fund to compare its evidence.")
        else:
            comparison = metrics.loc[metrics["fund"].isin(selected_funds)].copy()
            st.dataframe(
                comparison,
                column_order=(
                    "fund",
                    "family",
                    "annualised_return",
                    "annualised_volatility",
                    "sharpe_ratio",
                    "maximum_drawdown",
                    "first_live_date",
                ),
                column_config={
                    "fund": st.column_config.TextColumn("Fund", width="large"),
                    "family": "Asset family",
                    "annualised_return": st.column_config.NumberColumn(
                        "Annualised return", format="percent"
                    ),
                    "annualised_volatility": st.column_config.NumberColumn(
                        "Annualised volatility", format="percent"
                    ),
                    "sharpe_ratio": st.column_config.NumberColumn("Sharpe ratio", format="%.2f"),
                    "maximum_drawdown": st.column_config.NumberColumn(
                        "Maximum drawdown", format="percent"
                    ),
                    "first_live_date": st.column_config.DateColumn(
                        "First live date", format="DD MMM YYYY"
                    ),
                },
                hide_index=True,
                height=min(460, 38 + 35 * len(comparison)),
                width="stretch",
            )
            common_returns = returns[selected_funds].dropna(how="any")
            growth = growth_of_one(common_returns).rename_axis("Date").reset_index()
            long_growth = growth.melt("Date", var_name="Fund", value_name="Growth of $1")
            fig = px.line(
                long_growth,
                x="Date",
                y="Growth of $1",
                color="Fund",
                title="Growth of $1 over the common live period",
            )
            st.plotly_chart(
                style_figure(fig, y_title="Portfolio value ($)"),
                width="stretch",
                config=PLOT_CONFIG,
                key="compare_growth_chart",
            )
            st.download_button(
                "Download visible performance table",
                comparison.to_csv(index=False),
                file_name="nexusfunds_performance_comparison.csv",
                mime="text/csv",
                key="download_comparison",
            )

        st.divider()
        st.subheader("Covariance estimation sensitivity")
        st.dataframe(
            shrinkage_robustness,
            column_order=(
                "family",
                "method",
                "annualised_return",
                "annualised_volatility",
                "sharpe_ratio",
                "maximum_drawdown",
                "annualised_turnover",
                "average_effective_holdings",
                "average_largest_weight",
            ),
            column_config={
                "family": "Asset family",
                "method": "Covariance estimator",
                "annualised_return": st.column_config.NumberColumn(
                    "Annualised return", format="percent"
                ),
                "annualised_volatility": st.column_config.NumberColumn(
                    "Annualised volatility", format="percent"
                ),
                "sharpe_ratio": st.column_config.NumberColumn("Sharpe", format="%.2f"),
                "maximum_drawdown": st.column_config.NumberColumn(
                    "Maximum drawdown", format="percent"
                ),
                "annualised_turnover": st.column_config.NumberColumn(
                    "Annualised turnover", format="percent"
                ),
                "average_effective_holdings": st.column_config.NumberColumn(
                    "Effective holdings", format="%.1f"
                ),
                "average_largest_weight": st.column_config.NumberColumn(
                    "Average largest weight", format="percent"
                ),
            },
            hide_index=True,
            width="stretch",
        )
        st.caption(
            "Sample and Ledoit-Wolf covariance estimates use identical monthly walk-forward "
            "dates, windows, long-only constraints and zero-cost assumptions. Performance, "
            "turnover and concentration are reported together rather than selecting a winner."
        )

if tab_fact.open:
    with tab_fact:
        st.subheader("Fund Fact Sheet")
        requested_fund = st.query_params.get("fund", fund_names[0])
        if requested_fund not in fund_names:
            requested_fund = fund_names[0]
        fund = st.selectbox(
            "Select a fund",
            fund_names,
            index=fund_names.index(requested_fund),
            key="fact_sheet_fund",
            on_change=sync_fund,
        )
        row = metrics.set_index("fund").loc[fund]
        top = st.columns(2)
        bottom = st.columns(2)
        top[0].metric("Annualised return", f"{row.annualised_return:.1%}")
        top[1].metric("Annualised volatility", f"{row.annualised_volatility:.1%}")
        bottom[0].metric("Sharpe ratio (risk-free rate: 0%)", f"{row.sharpe_ratio:.2f}")
        bottom[1].metric("Maximum drawdown", f"{row.maximum_drawdown:.1%}")

        fund_returns = returns[fund].dropna()
        fact_growth = growth_of_one(fund_returns)
        fact_drawdown = drawdown(fund_returns)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=fact_growth.index, y=fact_growth, name="Growth of $1"))
        fig.add_trace(
            go.Scatter(
                x=fact_drawdown.index,
                y=fact_drawdown,
                name="Drawdown",
                yaxis="y2",
                fill="tozeroy",
                opacity=0.35,
            )
        )
        fig.update_layout(
            title=f"{fund}: out-of-sample path",
            yaxis2=dict(
                title="Drawdown",
                tickformat=".0%",
                overlaying="y",
                side="right",
                range=[min(-0.05, fact_drawdown.min() * 1.2), 0],
            ),
        )
        st.plotly_chart(
            style_figure(fig, y_title="Portfolio value ($)"),
            width="stretch",
            config=PLOT_CONFIG,
            key="fact_sheet_chart",
        )

        holdings = latest_holdings(weights, fund)
        st.markdown("#### Holdings profile")
        if holdings.empty:
            st.warning("No current holdings artifact is available for this fund.")
        else:
            latest_rebalance = holdings["rebalance_date"].max()
            top_holdings = holdings.head(10)
            top_5_weight = holdings.head(5)["weight"].sum()
            top_10_weight = top_holdings["weight"].sum()
            active_holdings = int(holdings["weight"].gt(0).sum())
            effective_holdings = 1 / (holdings["weight"].pow(2).sum())

            profile_cards = st.columns(4)
            profile_cards[0].metric(
                "Latest rebalance date", f"{latest_rebalance:%d %b %Y}"
            )
            profile_cards[1].metric("Active holdings", f"{active_holdings}")
            profile_cards[2].metric("Top 10 weight", f"{top_10_weight:.1%}")
            profile_cards[3].metric("Effective holdings", f"{effective_holdings:.1f}")

            profile_cols = st.columns(2)
            concentration = holdings.loc[holdings["weight"].gt(0), ["asset", "weight"]]
            concentration = concentration.sort_values("weight", ascending=False).copy()
            concentration["holding_rank"] = range(1, len(concentration) + 1)
            concentration["cumulative_weight"] = concentration["weight"].cumsum()
            holding_fig = px.line(
                concentration,
                x="holding_rank",
                y="cumulative_weight",
                markers=True,
                hover_name="asset",
                hover_data={"weight": ":.2%", "holding_rank": True},
                labels={
                    "holding_rank": "Number of largest holdings included",
                    "cumulative_weight": "Cumulative target weight",
                    "weight": "Target weight",
                },
            )
            holding_fig.add_shape(
                type="line",
                x0=1,
                x1=active_holdings,
                y0=1 / active_holdings,
                y1=1,
                line=dict(color="#9ca3af", dash="dash"),
            )
            holding_fig.add_annotation(
                x=active_holdings,
                y=1,
                text="Equal-weight reference",
                showarrow=False,
                xanchor="right",
                yanchor="bottom",
                font=dict(color="#6b7280", size=12),
            )
            holding_fig.update_yaxes(tickformat=".0%", range=[0, 1.02])
            holding_fig.update_traces(line=dict(color="#0f6ec7", width=3))
            holding_fig.update_layout(
                template="plotly_white",
                height=430,
                margin=dict(l=20, r=20, t=25, b=35),
                hovermode="x unified",
                showlegend=False,
            )
            profile_cols[0].markdown("#### Portfolio concentration curve")
            profile_cols[0].plotly_chart(
                holding_fig,
                width="stretch",
                config=PLOT_CONFIG,
                key="holdings_chart",
            )

            sector_history = sector_allocation_history(sector_weights, fund)
            if sector_history.empty:
                profile_cols[1].markdown("#### Current sector allocation")
                profile_cols[1].info(
                    "Sector allocation is not available for this selected fund."
                )
            else:
                latest_sector = (
                    sector_history.loc[sector_history.index.max()]
                    .dropna()
                    .sort_values()
                    .rename_axis("Sector")
                    .reset_index(name="Target weight")
                )
                sector_current_fig = px.pie(
                    latest_sector,
                    names="Sector",
                    values="Target weight",
                    hole=0.45,
                )
                sector_current_fig.update_traces(
                    textposition="inside",
                    textinfo="percent",
                    hovertemplate="%{label}<br>Target weight: %{percent}<extra></extra>",
                )
                sector_current_fig.update_layout(
                    template="plotly_white",
                    height=430,
                    margin=dict(l=20, r=20, t=25, b=35),
                    legend=dict(
                        orientation="h",
                        yanchor="bottom",
                        y=-0.18,
                        xanchor="left",
                        x=0,
                        title_text="",
                    ),
                )
                profile_cols[1].markdown("#### Current sector allocation")
                profile_cols[1].plotly_chart(
                    sector_current_fig,
                    width="stretch",
                    config=PLOT_CONFIG,
                    key="current_sector_allocation_chart",
                )

            st.caption(
                f"The top five holdings represent {top_5_weight:.1%} of the current "
                "target portfolio. Effective holdings converts concentration into the "
                "equivalent number of equal-weighted positions."
            )

            detail_cols = st.columns([1.25, 1])
            detail_cols[0].markdown("#### Current holdings table")
            detail_cols[0].dataframe(
                top_holdings,
                column_order=("asset", "weight", "rebalance_date"),
                column_config={
                    "asset": "Asset",
                    "weight": st.column_config.ProgressColumn(
                        "Target weight", format="percent", min_value=0, max_value=1
                    ),
                    "rebalance_date": st.column_config.DateColumn(
                        "Rebalance date", format="DD MMM YYYY"
                    ),
                },
                hide_index=True,
                height=min(430, 38 + 35 * len(top_holdings)),
                width="stretch",
            )
            smallest = holdings.sort_values(["weight", "asset"]).head(10)
            detail_cols[1].markdown("#### Smallest target holdings")
            detail_cols[1].dataframe(
                smallest,
                column_order=("asset", "weight", "rebalance_date"),
                column_config={
                    "asset": "Asset",
                    "weight": st.column_config.NumberColumn(
                        "Target weight", format="percent"
                    ),
                    "rebalance_date": st.column_config.DateColumn(
                        "Rebalance date", format="DD MMM YYYY"
                    ),
                },
                hide_index=True,
                height=min(430, 38 + 35 * len(smallest)),
                width="stretch",
            )
            st.download_button(
                "Download complete holdings",
                holdings.to_csv(index=False),
                file_name=f"{fund.lower().replace(' ', '_')}_holdings.csv",
                mime="text/csv",
                key="download_holdings",
            )

            if not sector_history.empty:
                st.markdown("#### Sector allocation through time")
                sector_plot = (
                    sector_history.rename_axis("Rebalance date")
                    .reset_index()
                    .melt(
                        "Rebalance date", var_name="Sector", value_name="Target weight"
                    )
                )
                sector_fig = px.area(
                    sector_plot,
                    x="Rebalance date",
                    y="Target weight",
                    color="Sector",
                    groupnorm=None,
                )
                sector_fig.update_yaxes(tickformat=".0%")
                st.plotly_chart(
                    style_figure(sector_fig, y_title="Target weight"),
                    width="stretch",
                    config=PLOT_CONFIG,
                    key="sector_allocation_chart",
                )
        st.caption(
            "Weights use the previous 252 decision days and rebalance monthly. "
            "Past out-of-sample performance does not guarantee future results."
        )

if tab_allocate.open:
    with tab_allocate:
        st.subheader("Portfolio Allocation")
        choices = st.multiselect(
            "Select funds",
            fund_names,
            default=["Equity Equal Weight", "Combined Risk Parity"],
            max_selections=5,
            key="allocation_funds",
        )
        if not choices:
            st.info("Select one to five funds to build an allocation.")
        else:
            with st.form("allocation_form"):
                st.caption("Enter allocation points; NexusFunds normalises them to 100%.")
                raw_allocations = {}
                allocation_columns = st.columns(min(3, len(choices)))
                for index, name in enumerate(choices):
                    raw_allocations[name] = allocation_columns[
                        index % len(allocation_columns)
                    ].slider(
                        name,
                        min_value=0,
                        max_value=100,
                        value=max(1, 100 // len(choices)),
                        key=f"allocation_{name}",
                    )
                submitted = st.form_submit_button("Apply allocation", type="primary")
            try:
                portfolio, normalised = allocated_portfolio(returns, raw_allocations)
            except ValueError as exc:
                st.warning(str(exc))
            else:
                if submitted:
                    st.toast("Allocation updated")
                allocation_table = normalised.rename("Allocation").rename_axis("Fund").reset_index()
                st.dataframe(
                    allocation_table,
                    column_config={
                        "Fund": st.column_config.TextColumn("Fund", width="large"),
                        "Allocation": st.column_config.ProgressColumn(
                            "Normalised allocation",
                            format="percent",
                            min_value=0,
                            max_value=1,
                        ),
                    },
                    hide_index=True,
                    height=38 + 35 * len(allocation_table),
                    width="stretch",
                )
                allocation_metrics = portfolio_metrics(portfolio)
                metric_cols = st.columns(2)
                metric_cols[0].metric(
                    "Annualised return", f"{allocation_metrics['annualised_return']:.1%}"
                )
                metric_cols[1].metric(
                    "Annualised volatility",
                    f"{allocation_metrics['annualised_volatility']:.1%}",
                )
                metric_cols = st.columns(2)
                metric_cols[0].metric(
                    "Sharpe ratio (risk-free rate: 0%)",
                    f"{allocation_metrics['sharpe_ratio']:.2f}",
                )
                metric_cols[1].metric(
                    "Maximum drawdown", f"{allocation_metrics['maximum_drawdown']:.1%}"
                )
                allocation_growth = growth_of_one(portfolio)
                fig = px.line(
                    x=allocation_growth.index,
                    y=allocation_growth.values,
                    title="Historical growth of the selected allocation",
                    labels={"x": "Date", "y": "Growth of $1"},
                )
                fig.update_traces(name="Selected allocation", showlegend=True)
                st.plotly_chart(
                    style_figure(fig, y_title="Portfolio value ($)"),
                    width="stretch",
                    config=PLOT_CONFIG,
                    key="allocation_growth_chart",
                )
                download = pd.DataFrame(
                    {"date": portfolio.index, "portfolio_return": portfolio.values}
                )
                st.download_button(
                    "Download allocation returns",
                    download.to_csv(index=False),
                    file_name="nexusfunds_allocation_returns.csv",
                    mime="text/csv",
                    key="download_allocation",
                )
                st.caption(
                    "The calculation uses the common live period and excludes fund-level "
                    "rebalancing costs, tax, and personalised suitability constraints."
                )

if tab_sentiment.open:
    with tab_sentiment:
        st.subheader("News Sentiment Analytics")
        st.markdown("#### Market Fear & Greed")
        gauge_model = st.radio(
            "Sentiment model",
            ["Plain VADER", "Finance VADER"],
            horizontal=True,
            key="fear_greed_model",
        )
        gauge_history = fear_greed.loc[
            fear_greed["model"].eq(gauge_model)
        ].dropna(subset=["relative_index_0_100"])
        latest_gauge = gauge_history.iloc[-1]
        gauge_value = float(latest_gauge["relative_index_0_100"])
        if gauge_value < 20:
            gauge_label = "Extreme fear"
        elif gauge_value < 40:
            gauge_label = "Fear"
        elif gauge_value <= 60:
            gauge_label = "Neutral"
        elif gauge_value <= 80:
            gauge_label = "Greed"
        else:
            gauge_label = "Extreme greed"
        gauge_cols = st.columns([1, 1.4])
        with gauge_cols[0]:
            gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=gauge_value,
                    number={"suffix": " / 100"},
                    title={"text": f"{gauge_label}<br><sup>21-session relative index</sup>"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": "#2F6B8A"},
                        "steps": [
                            {"range": [0, 40], "color": "#FADBD8"},
                            {"range": [40, 60], "color": "#F4F6F7"},
                            {"range": [60, 100], "color": "#D5F5E3"},
                        ],
                    },
                )
            )
            gauge.update_layout(height=320, margin=dict(l=25, r=25, t=75, b=20))
            st.plotly_chart(
                gauge,
                width="stretch",
                config=PLOT_CONFIG,
                key="fear_greed_gauge",
            )
        with gauge_cols[1]:
            gauge_cards = st.columns(2)
            gauge_date = pd.Timestamp(latest_gauge["trading_date"])
            gauge_cards[0].metric("Latest signal date", f"{gauge_date:%d %b %Y}")
            gauge_cards[1].metric(
                "Expanding-window z-score", f"{latest_gauge['expanding_z']:+.2f} z"
            )
            gauge_cards[0].metric(
                "Tickers represented that day", f"{int(latest_gauge['ticker_count'])} of 50"
            )
            gauge_cards[1].metric(
                "Supporting headlines that day", f"{int(latest_gauge['headline_count'])}"
            )
            st.caption(
                "The 0-100 reading is the expanding percentile of the 21-session market "
                "sentiment average. Higher values mean more optimistic news than the market's "
                "own history. It is relative—not a raw positivity scale—and uses no future data."
            )
        gauge_plot = gauge_history[
            ["trading_date", "relative_index_0_100"]
        ].rename(
            columns={
                "trading_date": "Date",
                "relative_index_0_100": "Relative Fear & Greed",
            }
        )
        gauge_fig = px.line(
            gauge_plot,
            x="Date",
            y="Relative Fear & Greed",
            title=f"{gauge_model}: expanding 21-session Fear & Greed history",
        )
        gauge_fig.add_hrect(y0=0, y1=40, fillcolor="#FADBD8", opacity=0.25, line_width=0)
        gauge_fig.add_hrect(y0=60, y1=100, fillcolor="#D5F5E3", opacity=0.25, line_width=0)
        st.plotly_chart(
            style_figure(gauge_fig, y_title="Relative index (0-100)"),
            width="stretch",
            config=PLOT_CONFIG,
            key="fear_greed_history",
        )

        st.markdown("#### Plain versus finance-extended VADER")
        neutral_comparison = sentiment_models.copy()
        st.dataframe(
            neutral_comparison,
            column_order=(
                "model",
                "headline_count",
                "mean_score",
                "neutral_share",
                "changed_from_plain_share",
                "plain_neutral_reclassified_share",
            ),
            column_config={
                "model": "Sentiment model",
                "headline_count": st.column_config.NumberColumn(
                    "Headlines", format=",%d"
                ),
                "mean_score": st.column_config.NumberColumn("Mean score", format="%.3f"),
                "neutral_share": st.column_config.NumberColumn(
                    "Neutral headlines", format="percent"
                ),
                "changed_from_plain_share": st.column_config.NumberColumn(
                    "Scores changed vs plain", format="percent"
                ),
                "plain_neutral_reclassified_share": st.column_config.NumberColumn(
                    "Plain-neutral reclassified", format="percent"
                ),
            },
            hide_index=True,
            height=108,
            width="stretch",
        )
        lexicon_holdout = sentiment_model_holdout.loc[
            sentiment_model_holdout["period"].eq("Holdout (2023)")
        ]
        st.dataframe(
            lexicon_holdout,
            column_order=(
                "sentiment_model",
                "window",
                "coverage_k",
                "strength",
                "annualised_return",
                "annualised_volatility",
                "sharpe_ratio",
                "maximum_drawdown",
                "annualised_turnover",
            ),
            column_config={
                "sentiment_model": "Discovery-selected model",
                "window": "Window (sessions)",
                "coverage_k": "Coverage k",
                "strength": "Tilt strength",
                "annualised_return": st.column_config.NumberColumn(
                    "2023 net return", format="percent"
                ),
                "annualised_volatility": st.column_config.NumberColumn(
                    "2023 volatility", format="percent"
                ),
                "sharpe_ratio": st.column_config.NumberColumn(
                    "2023 Sharpe", format="%.2f"
                ),
                "maximum_drawdown": st.column_config.NumberColumn(
                    "2023 max drawdown", format="percent"
                ),
                "annualised_turnover": st.column_config.NumberColumn(
                    "Annualised turnover", format="percent"
                ),
            },
            hide_index=True,
            height=108,
            width="stretch",
        )
        st.caption(
            "Each model selects its own window, coverage parameter and tilt only on "
            "2021-2022 net Sharpe at 25 bp. The displayed 2023 comparison is untouched "
            "holdout evidence, not a second tuning stage."
        )

        st.divider()
        sentiment_cols = st.columns([2, 1])
        all_sectors = sorted(sentiment["sector"].unique())
        sectors = sentiment_cols[0].multiselect(
            "Sectors",
            all_sectors,
            default=[
                sector for sector in ["Tech", "Financials", "Energy"] if sector in all_sectors
            ],
            key="sentiment_sectors",
        )
        window = sentiment_cols[1].slider(
            "Smoothing window (trading days)",
            min_value=5,
            max_value=63,
            value=21,
            step=2,
            key="sentiment_window",
        )
        if not sectors:
            st.info("Select at least one sector to inspect its news sentiment.")
        else:
            daily, rolling = sentiment_panel(sentiment, sectors, window)
            latest = (
                sentiment.loc[sentiment["sector"].isin(sectors)]
                .sort_values("trading_date")
                .groupby("sector", observed=True)
                .tail(1)
                .set_index("sector")
            )
            latest["rolling_sentiment"] = rolling.ffill().iloc[-1].reindex(latest.index)
            latest_table = latest.reset_index().loc[
                :,
                [
                    "sector",
                    "trading_date",
                    "rolling_sentiment",
                    "ticker_count",
                    "headline_count",
                ],
            ]
            st.dataframe(
                latest_table,
                column_config={
                    "sector": "Sector",
                    "trading_date": st.column_config.DateColumn(
                        "Latest signal date", format="DD MMM YYYY"
                    ),
                    "rolling_sentiment": st.column_config.NumberColumn(
                        f"{window}-day mean score", format="%.3f"
                    ),
                    "ticker_count": st.column_config.NumberColumn(
                        "Tickers represented", format="%d"
                    ),
                    "headline_count": st.column_config.NumberColumn(
                        "Headlines represented", format="%d"
                    ),
                },
                hide_index=True,
                height=38 + 35 * len(latest_table),
                width="stretch",
            )
            plot = (
                rolling.rename_axis("Date")
                .reset_index()
                .melt("Date", var_name="Sector", value_name="Sentiment")
            )
            st.markdown(f"#### Lagged sector sentiment, {window}-trading-day mean")
            fig = px.line(
                plot,
                x="Date",
                y="Sentiment",
                color="Sector",
            )
            fig.add_hline(y=0, line_width=1, line_dash="dash", line_color="#555555")
            st.plotly_chart(
                style_figure(fig, y_title="Mean VADER compound score (-1 to +1)"),
                width="stretch",
                config=PLOT_CONFIG,
                key="sentiment_chart",
            )
            visible = sentiment.loc[sentiment["sector"].isin(sectors)].copy()
            st.download_button(
                "Download visible sentiment data",
                visible.to_csv(index=False),
                file_name="nexusfunds_sector_sentiment.csv",
                mime="text/csv",
                key="download_sentiment",
            )
            st.caption(
                "Higher scores indicate more positive language. Headlines are scored "
                "individually, averaged by ticker-day, lagged to the next equity session, and "
                "left missing when no headline is available. The index is descriptive, "
                "not a causal return forecast."
            )

        st.divider()
        st.subheader("Sentiment confidence & costs")
        chosen = innovation_config.iloc[0]
        signal_controls = st.columns(2)
        available_tickers = sorted(confidence_panel["ticker"].dropna().unique())
        selected_ticker = signal_controls[0].selectbox(
            "Ticker confidence signal",
            available_tickers,
            index=available_tickers.index("NVDA") if "NVDA" in available_tickers else 0,
            key="confidence_ticker",
        )
        available_sectors = sorted(sentiment["sector"].dropna().unique())
        selected_sector = signal_controls[1].selectbox(
            "Sector coverage signal",
            available_sectors,
            index=available_sectors.index("Tech") if "Tech" in available_sectors else 0,
            key="confidence_sector",
        )

        ticker_snapshot = latest_ticker_evidence(confidence_panel, selected_ticker)
        sector_snapshot = (
            sentiment.loc[sentiment["sector"].eq(selected_sector)]
            .sort_values("trading_date")
            .iloc[-1]
        )
        sector_universe = int(
            confidence_panel.loc[
                confidence_panel["sector"].eq(selected_sector), "sector_universe_count"
            ].max()
        )
        sector_coverage = float(sector_snapshot["ticker_count"]) / sector_universe

        ticker_cards = st.columns(4)
        ticker_date = pd.Timestamp(ticker_snapshot["trading_date"])
        ticker_cards[0].metric(
            f"{selected_ticker} sentiment | {ticker_date:%d %b %Y}",
            f"{ticker_snapshot['ticker_sentiment']:+.3f}",
        )
        ticker_cards[1].metric(
            "Supporting headlines",
            f"{int(ticker_snapshot['article_count'])}",
        )
        ticker_cards[2].metric(
            "Article-count confidence",
            f"{ticker_snapshot['confidence']:.0%}",
        )
        ticker_cards[3].metric(
            "Confidence-adjusted signal",
            f"{ticker_snapshot['confidence_adjusted_signal']:+.2f} z",
        )

        sector_cards = st.columns(3)
        sector_date = pd.Timestamp(sector_snapshot["trading_date"])
        sector_cards[0].metric(
            f"{selected_sector} sentiment | {sector_date:%d %b %Y}",
            f"{sector_snapshot['sentiment_index']:+.3f}",
        )
        sector_cards[1].metric(
            "Sector tickers represented",
            f"{int(sector_snapshot['ticker_count'])} of {sector_universe}",
        )
        sector_cards[2].metric(
            "Sector supporting headlines",
            f"{int(sector_snapshot['headline_count'])}",
        )
        if sector_coverage < 0.50 or int(sector_snapshot["ticker_count"]) < 3:
            st.warning(
                f"Thin {selected_sector} coverage: only {sector_coverage:.0%} of the sector "
                "universe is represented. Treat the sector fallback with lower confidence."
            )
        else:
            st.success(
                f"{selected_sector} coverage is broad enough for the sector fallback: "
                f"{sector_coverage:.0%} of constituent tickers are represented."
            )

        st.markdown("#### Cost-aware discovery and holdout evidence")
        st.caption(
            "Window, coverage shrinkage and tilt direction/strength were selected only on "
            "2021-2022 net Sharpe at 25 bp. They were then frozen before evaluating 2023."
        )
        performance_controls = st.columns(3)
        selected_period = performance_controls[0].radio(
            "Evaluation period",
            ["Holdout (2023)", "Discovery (2021-2022)"],
            horizontal=True,
            key="sentiment_evaluation_period",
        )
        performance_basis = performance_controls[1].radio(
            "Performance basis",
            ["Net of selected cost", "Gross"],
            horizontal=True,
            key="sentiment_performance_basis",
        )
        assumed_cost = performance_controls[2].select_slider(
            "Transaction cost (basis points)",
            options=[0, 10, 25, 50],
            value=25,
            disabled=performance_basis == "Gross",
            key="sentiment_cost_bps",
        )
        applied_cost = 0 if performance_basis == "Gross" else int(assumed_cost)
        scenario = cost_scenario_panel(
            cost_scenario_returns,
            period=selected_period,
            cost_bps=applied_cost,
        )
        scenario_growth = growth_of_one(scenario).rename_axis("Date").reset_index()
        scenario_long = scenario_growth.melt(
            "Date", var_name="Fund", value_name="Growth of $1"
        )
        scenario_fig = px.line(
            scenario_long,
            x="Date",
            y="Growth of $1",
            color="Fund",
            title=f"{selected_period}: {performance_basis.lower()} performance",
        )
        st.plotly_chart(
            style_figure(scenario_fig, y_title="Portfolio value ($)"),
            width="stretch",
            config=PLOT_CONFIG,
            key="sentiment_cost_scenario_chart",
        )

        scenario_table = holdout_results.loc[
            holdout_results["period"].eq(selected_period)
            & holdout_results["cost_bps"].eq(applied_cost),
            [
                "model",
                "cost_bps",
                "annualised_return",
                "annualised_volatility",
                "sharpe_ratio",
                "maximum_drawdown",
                "annualised_turnover",
            ],
        ]
        coverage_row = scenario_table.loc[
            scenario_table["model"].eq("Coverage-aware sentiment")
        ].iloc[0]
        implementation_cards = st.columns(4)
        implementation_cards[0].metric("Applied transaction cost", f"{applied_cost} bp")
        implementation_cards[1].metric(
            "Coverage fund annualised turnover",
            f"{coverage_row['annualised_turnover']:.0%}",
        )
        implementation_cards[2].metric(
            "Rolling standardisation", f"{int(chosen['window'])} sessions"
        )
        implementation_cards[3].metric(
            "Frozen tilt",
            f"{chosen['strength']:+.2f} ({chosen['direction']})",
        )
        if selected_period == "Discovery (2021-2022)":
            st.info(
                "Discovery results were used for model selection and are not unbiased test "
                "evidence. Switch to Holdout (2023) for the genuine unseen evaluation."
            )
        else:
            st.info(
                "The 2023 holdout was not used to choose the window, shrinkage parameter, "
                "tilt direction, or tilt strength."
            )

        st.dataframe(
            scenario_table,
            column_config={
                "model": "Fund",
                "cost_bps": st.column_config.NumberColumn("Cost (bp)", format="%d"),
                "annualised_return": st.column_config.NumberColumn(
                    "Annualised return", format="percent"
                ),
                "annualised_volatility": st.column_config.NumberColumn(
                    "Annualised volatility", format="percent"
                ),
                "sharpe_ratio": st.column_config.NumberColumn("Sharpe", format="%.2f"),
                "maximum_drawdown": st.column_config.NumberColumn(
                    "Maximum drawdown", format="percent"
                ),
                "annualised_turnover": st.column_config.NumberColumn(
                    "Annualised turnover", format="percent"
                ),
            },
            hide_index=True,
            width="stretch",
        )
        st.download_button(
            "Download selected confidence and cost evidence",
            scenario_table.to_csv(index=False),
            file_name="nexusfunds_sentiment_confidence_costs.csv",
            mime="text/csv",
            key="download_sentiment_confidence_costs",
        )
