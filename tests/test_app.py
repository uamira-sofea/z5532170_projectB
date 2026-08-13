"""Streamlit smoke tests for every NexusFunds investor view."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parents[1] / "streamlit_app.py"

VIEW_TITLES = {
    "overview": "Overview",
    "compare": "Fund Comparison",
    "fact-sheet": "Fund Fact Sheet",
    "allocation": "Portfolio Allocation",
    "sentiment": "News Sentiment Analytics",
}


def run_view(view: str) -> AppTest:
    app = AppTest.from_file(str(APP_PATH), default_timeout=30)
    app.query_params["view"] = view
    app.run()
    assert not app.exception
    assert [tab.label for tab in app.tabs] == [
        "Overview",
        "Compare funds",
        "Fact sheet",
        "Build allocation",
        "News sentiment",
    ]
    return app


@pytest.mark.parametrize(
    ("view", "multiselects", "selectboxes", "minimum_charts"),
    [
        ("overview", 0, 0, 1),
        ("compare", 2, 0, 1),
        ("fact-sheet", 0, 1, 2),
        ("allocation", 1, 0, 1),
        ("sentiment", 1, 2, 4),
    ],
)
def test_each_investor_view_renders(view, multiselects, selectboxes, minimum_charts):
    app = run_view(view)
    assert any(title.value == VIEW_TITLES[view] for title in app.subheader)
    assert len(app.multiselect) == multiselects
    assert len(app.selectbox) == selectboxes
    assert len(app.get("plotly_chart")) >= minimum_charts


def test_invalid_shared_view_falls_back_to_overview():
    app = run_view("not-a-real-view")
    assert any(
        "What the project delivers" in markdown.value
        for markdown in app.markdown
    )


def test_overview_is_the_default_view():
    app = AppTest.from_file(str(APP_PATH), default_timeout=30).run()
    assert not app.exception
    assert app.tabs[0].label == "Overview"
    assert any("2023 holdout validation" in markdown.value for markdown in app.markdown)
    assert any(
        "What the project delivers" in markdown.value
        for markdown in app.markdown
    )


def test_fact_sheet_fund_picker_changes_fund_without_error():
    app = run_view("fact-sheet")
    app.selectbox(key="fact_sheet_fund").select("Combined Risk Parity").run()
    assert not app.exception
    assert app.selectbox(key="fact_sheet_fund").value == "Combined Risk Parity"
    assert any(
        "Holdings profile" in markdown.value
        for markdown in app.markdown
    )
    assert len(app.get("plotly_chart")) >= 3


def test_compare_view_contains_covariance_evidence():
    app = run_view("compare")
    assert any(
        "Covariance estimation sensitivity" in subheader.value
        for subheader in app.subheader
    )


def test_sentiment_confidence_controls_switch_ticker_sector_and_period():
    app = run_view("sentiment")
    assert any("Thin Tech coverage" in warning.value for warning in app.warning)
    app.selectbox(key="confidence_ticker").select("ADBE")
    app.selectbox(key="confidence_sector").select("RealEstate")
    app.radio(key="sentiment_evaluation_period").set_value("Discovery (2021-2022)")
    app.radio(key="sentiment_performance_basis").set_value("Gross")
    app.run()

    assert not app.exception
    assert app.selectbox(key="confidence_ticker").value == "ADBE"
    assert app.selectbox(key="confidence_sector").value == "RealEstate"
    assert app.radio(key="sentiment_evaluation_period").value == "Discovery (2021-2022)"
    assert app.radio(key="sentiment_performance_basis").value == "Gross"
    assert app.radio(key="fear_greed_model").value == "Plain VADER"
    assert any("Plain versus finance-extended VADER" in m.value for m in app.markdown)
