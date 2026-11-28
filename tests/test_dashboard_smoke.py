"""Streamlit runtime smoke test for every required dashboard page."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

PAGES = [
    'Overview',
    'Backtest',
    'Paper Trading',
    'Live Trading',
    'Broker Connections',
    'Trade Journal',
    'Strategy Configuration',
    'Risk Management',
    'AI Insights',
    'Strategy Comparison',
]


@pytest.fixture(scope='module')
def app():
    app_path = Path(__file__).resolve().parents[1] / 'dashboard' / 'app.py'
    test = AppTest.from_file(app_path, default_timeout=90)
    test.run()
    assert not test.exception
    return test


@pytest.mark.parametrize('page', PAGES)
def test_page_renders_without_exceptions(app, page):
    app.radio[0].set_value(page).run()
    assert [e.value for e in app.exception] == []


def test_required_page_labels(app):
    labels = list(app.radio[0].options)
    for page in PAGES:
        assert page in labels


def test_demo_data_loads_and_pages_render_with_candles():
    """The demo path must work even when real data pulls fail."""
    app_path = Path(__file__).resolve().parents[1] / 'dashboard' / 'app.py'
    test = AppTest.from_file(app_path, default_timeout=90).run()
    test.radio[1].set_value('Demo Data').run()

    assert [e.value for e in test.exception] == []
    assert test.session_state.get('data_loaded') is True
    assert len(test.session_state.get('current_data')) > 0

    for page in PAGES:
        test.radio[0].set_value(page).run()
        assert [e.value for e in test.exception] == [], page
