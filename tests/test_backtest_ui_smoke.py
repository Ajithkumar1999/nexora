"""AppTest coverage for the real Backtest page workflow."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

APP_PATH = Path(__file__).resolve().parents[1] / 'dashboard' / 'app.py'

KPI_LABELS = {
    'Total Net P&L', 'Total Return %', 'Win Rate %', 'Profit Factor',
    'Total Trades', 'Winning Trades', 'Losing Trades',
    'Average Profit / Trade', 'Average Loss / Trade', 'Expectancy',
    'Maximum Drawdown', 'Sharpe Ratio', 'Sortino Ratio', 'Average R:R',
    'Largest Win', 'Largest Loss', 'Total Trading Costs',
}


def loaded_backtest_app():
    test = AppTest.from_file(str(APP_PATH), default_timeout=240).run()
    test.radio[1].set_value('Demo Data').run()
    test.radio[0].set_value('Backtest').run()
    assert [exception.value for exception in test.exception] == []
    return test


def click_run(test, label='Run Backtest'):
    test.button(key=f'FormSubmitter:bt_configuration_form-{label}').click().run()
    assert [exception.value for exception in test.exception] == []


def test_run_backtest_renders_real_kpis_charts_and_trades():
    test = loaded_backtest_app()
    test.selectbox(key='bt_period').set_value('1 Month')
    click_run(test)

    results = test.session_state['backtest_results']
    assert '1M' in results
    result = results['1M']
    assert result['success'] is True
    assert result['run_id']
    assert result['metrics']['total_trades'] == len(result['trades'])
    assert result['actual_start'] and result['actual_end']

    rendered_labels = {metric.label for metric in test.metric}
    assert KPI_LABELS.issubset(rendered_labels)
    assert len(test.get('plotly_chart')) == 9
    assert any('Trade-by-trade results' == item.value for item in test.subheader)
    assert len(test.session_state['backtest_experiments']) == 1


def test_changing_lots_produces_a_new_result_with_scaled_quantity():
    test = loaded_backtest_app()
    test.selectbox(key='bt_period').set_value('1 Month')
    click_run(test)
    first = test.session_state['backtest_results']['1M']

    test.selectbox(key='bt_lots').set_value(3)
    test.number_input(key='bt_lot_size').set_value(65)
    click_run(test)
    second = test.session_state['backtest_results']['1M']

    assert second['run_id'] != first['run_id']
    assert second['config']['lots'] == 3
    assert second['config']['lot_size'] == 65
    assert all(trade['quantity'] == 195 for trade in second['trades'])
    assert len(test.session_state['backtest_experiments']) == 2
    assert test.session_state['bt_last_run']['run_id'] == second['run_id']


def test_custom_period_uses_selected_dates_and_real_candles():
    test = loaded_backtest_app()
    data = test.session_state['current_data']
    days = sorted(set(data.index.date))
    start, end = days[0].isoformat(), days[1].isoformat()
    test.session_state['bt_period'] = 'Custom Date Range'
    test.session_state['bt_custom_start'] = days[0]
    test.session_state['bt_custom_end'] = days[1]
    test.run()
    click_run(test)

    result = test.session_state['backtest_results']['custom']
    assert result['success'] is True
    assert pd.Timestamp(result['actual_start']).date().isoformat() == start
    assert pd.Timestamp(result['actual_end']).date().isoformat() == end
    assert result['num_trading_days'] == 2
    assert result['data_points'] == int(
        sum(date in days[:2] for date in data.index.date))


def test_run_all_periods_populates_real_comparison_rows():
    test = loaded_backtest_app()
    click_run(test, 'Run All Periods')

    results = test.session_state['backtest_results']
    assert {'1M', '3M', '6M', '1Y'}.issubset(results)
    assert len({result['run_id'] for result in results.values()}) == 4
    for result in results.values():
        assert result['success'] is True
        assert result['metrics']['total_trades'] >= 0
        assert result['actual_start'] and result['actual_end']
    assert len(test.session_state['backtest_experiments']) == 4
