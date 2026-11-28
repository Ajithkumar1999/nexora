"""Coverage for the real Backtest module: lots, costs, metrics and periods."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from backtesting.analytics import (
    build_comparison_table,
    build_drawdown_curve,
    build_equity_curve,
    build_monthly_pnl,
    build_time_of_day_stats,
    trades_to_frame,
)
from backtesting.engine import BacktestEngine, FillModel, IntrabarCollisionHandler
from backtesting.period_comparison import PeriodComparisonEngine
from backtesting.periods import (
    LABELS,
    normalize_period,
    resolve_period_bounds,
    slice_period,
    validate_period_data,
)
from risk.risk_manager import RiskGuard

DEMO_PATH = Path(__file__).resolve().parents[1] / 'datasets' / 'nifty_demo_5m.csv'


def demo_frame():
    frame = pd.read_csv(DEMO_PATH, parse_dates=['timestamp']).set_index('timestamp')
    frame.columns = [column.lower() for column in frame.columns]
    return frame


def engine_config(lots, lot_size, **overrides):
    config = {
        'lots': lots,
        'lot_size': lot_size,
        'position_sizing': 'fixed_lots',
        'daily_loss_limit': 1.0,  # keep trade selection identical in lot tests
        'slippage_pct': 0.0,
        'brokerage': 0.0,
        'exchange_fee': 0.0,
        'gst': 0.0,
        'stt': 0.0,
    }
    config.update(overrides)
    return config


def run_small_backtest(lots, lot_size, candles=500):
    return BacktestEngine(
        demo_frame().tail(candles).copy(),
        config=engine_config(lots, lot_size),
        capital=100000.0,
    ).run_backtest()


def test_lot_based_pnl_matches_quantity_times_points():
    """Example from the spec: 65 x 3 lots = 195 qty, 20 points = Rs 3,900."""
    model = FillModel(
        'optimistic', slippage_pct=0.0, brokerage=0.0,
        exchange_fee=0.0, gst=0.0, stt=0.0)
    result = model.calculate_pnl('LONG', 24000.0, 24020.0, 65 * 3)

    assert 65 * 3 == 195
    assert result['gross_pnl'] == pytest.approx(3900.0)
    assert result['net_pnl'] == pytest.approx(3900.0)

    short = model.calculate_pnl('SHORT', 24020.0, 24000.0, 195)
    assert short['gross_pnl'] == pytest.approx(3900.0)


def test_indian_costs_normalise_percentages_and_charge_sell_side_stt():
    model = FillModel(
        'conservative', slippage_pct=0.001, brokerage=10.0,
        exchange_fee=5.0, gst=18.0, stt=0.1)
    assert model.gst == pytest.approx(0.18)
    assert model.stt == pytest.approx(0.001)

    buy = model.fill_long_entry(100.0)
    sell = model.fill_long_exit(100.0)
    assert buy['fill_price'] == pytest.approx(100.1)
    assert sell['fill_price'] == pytest.approx(99.9)
    # Brokerage + exchange fee + 18% GST on brokerage; no STT on the buy.
    assert buy['fees'] == pytest.approx(10.0 + 5.0 + 1.8)
    # Sell side adds 0.1% STT on the (slipped) sell price.
    assert sell['fees'] == pytest.approx(16.8 + 99.9 * 0.001)

    short_entry = model.fill_short_entry(100.0)
    short_exit = model.fill_short_exit(100.0)
    assert short_entry['fill_price'] == pytest.approx(99.9)
    assert short_exit['fill_price'] == pytest.approx(100.1)
    assert short_entry['fees'] == pytest.approx(16.8 + 99.9 * 0.001)
    assert short_exit['fees'] == pytest.approx(16.8)


def test_slippage_override_is_used_and_fees_reduce_net_pnl():
    model = FillModel('conservative', slippage_pct=0.001, brokerage=0.0,
                      exchange_fee=0.0, gst=0.0, stt=0.0)
    fill = model.fill_long_entry(100.0, slippage_override=0.005)
    assert fill['fill_price'] == pytest.approx(100.5)

    pnl = model.calculate_pnl('LONG', 100.0, 110.0, 195,
                              entry_fees=50.0, exit_fees=25.0)
    assert pnl['gross_pnl'] == pytest.approx(1950.0)
    assert pnl['total_fees'] == pytest.approx(75.0)
    assert pnl['net_pnl'] == pytest.approx(1875.0)


def test_intrabar_collision_is_conservative_and_marked_ambiguous():
    outcome, ambiguous = IntrabarCollisionHandler.determine_outcome(
        sl_touched=True, tp_touched=True, direction='LONG',
        sl_price=100.0, tp_price=110.0, close_price=108.0)
    assert 'stop_loss' in outcome
    assert ambiguous is True


def test_periods_accept_labels_and_anchor_to_latest_real_candle():
    assert normalize_period('1 Month') == '1M'
    assert normalize_period('6M') == '6M'
    assert normalize_period('Custom Date Range') == 'custom'
    with pytest.raises(ValueError):
        normalize_period('2 Weeks')

    frame = demo_frame()
    bounds = resolve_period_bounds(frame.index, '1M')
    assert bounds['actual_end'] == frame.index.max()
    assert bounds['requested_end'] == frame.index.max()
    assert bounds['candles'] > 0
    assert bounds['trading_days'] > 0

    custom = resolve_period_bounds(
        frame.index, 'custom',
        custom_start=frame.index.max().date(),
        custom_end=frame.index.max().date() + pd.Timedelta(days=30))
    assert custom['actual_start'].date() == frame.index.max().date()
    assert custom['actual_end'] == frame.index.max()
    assert custom['candles'] == int(
        (frame.index.date == frame.index.max().date()).sum())


def test_period_slice_and_validation_reject_insufficient_data():
    frame = demo_frame()
    sliced, bounds = slice_period(frame, '3M')
    assert len(sliced) == bounds['candles']
    assert sliced.index.max() == frame.index.max()

    valid, message = validate_period_data(sliced)
    assert valid is True
    assert 'candles' in message

    invalid, message = validate_period_data(sliced.head(5), min_candles=60)
    assert invalid is False
    assert 'Insufficient candles' in message

    empty, message = validate_period_data(sliced.head(0))
    assert empty is False
    assert 'No 5-minute candles' in message


def test_engine_lots_scale_pnl_but_not_signal_outcome():
    small = run_small_backtest(1, 25)
    large = run_small_backtest(3, 65)

    assert small['success'] and large['success']
    assert small['trade_count'] >= 1
    # With identical rules, only position size changes: same trades and wins.
    assert large['trade_count'] == small['trade_count']
    assert large['metrics']['win_rate'] == small['metrics']['win_rate']

    quantity_ratio = (3 * 65) / (1 * 25)
    assert large['metrics']['gross_profit'] == pytest.approx(
        small['metrics']['gross_profit'] * quantity_ratio, rel=1e-6)
    assert large['metrics']['gross_loss'] == pytest.approx(
        small['metrics']['gross_loss'] * quantity_ratio, rel=1e-3)
    assert large['metrics']['max_drawdown'] > small['metrics']['max_drawdown']

    cost_small = BacktestEngine(
        demo_frame().tail(500).copy(),
        config=engine_config(1, 25, slippage_pct=0.001, brokerage=10.0,
                             exchange_fee=5.0, gst=18.0, stt=0.1),
        capital=100000.0).run_backtest()
    cost_large = BacktestEngine(
        demo_frame().tail(500).copy(),
        config=engine_config(3, 65, slippage_pct=0.001, brokerage=10.0,
                             exchange_fee=5.0, gst=18.0, stt=0.1),
        capital=100000.0).run_backtest()
    assert cost_large['metrics']['total_costs'] > cost_small['metrics']['total_costs']

    for a, b in zip(small['trades'], large['trades']):
        assert b['quantity'] == a['quantity'] * quantity_ratio
        assert b['gross_pnl'] == pytest.approx(
            a['gross_pnl'] * quantity_ratio, rel=1e-6)
        assert b['r_multiple'] == pytest.approx(a['r_multiple'], rel=1e-6)


def test_engine_records_unique_runs_and_chronological_real_trades():
    first = run_small_backtest(1, 25)
    second = run_small_backtest(1, 25)

    assert re.fullmatch(r'[0-9a-f-]{36}', first['run_id'])
    assert first['run_id'] != second['run_id']
    assert first['run_timestamp']

    trades = trades_to_frame(first['trades'], 100000.0)
    assert len(trades) == first['trade_count']
    assert trades['entry_time'].notna().all()
    assert trades['exit_time'].notna().all()
    assert (trades['exit_time'] >= trades['entry_time']).all()
    assert trades['exit_time'].is_monotonic_increasing
    assert trades['quantity'].eq(25).all()
    assert trades['net_pnl'].notna().all()


def test_engine_metrics_are_calculated_from_closed_trades():
    result = run_small_backtest(2, 25, candles=700)
    metrics = result['metrics']
    trades = result['trades']

    assert metrics['total_trades'] == len(trades)
    assert metrics['net_profit'] == pytest.approx(
        round(sum(t['realized_pnl'] for t in trades), 2))
    assert metrics['total_costs'] == pytest.approx(
        round(sum(t['total_costs'] for t in trades), 2))
    assert metrics['ending_capital'] == pytest.approx(
        round(100000.0 + metrics['net_profit'], 2))
    assert metrics['winning_trades'] + metrics['losing_trades'] \
        + metrics['breakeven_trades'] == metrics['total_trades']
    assert len(metrics['equity_curve']) == len(trades)
    assert metrics['equity_curve'][-1] == pytest.approx(metrics['ending_capital'])
    assert metrics['max_drawdown'] >= 0
    assert metrics['return_pct'] == pytest.approx(
        round(metrics['net_profit'] / 100000.0 * 100, 4))


def test_analytics_helpers_derive_only_from_trades():
    result = run_small_backtest(1, 25)
    trades = result['trades']
    capital = 100000.0

    frame = trades_to_frame(trades, capital)
    assert {'net_pnl', 'lots', 'quantity', 'outcome'}.issubset(frame.columns)

    equity = build_equity_curve(trades, capital)
    assert len(equity) == len(trades)
    assert equity['equity'].iloc[-1] == pytest.approx(
        capital + sum(t['realized_pnl'] for t in trades))

    drawdown = build_drawdown_curve(equity)
    assert (drawdown['drawdown'] >= 0).all()
    assert drawdown['drawdown'].max() == pytest.approx(equity['equity'].cummax().sub(
        equity['equity']).max())

    monthly = build_monthly_pnl(trades, capital)
    assert monthly['net_pnl'].sum() == pytest.approx(
        sum(t['realized_pnl'] for t in trades))

    buckets = build_time_of_day_stats(trades, capital)
    assert buckets['window'].tolist() == [
        '09:15-10:00', '10:00-11:00', '11:00-12:00',
        '12:00-13:00', '13:00-14:00', '14:00-15:15']
    assert buckets['trades'].sum() == len(trades)


def test_comparison_table_omits_failed_and_missing_results():
    table = build_comparison_table({
        '1M': {'success': True, 'metrics': {'net_profit': 100.0, 'total_trades': 2}},
        '3M': {'success': False, 'metrics': {'net_profit': 999999.0}},
        '6M': None,
    })
    assert list(table.index) == ['1M']
    assert table.loc['1M', 'Net P&L'] == pytest.approx(100.0)


def test_period_comparison_runs_real_independent_backtests():
    frame = demo_frame()
    base = BacktestEngine(
        frame.copy(), config=engine_config(1, 25), capital=100000.0)
    comparator = PeriodComparisonEngine(base, capital=100000.0, config=engine_config(1, 25))

    results = {}
    for period in ('1M', '3M', '6M', '1Y'):
        result = comparator.run_period_backtest(
            period, config=engine_config(1, 25), risk_config={}, capital=100000.0)
        assert result['success'] is True, result.get('error')
        assert result['actual_start'] and result['actual_end']
        assert pd.Timestamp(result['actual_end']) <= frame.index.max()
        assert result['metrics']['total_trades'] >= 0
        results[period] = result

    assert len({result['run_id'] for result in results.values()}) == 4
    table = comparator._build_comparison_table(results)
    assert set(table.index) == {'1M', '3M', '6M', '1Y'}
    assert LABELS['1M'] == '1 Month'


def test_risk_guard_defaults_still_veto_large_fixed_size():
    """Live/paper risk validation is unchanged: fixed lots cannot bypass it."""
    guard = RiskGuard({
        'capital': 100000.0, 'risk_per_trade': 0.005,
        'daily_loss_limit': 0.01, 'max_trades_per_day': 3,
        'max_consecutive_losses': 2, 'min_risk_reward': 1.5,
    })
    plan = {
        'direction': 'LONG', 'entry_price': 24000.0,
        'initial_stop_loss': 23950.0, 'risk_reward': 2.0,
        'quantity': 195, 'timestamp': pd.Timestamp('2026-01-01 10:00'),
    }
    approved, reason = guard.vet_trade(
        plan, {'realized_pnl_today': 0.0, 'unrealized_pnl_open': 0.0,
               'net_exposure': 0.0, 'total_trades_today': 0,
               'last_trade_was_loss': False})
    assert approved is False
    assert 'risk' in str(reason).lower() or 'limit' in str(reason).lower()
