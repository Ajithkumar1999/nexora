"""Regression coverage for runtime defects found with real demo candles."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from backtesting.engine import BacktestEngine, SignalInfo


DEMO_PATH = Path(__file__).resolve().parents[1] / 'datasets' / 'nifty_demo_5m.csv'


def test_signal_info_accepts_explicit_strategy_levels():
    signal = SignalInfo(
        timestamp=pd.Timestamp('2026-01-01 09:35', tz='Asia/Kolkata'),
        direction='LONG',
        setup_type='BREAKOUT_RETEST',
        market_regime='BULLISH',
        setup_score=70,
        entry_price=24000.0,
        initial_stop_loss=23950.0,
        target_1=24100.0,
        target_2=24200.0,
    )

    assert signal.entry_price == 24000.0
    assert signal.initial_stop_loss == 23950.0
    assert signal.to_dict()['target_2'] == 24200.0


def test_backtest_runs_chronologically_on_demo_data():
    frame = pd.read_csv(DEMO_PATH, parse_dates=['timestamp']).set_index('timestamp')
    frame.columns = [col.lower() for col in frame.columns]

    result = BacktestEngine(frame.tail(500).copy()).run_backtest()

    assert result['success'] is True, result.get('error')
    assert result['metrics']['total_trades'] >= 0
