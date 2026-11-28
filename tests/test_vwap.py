"""VWAP integrity tests: each trading session must be independent."""

from __future__ import annotations

import pandas as pd

from backtesting.engine import BacktestEngine
from indicators.vwap import calculate_vwap


def _frame() -> pd.DataFrame:
    index = pd.DatetimeIndex([
        '2026-01-01 09:30', '2026-01-01 09:35',
        '2026-01-02 09:30', '2026-01-02 09:35',
    ], tz='Asia/Kolkata')
    closes = [100.0, 110.0, 200.0, 220.0]
    return pd.DataFrame({
        'open': closes,
        'high': [c + 1 for c in closes],
        'low': [c - 1 for c in closes],
        'close': closes,
        'volume': [10, 10, 10, 10],
    }, index=index)


def test_vwap_helper_resets_at_midnight():
    frame = _frame()
    values = calculate_vwap(
        frame['high'], frame['low'], frame['close'], frame['volume'])

    assert values.iloc[0] == 100.0
    assert values.iloc[1] == 105.0
    assert values.iloc[2] == 200.0
    assert values.iloc[3] == 210.0


def test_backtest_engine_uses_session_vwap():
    engine = BacktestEngine(_frame())
    engine.calculate_indicators()

    values = engine.data['vwap']
    assert values.iloc[0] == 100.0
    assert values.iloc[1] == 105.0
    assert values.iloc[2] == 200.0
    assert values.iloc[3] == 210.0
