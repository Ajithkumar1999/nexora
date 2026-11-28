"""Local daily CSV must be context-only, never treated as 5m intraday data."""

from __future__ import annotations

from pathlib import Path

from streamlit.testing.v1 import AppTest

from dashboard.app import LOCAL_DAILY_PATH, parse_local_daily_csv


def test_parse_local_daily_csv():
    frame = parse_local_daily_csv()

    assert len(frame) == 247
    assert {'open', 'high', 'low', 'close', 'volume', 'turnover_cr'} <= set(frame.columns)
    assert frame.index.is_monotonic_increasing
    assert str(frame.index.tz) == 'Asia/Kolkata'
    assert frame.index[0].date().isoformat() == '2025-11-28'
    assert frame.index[-1].date().isoformat() == '2026-11-27'
    assert frame[['open', 'high', 'low', 'close']].notna().all().all()
    assert (frame['high'] >= frame['low']).all()


def test_daily_csv_kept_out_of_intraday_state():
    app_path = Path(__file__).resolve().parents[1] / 'dashboard' / 'app.py'
    test = AppTest.from_file(app_path, default_timeout=90).run()

    checkbox = next(
        (cb for cb in test.checkbox
         if cb.label == 'Use local daily CSV as context'), None)
    assert checkbox is not None, [cb.label for cb in test.checkbox]

    checkbox.set_value(True).run()

    assert [e.value for e in test.exception] == []
    assert test.session_state.get('daily_context_loaded') is True
    assert len(test.session_state.get('daily_context_data')) == 247

    test.radio[0].set_value('Overview').run()
    assert [e.value for e in test.exception] == []
