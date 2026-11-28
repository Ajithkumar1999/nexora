"""Period presets and date-boundary helpers for backtests.

A preset is always anchored to the latest timestamp actually available in the
loaded 5-minute dataset. No dates are invented and custom ranges are clamped to
the candles that really exist.
"""

from __future__ import annotations

from collections import OrderedDict

import pandas as pd

PRESET_PERIODS = OrderedDict([
    ('1M', {'label': '1 Month', 'months': 1}),
    ('3M', {'label': '3 Months', 'months': 3}),
    ('6M', {'label': '6 Months', 'months': 6}),
    ('1Y', {'label': '1 Year', 'months': 12}),
])

CUSTOM_PERIOD = 'custom'
PERIOD_OPTIONS = OrderedDict(
    [(info['label'], key) for key, info in PRESET_PERIODS.items()]
)
PERIOD_OPTIONS['Custom Date Range'] = CUSTOM_PERIOD

LABELS = {key: info['label'] for key, info in PRESET_PERIODS.items()}
LABELS[CUSTOM_PERIOD] = 'Custom Date Range'


def normalize_period(value):
    """Accept a display label or an internal period key."""
    text = str(value).strip()
    if text in PERIOD_OPTIONS:
        return PERIOD_OPTIONS[text]
    if text in LABELS:
        return text
    raise ValueError(f'Unknown backtest period: {value}')


def _coerce_timestamp(value, index):
    timestamp = pd.Timestamp(value)
    if getattr(index, 'tz', None) is not None and timestamp.tzinfo is None:
        timestamp = timestamp.tz_localize(index.tz)
    elif getattr(index, 'tz', None) is None and timestamp.tzinfo is not None:
        timestamp = timestamp.tz_localize(None)
    return timestamp


def resolve_period_bounds(index, period, custom_start=None, custom_end=None):
    """Resolve requested period to requested/actual start and end timestamps.

    Returns a dictionary with ``requested_start``, ``requested_end``, ``start``,
    ``end``, ``actual_start``, ``actual_end``, ``candles``, ``trading_days`` and
    ``label``. Empty ranges are reported rather than fabricated.
    """
    if not isinstance(index, pd.DatetimeIndex):
        index = pd.DatetimeIndex(index)
    if len(index) == 0:
        raise ValueError('No historical candles are available')

    period = normalize_period(period)
    index = index.sort_values()
    latest = index.max()

    if period == CUSTOM_PERIOD:
        if custom_start is None or custom_end is None:
            raise ValueError('Custom backtests require both a start and an end date')
        requested_start = _coerce_timestamp(custom_start, index)
        requested_end_exclusive = _coerce_timestamp(custom_end, index) + pd.Timedelta(days=1)
        if requested_start > requested_end_exclusive - pd.Timedelta(days=1):
            raise ValueError('Custom start date must be on or before the end date')
        mask = (index >= requested_start) & (index < requested_end_exclusive)
        requested_end = requested_end_exclusive - pd.Timedelta(days=1)
    else:
        months = PRESET_PERIODS[period]['months']
        requested_start = latest - pd.DateOffset(months=months)
        requested_end = latest
        mask = (index >= requested_start) & (index <= latest)

    actual = index[mask]
    return {
        'period': period,
        'label': LABELS[period],
        'requested_start': requested_start,
        'requested_end': requested_end,
        'start': actual.min() if len(actual) else requested_start,
        'end': actual.max() if len(actual) else requested_end,
        'actual_start': actual.min() if len(actual) else None,
        'actual_end': actual.max() if len(actual) else None,
        'candles': int(len(actual)),
        'trading_days': int(actual.normalize().nunique()) if len(actual) else 0,
        'mask': mask,
    }


def slice_period(data, period, custom_start=None, custom_end=None):
    """Return the real candle subset for a period plus its resolved bounds."""
    bounds = resolve_period_bounds(data.index, period, custom_start, custom_end)
    return data.loc[bounds['mask']].copy(), bounds


def validate_period_data(data, min_candles=60, min_trading_days=1):
    """Validate that a slice is large enough for indicator warm-up and backtest."""
    if data is None or len(data) == 0:
        return False, 'No 5-minute candles are available for the selected period'
    required = {'open', 'high', 'low', 'close', 'volume'}
    missing = required - set(data.columns)
    if missing:
        return False, f'Missing OHLCV columns: {sorted(missing)}'
    if len(data) < min_candles:
        return False, (
            f'Insufficient candles: {len(data)} found, '
            f'at least {min_candles} required for indicator warm-up')
    trading_days = (data.index.normalize().nunique()
                    if isinstance(data.index, pd.DatetimeIndex) else 1)
    if trading_days < min_trading_days:
        return False, f'Insufficient trading days: {trading_days}'
    return True, (
        f'{len(data):,} candles across {trading_days} trading days are available')
