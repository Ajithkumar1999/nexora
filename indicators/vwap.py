"""
Volume Weighted Average Price (VWAP) Indicator.

VWAP is intraday indicator that gives the average price weighted by volume.
It resets at the start of each trading day.

Typical use:
- Determine if price is above/below VWAP (bullish/bearish bias)
- Institutional benchmark
- Support/resistance level
"""

import pandas as pd
import numpy as np


def calculate_vwap(high, low, close, volume):
    """Calculate VWAP from session start.
    
    VWAP = Sum(Cumulative Price * Volume) / Cumulative Volume
    where Price = (High + Low + Close) / 3 (Typical Price)
    
    For each candle:
    Typical Price = (High + Low + Close) / 3
    Cumulative PV = Sum(Typical Price * Volume) up to current candle
    Cumulative V = Sum(Volume) up to current candle
    VWAP = Cumulative PV / Cumulative V
    
    Args:
        high: Series of high prices
        low: Series of low prices
        close: Series of close prices
        volume: Series of volume values
        
    Returns:
        Series of VWAP values (NaN before session start or if no volume)
    """
    # Typical price
    typical_price = (high + low + close) / 3

    # Reset the cumulative sums at each trading session. Without this, an
    # intraday VWAP silently carries yesterday's volume into today.
    turnover = typical_price * volume
    if isinstance(volume.index, pd.DatetimeIndex):
        index = volume.index
        sessions = (index.tz_convert('Asia/Kolkata').normalize()
                    if index.tz is not None else index.normalize())
        vwap = (turnover.groupby(sessions).cumsum()
                / volume.groupby(sessions).cumsum())
    else:
        vwap = turnover.cumsum() / volume.cumsum()

    return vwap


def calculate_vwap_percentage_deviation(close, vwap):
    """Calculate percentage deviation from VWAP.
    
    Returns: (close - vwap) / vwap * 100
    Positive = above VWAP, Negative = below VWAP
    """
    return (close - vwap) / vwap * 100


def is_price_above_vwap(close, vwap):
    """Check if close price is above VWAP."""
    return close > vwap


def is_price_below_vwap(close, vwap):
    """Check if close price is below VWAP."""
    return close < vwap


def vwap_slope(vwap, period=5):
    """Calculate VWAP slope to determine direction.
    
    Positive slope = VWAP rising (bullish bias)
    Negative slope = VWAP falling (bearish bias)
    """
    if len(vwap) < period + 1:
        return 0
    slope = vwap.iloc[-1] - vwap.iloc[-period-1]
    return slope