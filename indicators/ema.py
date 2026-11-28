"""
Exponential Moving Average (EMA) Indicator.

EMA gives more weight to recent prices, making it more responsive to new 
information compared to Simple Moving Average (SMA).
"""

import pandas as pd


def calculate_ema(close, period):
    """Calculate Exponential Moving Average.
    
    Args:
        close: Series of close prices
        period: EMA period
        
    Returns:
        Series of EMA values
    """
    return close.ewm(span=period, adjust=False).mean()


def ema_cross_signal(fast_ema, slow_ema):
    """Detect EMA cross signals.
    
    Returns:
    - 1 if fast crossed above slow (bullish)
    - -1 if fast crossed below slow (bearish)
    - 0 if no cross
    """
    diff = fast_ema - slow_ema
    diff_prev = diff.shift(1)
    
    signal = 0
    if diff > 0 and diff_prev <= 0:
        signal = 1  # Bullish cross
    elif diff < 0 and diff_prev >= 0:
        signal = -1  # Bearish cross
    
    return signal


def ema_is_bullish(close, fast_period=20, slow_period=50):
    """Check if fast EMA is above slow EMA (bullish trend)."""
    fast = calculate_ema(close, fast_period)
    slow = calculate_ema(close, slow_period)
    return fast > slow


def ema_is_bearish(close, fast_period=20, slow_period=50):
    """Check if fast EMA is below slow EMA (bearish trend)."""
    fast = calculate_ema(close, fast_period)
    slow = calculate_ema(close, slow_period)
    return fast < slow