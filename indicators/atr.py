"""
Average True Range (ATR) Indicator.

ATR measures market volatility by calculating the average of the True Range
over a specified period. True Range = max(high-low, abs(high-previous_close), 
                                     abs(low-previous_close)).
"""

import numpy as np
import pandas as pd


def calculate_atr(high, low, close, period=14):
    """Calculate Average True Range.
    
    Args:
        high: Series of high prices
        low: Series of low prices  
        close: Series of close prices
        period: Lookback period for ATR smoothing (default 14)
        
    Returns:
        Series of ATR values
    """
    # Calculate True Range components
    tr1 = high - low
    tr2 = np.abs(high - close.shift(1))
    tr3 = np.abs(low - close.shift(1))
    
    # True Range is the maximum of the three
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    
    # Calculate ATR as rolling mean of True Range
    atr = tr.rolling(window=period).mean()
    
    return atr


def calculate_atr_high_low(high, low, period=14):
    """Calculate high-low range based ATR alternative.
    
    Simpler version using only high-low range.
    """
    hl_range = high - low
    atr = hl_range.rolling(window=period).mean()
    return atr


def atr_relative_candle_size(high, low, open_price, close, atr_period=14, candle_range=None):
    """Calculate ATR-relative candle size.
    
    Returns the candle range as a multiple of ATR.
    Useful for determining if a candle is unusually large/small.
    """
    # Get ATR
    atr = calculate_atr(high, low, close, atr_period)
    
    # Candle range
    candle_range = high - low
    
    # Avoid division by zero
    result = np.where(atr > 0, candle_range / atr, 0)
    
    return result