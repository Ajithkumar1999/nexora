"""
Volume Indicators.

Volume-related indicators for confirmation analysis.
"""

import pandas as pd
import numpy as np


def calculate_volume_sma(volume, period):
    """Calculate Simple Moving Average of volume."""
    return volume.rolling(window=period).mean()


def calculate_volume_ratio(volume, sma_period=10):
    """Calculate volume ratio: current volume / average volume over lookback.
    
    Returns ratio > 1 when volume is above average, < 1 when below.
    """
    sma = calculate_volume_sma(volume, sma_period)
    ratio = volume / sma
    return ratio


def is_above_average_volume(volume, sma_period=10, threshold=1.0):
    """Check if current volume is above average."""
    sma = calculate_volume_sma(volume, sma_period)
    ratio = volume / sma
    return ratio > threshold


def calculate_obv(close, volume):
    """Calculate On-Balance Volume (OBV).
    
    OBV = Running sum of volume on up days - volume on down days
    """
    # Direction: 1 if close > close.prev, -1 if close < close.prev, 0 if equal
    direction = np.where(close > close.shift(1), 1,
                np.where(close < close.shift(1), -1, 0))
    obv = (direction * volume).cumsum()
    return pd.Series(obv, index=close.index)


def calculate_acc_distribution(close, high, low, volume):
    """Calculate Accumulation/Distribution indicator.
    
    Measures money flow by comparing close to the candle's range.
    """
    # Money Flow Multiplier
    mlm = ((close - low) - (high - close)) / (high - low)
    # Avoid division by zero
    mlm = np.where((high - low) == 0, 0, mlm)
    
    # Money Flow Volume
    mfv = mlm * volume
    
    # Cumulative sum
    acc_dist = mfv.cumsum()
    return pd.Series(acc_dist, index=close.index)


def is_volume_spike(volume, sma_period=10, threshold=1.5):
    """Detect volume spike: current volume > threshold * SMA volume."""
    ratio = calculate_volume_ratio(volume, sma_period)
    return ratio > threshold