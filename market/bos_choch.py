"""
Break of Structure (BOS) and Change of Character (CHOCH) Detector.

BOS: Price breaking beyond a swing high/low, confirming trend direction.
CHOCH: Change of character, indicating potential trend reversal.

These are core concepts in ICT (Inner Circle Trading) and price-action analysis.
"""

import numpy as np
import pandas as pd
from .swing_detector import SwingDetector


class BosChochDetector:
    """BOS and CHoCH detection based on swing structure."""
    
    def __init__(self, swing_lookback=5, confirmation_candles=1):
        self.swing_lookback = swing_lookback
        self.confirmation_candles = confirmation_candles
        self.swing_detector = SwingDetector(swing_lookback, swing_lookback)
    
    def detect_bos(self, high, low, close, direction='long'):
        """Detect Break of Structure.
        
        Bullish BOS: Price closes above a recent swing high
        Bearish BOS: Price closes below a recent swing low
        
        Args:
            high: Series of high prices
            low: Series of low prices  
            close: Series of close prices
            direction: 'long' for bullish, 'short' for bearish
            
        Returns:
            Dictionary with BOS signal and relevant price level
        """
        # Detect swing highs and lows
        swing_highs = self.swing_detector.detect_swing_highs(high, self.swing_lookback)
        swing_lows = self.swing_detector.detect_swing_lows(low, self.swing_lookback)
        
        # Get swing high/low prices
        swing_high_prices = high[swing_highs]
        swing_low_prices = low[swing_lows]
        
        bos_signal = None
        bos_price = None
        bos_type = None
        
        if direction == 'long':
            # Bullish BOS: close above most recent swing high
            if len(swing_high_prices) > 0:
                latest_swing_high = swing_high_prices.iloc[-1]
                # Check if close has crossed above
                latest_close_idx = len(close) - 1
                if latest_close_idx >= len(swing_highs) and close.iloc[latest_close_idx] > latest_swing_high:
                    bos_signal = 'bullish'
                    bos_price = latest_swing_high
                    bos_type = 'Break of Structure (Bullish)'
        
        elif direction == 'short':
            # Bearish BOS: close below most recent swing low
            if len(swing_low_prices) > 0:
                latest_swing_low = swing_low_prices.iloc[-1]
                latest_close_idx = len(close) - 1
                if latest_close_idx >= len(swing_lows) and close.iloc[latest_close_idx] < latest_swing_low:
                    bos_signal = 'bearish'
                    bos_price = latest_swing_low
                    bos_type = 'Break of Structure (Bearish)'
        
        return {
            'bos_signal': bos_signal,
            'bos_price': bos_price,
            'bos_type': bos_type,
        }
    
    def detect_choch(self, high, low, close, trend='bullish'):
        """Detect Change of Character.
        
        In bullish trend: CHoCH = lower high (lower high than previous swing high)
        In bearish trend: CHoCH = lower low (lower low than previous swing low)
        
        Args:
            high: Series of high prices
            low: Series of low prices
            close: Series of close prices
            trend: 'bullish' or 'bearish' current trend
            
        Returns:
            Dictionary with CHoCH signal
        """
        swing_highs = self.swing_detector.detect_swing_highs(high, self.swing_lookback)
        swing_lows = self.swing_detector.detect_swing_lows(low, self.swing_lookback)
        
        swing_high_prices = high[swing_highs]
        swing_low_prices = low[swing_lows]
        
        choch_signal = None
        choch_type = None
        
        if trend == 'bullish':
            # In bullish trend: CHoCH = lower high
            if len(swing_high_prices) >= 2:
                latest_high = swing_high_prices.iloc[-1]
                prev_high = swing_high_prices.iloc[-2]
                latest_close = close.iloc[-1]
                
                # Lower high AND close below the lower high
                if latest_high < prev_high and latest_close < latest_high:
                    choch_signal = 'bearish'
                    choch_type = 'Change of Character (Bearish)'
                    # The swing high that was taken out
                    choch_price = latest_high
        
        elif trend == 'bearish':
            # In bearish trend: CHoCH = lower low
            if len(swing_low_prices) >= 2:
                latest_low = swing_low_prices.iloc[-1]
                prev_low = swing_low_prices.iloc[-2]
                latest_close = close.iloc[-1]
                
                # Lower low AND close below the lower low
                if latest_low < prev_low and latest_close < latest_low:
                    choch_signal = 'bullish'  # Counter-intuitive: CHoCH can signal trend change
                    choch_type = 'Change of Character (Bullish)'
                    choch_price = latest_low
        
        return {
            'choch_signal': choch_signal,
            'choch_price': choch_price,
            'choch_type': choch_type,
        }