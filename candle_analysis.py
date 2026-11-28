"""
Candle Analysis Engine.

Calculates candle properties and detects candle patterns using completed candles only.
Avoids look-ahead bias.

Features:
- Candle range, body, wicks, close location
- Candle pattern detection: rejection, engulfing, inside bar, outside bar, breakout
- Configurable pattern detection
Works with both numpy arrays and pandas Series.
"""

import numpy as np
import pandas as pd


class CandleProperties:
    """Calculate candle properties for every completed candle."""
    
    @staticmethod
    def calculate_range(open_price, high, low, close):
        """Calculate candle range = High - Low."""
        arr = np.asarray(open_price)
        h = np.asarray(high)
        l = np.asarray(low)
        c = np.asarray(close)
        return h - l
    
    @staticmethod
    def calculate_body(open_price, close):
        """Calculate candle body size = abs(Close - Open)."""
        arr = np.asarray(open_price)
        c = np.asarray(close)
        return np.abs(c - arr)
    
    @staticmethod
    def calculate_body_ratio(open_price, high, low, close):
        """Calculate body-to-range ratio = Body / Range.
        
        Avoids division by zero when range is zero (doji).
        """
        body = CandleProperties.calculate_body(open_price, close)
        rng = CandleProperties.calculate_range(open_price, high, low, close)
        # Use np.where to handle division safely
        return np.where(rng > 0, body / rng, 0.0)
    
    @staticmethod
    def calculate_upper_wick(open_price, high, close):
        """Calculate upper wick = High - max(Open, Close)."""
        arr = np.asarray(open_price)
        h = np.asarray(high)
        c = np.asarray(close)
        return h - np.maximum(arr, c)
    
    @staticmethod
    def calculate_lower_wick(open_price, low, close):
        """Calculate lower wick = min(Open, Close) - Low."""
        arr = np.asarray(open_price)
        l = np.asarray(low)
        c = np.asarray(close)
        return np.minimum(arr, c) - l
    
    @staticmethod
    def calculate_close_location(open_price, high, low, close):
        """Calculate close location within candle.
        
        Formula: (Close - Low) / Range
        Range = High - Low
        0 = at low, 1 = at high
        0.5 = in the middle
        """
        rng = CandleProperties.calculate_range(open_price, high, low, close)
        return np.where(rng > 0, (np.asarray(close) - np.asarray(low)) / rng, 0.5)
    
    @staticmethod
    def candle_direction(close, open_price):
        """Determine candle direction.
        1 = bullish (close > open), -1 = bearish (close < open), 0 = doji
        """
        c = np.asarray(close)
        o = np.asarray(open_price)
        return np.where(c > o, 1, np.where(c < o, -1, 0))


class CandlePatterns:
    """Detect candle patterns using completed candles only."""
    
    def __init__(self, body_ratio_threshold=0.5, wick_ratio_threshold=0.3):
        self.body_ratio_threshold = body_ratio_threshold
        self.wick_ratio_threshold = wick_ratio_threshold
    
    def is_bullish_rejection(self, open_price, high, low, close):
        """Detect bullish rejection candle.
        
        Characteristics:
        - Small body at top of candle
        - Long lower wick (at least 2x body size)
        - Small or negligible upper wick
        - Close above open (bullish bias)
        """
        open_arr = np.asarray(open_price)
        high_arr = np.asarray(high)
        low_arr = np.asarray(low)
        close_arr = np.asarray(close)
        
        body = CandleProperties.calculate_body(open_price, close)
        rng = CandleProperties.calculate_range(open_price, high, low, close)
        upper_wick = CandleProperties.calculate_upper_wick(open_price, high, close)
        lower_wick = CandleProperties.calculate_lower_wick(open_price, low, close)
        
        # Calculate ratios safely
        safe_rng = np.where(rng > 0, rng, 1.0)  # Avoid div by zero
        body_ratio = body / safe_rng
        lower_wick_ratio = lower_wick / safe_rng
        upper_wick_ratio = upper_wick / safe_rng
        
        # Bullish rejection criteria:
        # 1. Body is small relative to range
        # 2. Lower wick is at least wick_ratio_threshold portion of range
        # 3. Upper wick is small (below threshold)
        # 4. Close > Open (bullish)
        
        is_small_body = body_ratio < self.body_ratio_threshold
        is_long_lower = lower_wick_ratio > self.wick_ratio_threshold
        is_small_upper = upper_wick_ratio < self.wick_ratio_threshold
        is_bullish = close_arr > open_arr
        
        # Combine - all conditions must be True
        result = np.where(is_small_body & is_long_lower & is_small_upper & is_bullish, True, False)
        
        # Return based on input type
        # If all inputs were scalars (single values), result will be 0-d array
        # If any input was array-like, result will be 1-d+ array
        
        # Check if result is 0-dimensional (scalar case)
        if result.ndim == 0:
            # 0-dimensional array - extract the value
            return bool(result.item())
        else:
            # Multi-dimensional array - return as-is
            return result
    
    def is_bearish_rejection(self, open_price, high, low, close):
        """Detect bearish rejection candle.
        
        Characteristics:
        - Small body at bottom of candle
        - Long upper wick (at least 2x body size)
        - Small or negligible lower wick
        - Close below open (bearish bias)
        """
        open_arr = np.asarray(open_price)
        high_arr = np.asarray(high)
        low_arr = np.asarray(low)
        close_arr = np.asarray(close)
        
        body = CandleProperties.calculate_body(open_price, close)
        rng = CandleProperties.calculate_range(open_price, high, low, close)
        upper_wick = CandleProperties.calculate_upper_wick(open_price, high, close)
        lower_wick = CandleProperties.calculate_lower_wick(open_price, low, close)
        
        safe_rng = np.where(rng > 0, rng, 1.0)
        body_ratio = body / safe_rng
        upper_wick_ratio = upper_wick / safe_rng
        lower_wick_ratio = lower_wick / safe_rng
        
        # Bearish rejection criteria:
        # 1. Small body relative to range
        # 2. Long upper wick
        # 3. Small lower wick
        # 4. Close < Open (bearish)
        
        is_small_body = body_ratio < self.body_ratio_threshold
        is_long_upper = upper_wick_ratio > self.wick_ratio_threshold
        is_small_lower = lower_wick_ratio < self.wick_ratio_threshold
        is_bearish = close_arr < open_arr
        
        result = np.where(is_small_body & is_long_upper & is_small_lower & is_bearish, True, False)
        
        # Return based on input type
        if result.ndim == 0:
            return bool(result.item())
        return result
    
    def is_strong_bullish(self, open_price, high, low, close):
        """Detect strong bullish candle."""
        open_arr = np.asarray(open_price)
        high_arr = np.asarray(high)
        low_arr = np.asarray(low)
        close_arr = np.asarray(close)
        
        body = CandleProperties.calculate_body(open_price, close)
        rng = CandleProperties.calculate_range(open_price, high, low, close)
        lower_wick = CandleProperties.calculate_lower_wick(open_price, low, close)
        close_location = CandleProperties.calculate_close_location(open_price, high, low, close)
        
        body_ratio = CandleProperties.calculate_body_ratio(open_price, high, low, close)
        
        # Strong bullish: large body, close near high, small lower wick
        is_large_body = body_ratio > self.body_ratio_threshold
        is_close_to_high = close_location > 0.6
        is_small_lower_wick = (CandleProperties.calculate_lower_wick(open_price, low, close) / 
                              np.where(rng > 0, rng, 1.0)) < 0.3
        
        result = np.where(is_large_body & is_close_to_high & is_small_lower_wick, True, False)
        
        # Return based on input type
        if result.ndim == 0:
            return bool(result.item())
        return result
    
    def is_strong_bearish(self, open_price, high, low, close):
        """Detect strong bearish candle."""
        open_arr = np.asarray(open_price)
        high_arr = np.asarray(high)
        low_arr = np.asarray(low)
        close_arr = np.asarray(close)
        
        body = CandleProperties.calculate_body(open_price, close)
        rng = CandleProperties.calculate_range(open_price, high, low, close)
        upper_wick = CandleProperties.calculate_upper_wick(open_price, high, close)
        close_location = CandleProperties.calculate_close_location(open_price, high, low, close)
        
        body_ratio = CandleProperties.calculate_body_ratio(open_price, high, low, close)
        
        # Strong bearish: large body, close near low, small upper wick
        is_large_body = body_ratio > self.body_ratio_threshold
        is_close_to_low = close_location < 0.4
        is_small_upper_wick = (CandleProperties.calculate_upper_wick(open_price, high, close) / 
                              np.where(rng > 0, rng, 1.0)) < 0.3
        
        result = np.where(is_large_body & is_close_to_low & is_small_upper_wick, True, False)
        
        # Return based on input type
        if result.ndim == 0:
            return bool(result.item())
        return result
    
    def is_engulfing(self, open_price, high, low, close, prev_open, prev_close):
        """Detect engulfing candle pattern.
        
        Bullish engulfing: Current candle body fully engulfs previous candle body.
        Bearish engulfing: Current candle body fully engulfs previous candle body in opposite direction.
        """
        open_arr = np.asarray(open_price)
        close_arr = np.asarray(close)
        prev_open_arr = np.asarray(prev_open)
        prev_close_arr = np.asarray(prev_close)
        
        # Current candle body size
        body = np.abs(close_arr - open_arr)
        prev_body = np.abs(prev_close_arr - prev_open_arr)
        
        # Current candle direction
        curr_bullish = close_arr > open_arr
        curr_bearish = close_arr < open_arr
        
        # Previous candle direction
        prev_bullish = prev_close_arr > prev_open_arr
        prev_bearish = prev_close_arr < prev_open_arr
        
        result = {'is_engulfing': False, 'bullish': False, 'bearish': False}
        
        # Bullish engulfing: previous was bearish, current is bullish, body engulfs
        bullish_engulf = (prev_bearish & curr_bullish & 
                          (open_arr <= prev_close_arr) & (close_arr >= prev_open_arr) & 
                          (body > prev_body))
        
        # Bearish engulfing: previous was bullish, current is bearish, body engulfs
        bearish_engulf = (prev_bullish & curr_bearish & 
                          (open_arr >= prev_close_arr) & (close_arr <= prev_open_arr) & 
                          (body > prev_body))
        
        result['is_engulfing'] = bool(bullish_engulf or bearish_engulf)
        result['bullish'] = bool(bullish_engulf)
        result['bearish'] = bool(bearish_engulf)
        
        return result
    
    def is_inside_bar(self, open_price, high, low, close, prev_open, prev_high, prev_low, prev_close):
        """Detect inside bar pattern.
        
        Current candle is entirely within previous candle's range.
        """
        open_arr = np.asarray(open_price)
        high_arr = np.asarray(high)
        low_arr = np.asarray(low)
        close_arr = np.asarray(close)
        prev_high_arr = np.asarray(prev_high)
        prev_low_arr = np.asarray(prev_low)
        prev_close_arr = np.asarray(prev_close)
        
        # Current candle within previous candle's range
        is_inside = (open_arr >= prev_low_arr) & (open_arr <= prev_high_arr) & \
                    (high_arr <= prev_high_arr) & (low_arr >= prev_low_arr)
        
        return bool(is_inside.all()) if isinstance(is_inside, np.ndarray) and is_inside.ndim > 0 else bool(is_inside)
    
    def is_outside_bar(self, open_price, high, low, close, prev_open, prev_high, prev_low, prev_close):
        """Detect outside bar pattern.
        
        Current candle completely engulfs previous candle.
        """
        open_arr = np.asarray(open_price)
        high_arr = np.asarray(high)
        low_arr = np.asarray(low)
        close_arr = np.asarray(close)
        prev_high_arr = np.asarray(prev_high)
        prev_low_arr = np.asarray(prev_low)
        prev_close_arr = np.asarray(prev_close)
        
        # Current candle engulfs previous
        is_outside = (open_arr <= prev_low_arr & high_arr >= prev_high_arr) | \
                     (open_arr >= prev_high_arr & low_arr <= prev_low_arr)
        
        return bool(is_outside.all()) if isinstance(is_outside, np.ndarray) and is_outside.ndim > 0 else bool(is_outside)
    
    def is_breakout_candle(self, open_price, high, low, close, prev_resistance, direction='long'):
        """Detect breakout candle."""
        open_arr = np.asarray(open_price)
        high_arr = np.asarray(high)
        low_arr = np.asarray(low)
        close_arr = np.asarray(close)
        res_arr = np.asarray(prev_resistance)
        
        rng = CandleProperties.calculate_range(open_price, high, low, close)
        body = CandleProperties.calculate_body(open_price, close)
        body_ratio = CandleProperties.calculate_body_ratio(open_price, high, low, close)
        
        result = {'is_breakout': False, 'above_resistance': False, 'direction': direction}
        
        if direction == 'long':
            # Bullish breakout: close above resistance with adequate bullish body
            above_resistance = close_arr > res_arr
            has_bullish_body = close_arr > open_arr
            adequate_body = body_ratio > 0.45
            
            result['is_breakout'] = np.where(above_resistance & has_bullish_body & adequate_body, True, False)
            result['above_resistance'] = above_resistance
        elif direction == 'short':
            # Bearish breakdown: close below support with bearish body
            below_support = close_arr < res_arr
            has_bearish_body = close_arr < open_arr
            adequate_body = body_ratio > 0.45
            
            result['is_breakout'] = np.where(below_support & has_bearish_body & adequate_body, True, False)
            result['below_support'] = below_support
        
        # Return scalar if single value
        if result['is_breakout'] is not None and isinstance(result['is_breakout'], np.ndarray) and result['is_breakout'].size == 1:
            result['is_breakout'] = bool(result['is_breakout'][0])
            result['above_resistance'] = bool(result['above_resistance'][0]) if 'above_resistance' in result else False
        
        return result
    
    def is_failed_breakout(self, open_price, high, low, close, prev_resistance, prev_support,
                           direction='long'):
        """Detect failed breakout candle."""
        open_arr = np.asarray(open_price)
        high_arr = np.asarray(high)
        low_arr = np.asarray(low)
        close_arr = np.asarray(close)
        res_arr = np.asarray(prev_resistance)
        sup_arr = np.asarray(prev_support)
        
        rng = CandleProperties.calculate_range(open_price, high, low, close)
        body = CandleProperties.calculate_body(open_price, close)
        body_ratio = CandleProperties.calculate_body_ratio(open_price, high, low, close)
        
        result = {'is_failed_breakout': False}
        
        if direction == 'long':
            # Broke above resistance but closed back below
            broke_above = close_arr > res_arr
            closed_back_below = close_arr < res_arr
            result['is_failed_breakout'] = bool(broke_above and closed_back_below)
        
        elif direction == 'short':
            # Broke below support but closed back above
            broke_below = close_arr < sup_arr
            closed_back_above = close_arr > sup_arr
            result['is_failed_breakout'] = bool(broke_below and closed_back_above)
        
        return result