"""
Swing High/Low Detector.

Identifies swing points based on lookback periods.
A swing high is a peak where price rises then falls.
A swing low is a trough where price falls then rises.

Uses fractal logic: a bar is a swing high if it's higher than 
N bars before and N bars after.
"""

import numpy as np
import pandas as pd


class SwingDetector:
    """Detect swing highs and swing lows with configurable lookback."""
    
    def __init__(self, lookback_high=5, lookback_low=5):
        """Initialize swing detector.
        
        Args:
            lookback_high: Number of bars to look left/right for swing high
            lookback_low: Number of bars to look left/right for swing low
        """
        self.lookback_high = lookback_high
        self.lookback_low = lookback_low
        
    def detect_swing_highs(self, high, lookback=None):
        """Detect swing highs in price series.
        
        A swing high at bar i means:
        - high[i] > high[i-j] for j in 1..lookback (left)
        - high[i] > high[i+j] for j in 1..lookback (right)
        
        Uses vectorized operations with padding for edge effects.
        """
        if lookback is None:
            lookback = self.lookback_high
        
        high_vals = high.values if isinstance(high, pd.Series) else high
        n = len(high_vals)
        
        swing_highs = np.zeros(n, dtype=bool)
        
        for i in range(lookback, n - lookback):
            # Check if current bar is higher than all bars in lookback window
            left_window = high_vals[i-lookback:i]
            right_window = high_vals[i+1:i+1+lookback]
            
            if high_vals[i] > left_window.max() and high_vals[i] > right_window.max():
                swing_highs[i] = True
        
        return swing_highs
    
    def detect_swing_lows(self, low, lookback=None):
        """Detect swing lows in price series.
        
        A swing low at bar i means:
        - low[i] < low[i-j] for j in 1..lookback (left)
        - low[i] < low[i+j] for j in 1..lookback (right)
        """
        if lookback is None:
            lookback = self.lookback_low
        
        low_vals = low.values if isinstance(low, pd.Series) else low
        n = len(low_vals)
        
        swing_lows = np.zeros(n, dtype=bool)
        
        for i in range(lookback, n - lookback):
            left_window = low_vals[i-lookback:i]
            right_window = low_vals[i+1:i+1+lookback]
            
            if low_vals[i] < left_window.min() and low_vals[i] < right_window.min():
                swing_lows[i] = True
        
        return swing_lows
    
    def get_swing_points(self, high, low, close, 
                         swing_high_lookback=5, swing_low_lookback=5):
        """Get both swing highs and lows with their prices and indices.
        
        Returns:
        - Dictionary with swing high indices, prices, and bars
        - Dictionary with swing low indices, prices, and bars
        """
        high_swings = self.detect_swing_highs(high, swing_high_lookback)
        low_swings = self.detect_swing_lows(low, swing_low_lookback)
        
        swing_high_points = []
        for i in range(len(high_swings)):
            if high_swings[i]:
                swing_high_points.append({
                    'index': i,
                    'price': high.iloc[i],
                    'bar_position': i
                })
        
        swing_low_points = []
        for i in range(len(low_swings)):
            if low_swings[i]:
                swing_low_points.append({
                    'index': i,
                    'price': low.iloc[i],
                    'bar_position': i
                })
        
        return swing_high_points, swing_low_points


class MarketStructure:
    """Market structure analysis: HH/HL/LH/LL, BOS, CHoCH."""
    
    def __init__(self, swing_lookback=5):
        self.swing_lookback = swing_lookback
        self.swing_detector = SwingDetector(swing_lookback, swing_lookback)
    
    def analyze_structure(self, high, low, close):
        """Analyze market structure.
        
        Determines:
        - Trend direction (bullish/bearish/sideways)
        - Higher highs / higher lows (HH/HL)
        - Lower highs / lower lows (LH/LL)
        - Structure breaks (BOS/CHOCH)
        """
        # Detect swing points
        swing_highs = self.swing_detector.detect_swing_highs(high, self.swing_lookback)
        swing_lows = self.swing_detector.detect_swing_lows(low, self.swing_lookback)
        
        # Extract swing high/low prices and indices
        swing_high_prices = high[swing_highs].values if len(swing_highs) > 0 else []
        swing_low_prices = low[swing_lows].values if len(swing_lows) > 0 else []
        
        swing_high_indices = np.where(swing_highs)[0].tolist() if len(swing_highs) > 0 else []
        swing_low_indices = np.where(swing_lows)[0].tolist() if len(swing_lows) > 0 else []
        
        # Determine trend structure
        structure = {
            'trend': 'sideways',
            'hh_indices': [],  # Higher Highs
            'hl_indices': [],  # Higher Lows
            'lh_indices': [],  # Lower Highs
            'll_indices': [],  # Lower Lows
            'bos_occurred': False,
            'choch_occurred': False,
            'bullish_structure': False,
            'bearish_structure': False,
        }
        
        if len(swing_low_prices) >= 2 and len(swing_high_prices) >= 2:
            # Check for higher highs and higher lows
            for i in range(1, len(swing_high_prices)):
                if swing_high_prices[i] > swing_high_prices[i-1]:
                    structure['hh_indices'].append(swing_high_indices[i] if i < len(swing_high_indices) else 0)
                else:
                    structure['lh_indices'].append(swing_high_indices[i] if i < len(swing_high_indices) else 0)
            
            for i in range(1, len(swing_low_prices)):
                if swing_low_prices[i] > swing_low_prices[i-1]:
                    structure['hl_indices'].append(swing_low_indices[i] if i < len(swing_low_indices) else 0)
                else:
                    structure['ll_indices'].append(swing_low_indices[i] if i < len(swing_low_indices) else 0)
            
            # Determine dominant structure
            if len(structure['hh_indices']) > len(structure['lh_indices']):
                structure['bullish_structure'] = True
                structure['trend'] = 'bullish'
            elif len(structure['ll_indices']) > len(structure['ll_indices']):
                structure['bearish_structure'] = True
                structure['trend'] = 'bearish'
            else:
                structure['trend'] = 'sideways'
        elif len(swing_high_prices) >= 2:
            # Only highs available
            structure['trend'] = 'sideways'
        elif len(swing_low_prices) >= 2:
            # Only lows available
            structure['trend'] = 'sideways'
        
        # Check for Break of Structure (BOS)
        # Bullish BOS: price makes a new higher high
        if len(swing_high_prices) >= 2:
            if swing_high_prices[-1] > swing_high_prices[-2]:
                structure['bos_occurred'] = True
                structure['bullish_structure'] = True
        
        # Check for Change of Character (CHOCH)
        # CHoCH in uptrend: lower high; in downtrend: lower low
        if structure['bullish_structure'] and len(swing_low_prices) >= 2:
            if swing_low_prices[-1] < swing_low_prices[-2]:
                structure['choch_occurred'] = True
                structure['trend'] = 'sideways'  # Trend may be ending
        
        if structure['bearish_structure'] and len(swing_high_prices) >= 2:
            if swing_high_prices[-1] < swing_high_prices[-2]:
                structure['choch_occurred'] = True
                structure['trend'] = 'sideways'
        
        return structure