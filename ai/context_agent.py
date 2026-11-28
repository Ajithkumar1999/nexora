"""
AI Context Agent - Agent 1.

Analyzes market context:
- 1h context
- 15m trend
- 5m structure
- VWAP
- Support/resistance
- Volatility
- Market regime

This agent provides analysis and explanation but DOES NOT make trading decisions.
The deterministic risk engine always has final approval.
"""

import numpy as np
import pandas as pd
import logging
from collections import defaultdict

logger = logging.getLogger(__name__)


class MarketContextAgent:
    """Agent 1: Market Context Analyzer.
    
    Provides qualitative and quantitative analysis of market context
    without overriding deterministic rules.
    """
    
    def __init__(self, config=None):
        self.config = config or {}
    
    def analyze(self, data, regime_info, signal_info):
        """Analyze market context for a given signal.
        
        Args:
            data: OHLCV DataFrame
            regime_info: Regime classification dict
            signal_info: SignalInfo object
            
        Returns:
            Dict with context analysis
        """
        if data.empty:
            return {'error': 'No data provided'}
        
        close = data['close']
        high = data['high']
        low = data['low']
        volume = data['volume']
        
        # Calculate current features
        current_close = close.iloc[-1]
        current_high = high.iloc[-1]
        current_low = low.iloc[-1]
        
        # VWAP analysis
        vwap = (high + low + close) / 3
        vwap_cumsum = (vwap * volume).cumsum() / volume.cumsum()
        current_vwap = vwap_cumsum.iloc[-1] if len(vwap_cumsum) > 0 else current_close
        price_vs_vwap = (current_close - current_vwap) / current_vwap * 100
        
        # Support/Resistance levels from recent swing points
        swing_highs = self._find_swing_highs(high, 3)
        swing_lows = self._find_swing_lows(low, 3)
        
        # Nearest resistance above current price
        nearest_resistance = None
        nearest_support = None
        
        if swing_highs:
            resistances = [p for p in swing_highs if p > current_close]
            if resistances:
                nearest_resistance = min(resistances, key=lambda p: p - current_close)
        
        if swing_lows:
            supports = [p for p in swing_lows if p < current_close]
            if supports:
                nearest_support = max(supports, key=lambda p: current_close - p)
        
        # Volatility check
        atr = np.abs(high - low).rolling(window=14).mean().iloc[-1] if len(high) >= 14 else 0
        current_range = current_high - current_low
        volatility_pct = atr / current_range * 100 if current_range > 0 else 0
        
        # Trend analysis from EMAs
        ema_fast = close.ewm(span=20, adjust=False).mean().iloc[-1]
        ema_slow = close.ewm(span=50, adjust=False).mean().iloc[-1]
        trend_bias = 'bullish' if ema_fast > ema_slow else 'bearish' if ema_fast < ema_slow else 'sideways'
        
        # Market structure
        higher_highs = 0
        higher_lows = 0
        lower_highs = 0
        lower_lows = 0
        
        if len(swing_highs) >= 2:
            swing_high_list = sorted(swing_highs)
            for i in range(1, len(swing_high_list)):
                if swing_high_list[i] > swing_high_list[i-1]:
                    higher_highs += 1
                else:
                    lower_highs += 1
        
        if len(swing_lows) >= 2:
            swing_low_list = sorted(swing_lows)
            for i in range(1, len(swing_low_list)):
                if swing_low_list[i] > swing_low_list[i-1]:
                    higher_lows += 1
                else:
                    lower_lows += 1
        
        # Construct analysis
        analysis = {
            'price_vs_vwap_pct': round(price_vs_vwap, 2),
            'price_vs_vwap_position': 'above' if price_vs_vwap > 0 else 'below',
            'trend_bias': trend_bias,
            'nearest_resistance': round(nearest_resistance, 2) if nearest_resistance else None,
            'nearest_support': round(nearest_support, 2) if nearest_support else None,
            'volatility_pct': round(volatility_pct, 2),
            'higher_highs_count': higher_highs,
            'higher_lows_count': higher_lows,
            'lower_highs_count': lower_highs,
            'lower_lows_count': lower_lows,
            'regime': regime_info.get('regime', 'NO_TRADE') if isinstance(regime_info, dict) else regime_info,
            'volume_vs_average': np.median(volume) / np.median(volume.rolling(10).mean()) if len(volume) >= 10 else 1.0,
        }
        
        # Build explanation text
        explanation_parts = []
        
        # Regime
        regime = analysis['regime']
        if regime in ['STRONG_BULLISH', 'BULLISH']:
            explanation_parts.append(f"Market in {regime} regime - long bias favored")
        elif regime in ['STRONG_BEARISH', 'BEARISH']:
            explanation_parts.append(f"Market in {regime} regime - short bias favored")
        elif regime == 'SIDEWAYS':
            explanation_parts.append("Market range-bound - range-edge setups only")
        elif regime == 'HIGH_VOLATILITY':
            explanation_parts.append("High volatility regime - reduce risk or avoid")
        
        # VWAP position
        vwap_pos = analysis['price_vs_vwap_position']
        explanation_parts.append(f"Price {vwap_pos} VWAP ({analysis['price_vs_vwap_pct']:.1f}%)")
        
        # Trend
        explanation_parts.append(f"Trend: {analysis['trend_bias']} (HH:{analysis['higher_highs_count']}, "
                                f"HL:{analysis['higher_lows_count']}, LH:{analysis['lower_highs_count']}, "
                                f"LL:{analysis['lower_lows_count']})")
        
        # Key levels
        if analysis['nearest_resistance']:
            explanation_parts.append(f"Nearest resistance: {analysis['nearest_resistance']}")
        if analysis['nearest_support']:
            explanation_parts.append(f"Nearest support: {analysis['nearest_support']}")
        
        # Volatility
        if analysis['volatility_pct'] > 2.0:
            explanation_parts.append(f"Elevated volatility: {analysis['volatility_pct']:.1f}% of range")
        
        analysis['explanation'] = ' | '.join(explanation_parts)
        
        # Confidence score based on feature alignment
        confidence = 50  # base
        
        if trend_bias in ['bullish', 'bearish'] and regime not in ['HIGH_VOLATILITY', 'NO_TRADE']:
            confidence += 15
        
        if analysis['price_vs_vwap_position'] in ['above', 'below'] and 'long' in signal_info.direction.lower() or 'short' in signal_info.direction.lower():
            confidence += 10
        
        if analysis['nearest_resistance'] or analysis['nearest_support']:
            confidence += 10
        
        confidence = min(confidence, 95)
        analysis['confidence'] = confidence
        
        return analysis
    
    def _find_swing_highs(self, high, lookback=3):
        """Find swing high prices in the data series."""
        high_vals = high.values if isinstance(high, pd.Series) else high
        swing_highs = []
        
        for i in range(lookback, len(high_vals) - lookback):
            if (high_vals[i] >= high_vals[i-lookback] and 
                high_vals[i] >= high_vals[i+lookback]):
                swing_highs.append(high_vals[i])
        
        return swing_highs
    
    def _find_swing_lows(self, low, lookback=3):
        """Find swing low prices in the data series."""
        low_vals = low.values if isinstance(low, pd.Series) else low
        swing_lows = []
        
        for i in range(lookback, len(low_vals) - lookback):
            if (low_vals[i] <= low_vals[i-lookback] and 
                low_vals[i] <= low_vals[i+lookback]):
                swing_lows.append(low_vals[i])
        
        return swing_lows