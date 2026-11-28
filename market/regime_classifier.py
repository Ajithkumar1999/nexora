"""
Market Regime Classifier.

Classifies market conditions into deterministic regimes based on measurable features.
AI can explain the regime but cannot override or fabricate calculated features.

Regimes:
- STRONG_BULLISH: Strong uptrend, high volatility, robust structure
- BULLISH: Uptrend with moderate conditions
- STRONG_BEARISH: Strong downtrend, high volatility, robust structure
- BEARISH: Downtrend with moderate conditions
- SIDEWAYS: Range-bound market, no clear trend
- HIGH_VOLATILITY: Elevated volatility regime
- BREAKOUT_TRANSITION: Market breaking out of prior structure
- REVERSAL_TRANSITION: Market reversing from prior trend
- NO_TRADE: Conflicting signals or uncertain conditions
"""

import numpy as np
import pandas as pd
from .swing_detector import SwingDetector, MarketStructure
from indicators.vwap import (
    calculate_vwap,
    is_price_above_vwap,
    is_price_below_vwap,
    calculate_vwap_percentage_deviation,
)
from indicators.volume import is_volume_spike, calculate_volume_ratio


class RegimeClassifier:
    """Classifies market regime based on measurable rules."""
    
    def __init__(self, swing_lookback=5, ema_fast=20, ema_slow=50,
                 atr_period=14, volatility_threshold=2.0,
                 volume_threshold=1.5, regime_lookback=20):
        self.swing_lookback = swing_lookback
        self.ema_fast = ema_fast
        self.ema_slow = ema_slow
        self.atr_period = atr_period
        self.volatility_threshold = volatility_threshold
        self.volume_threshold = volume_threshold
        self.regime_lookback = regime_lookback
        self.swing_detector = SwingDetector(swing_lookback, swing_lookback)
        self.mstructure = MarketStructure(swing_lookback)
    
    def classify(self, data):
        """Classify the current market regime.
        
        Args:
            data: DataFrame with OHLCV data, must include 5m timeframe data
                with sufficient history for higher timeframe context
        
        Returns:
            Dictionary with regime classification and supporting features
        """
        if data.empty or len(data) < self.regime_lookback:
            return self._default_regime('insufficient_data')
        
        close = data['close']
        high = data['high']
        low = data['low']
        volume = data['volume']
        
        # Calculate features
        # 1. EMA alignment
        fast_ema = close.ewm(span=self.ema_fast, adjust=False).mean()
        slow_ema = close.ewm(span=self.ema_slow, adjust=False).mean()
        ema_bullish = fast_ema > slow_ema
        ema_bearish = fast_ema < slow_ema
        
        # 2. Trend structure
        structure = self.mstructure.analyze_structure(high, low, close)
        bullish_structure = structure['bullish_structure']
        bearish_structure = structure['bearish_structure']
        trend = structure['trend']
        
        # 3. VWAP positioning
        vwap = calculate_vwap(high, low, close, volume)
        if len(vwap) > 0:
            price_vs_vwap = calculate_vwap_percentage_deviation(close.iloc[-1], vwap.iloc[-1])
            above_vwap = price_vs_vwap > 0
            below_vwap = price_vs_vwap < 0
        else:
            price_vs_vwap = 0
            above_vwap = False
            below_vwap = False
        
        # 4. Volatility (ATR-based)
        atr = self._calculate_atr(high, low, close)
        current_atr = atr.iloc[-1] if len(atr) > 0 else 0
        atr_sma = atr.rolling(window=self.regime_lookback).mean().iloc[-1] if len(atr) >= self.regime_lookback else current_atr
        volatility_ratio = current_atr / atr_sma if atr_sma > 0 else 1
        high_volatility = volatility_ratio > self.volatility_threshold
        
        # 5. Swing structure analysis
        swing_highs = self.swing_detector.detect_swing_highs(high, self.swing_lookback)
        swing_lows = self.swing_detector.detect_swing_lows(low, self.swing_lookback)
        
        swing_high_prices = high[swing_highs]
        swing_low_prices = low[swing_lows]
        
        # 6. Trend determination from swings
        bullish_swing_count = 0
        bearish_swing_count = 0
        
        if len(swing_low_prices) >= 2:
            for i in range(1, len(swing_low_prices)):
                if swing_low_prices.iloc[i] > swing_low_prices.iloc[i-1]:
                    bullish_swing_count += 1
        
        if len(swing_high_prices) >= 2:
            for i in range(1, len(swing_high_prices)):
                if swing_high_prices.iloc[i] < swing_high_prices.iloc[i-1]:
                    bearish_swing_count += 1
        
        # 7. Volume confirmation
        vol_ratio = calculate_volume_ratio(volume, 10)
        high_volume = vol_ratio.iloc[-1] > self.volume_threshold if len(vol_ratio) > 0 else False
        
        # 8. Higher highs/lower lows check
        hh_count = len(structure.get('hh_indices', []))
        hl_count = len(structure.get('hl_indices', []))
        lh_count = len(structure.get('lh_indices', []))
        ll_count = len(structure.get('ll_indices', []))
        
        # Regime classification logic (deterministic, rules-based)
        regime = 'NO_TRADE'
        regime_confidence = 0
        regime_notes = []
        
        # STRONG_BULLISH: EMA bullish + bullish structure + higher highs + not high vol
        if (ema_bullish.iloc[-1] and bullish_structure and 
            hh_count > hl_count and not high_volatility):
            regime = 'STRONG_BULLISH'
            regime_confidence = 85
            regime_notes.extend([
                'EMA fast above slow (bullish)',
                'Bullish market structure',
                'Higher highs dominating',
                'Volatility within normal range'
            ])
        
        # BULLISH: EMA bullish + some structure, or higher lows dominant
        elif (ema_bullish.iloc[-1] and (bullish_structure or bullish_swing_count > bearish_swing_count) and not high_volatility):
            regime = 'BULLISH'
            regime_confidence = 70
            regime_notes.extend([
                'EMA fast above slow',
                'Some bullish structure present',
                'Higher lows visible'
            ])
        
        # STRONG_BEARISH: EMA bearish + bearish structure + lower lows + not high vol
        elif (ema_bearish.iloc[-1] and bearish_structure and 
              ll_count > lh_count and not high_volatility):
            regime = 'STRONG_BEARISH'
            regime_confidence = 85
            regime_notes.extend([
                'EMA fast below slow (bearish)',
                'Bearish market structure',
                'Lower lows dominating',
                'Volatility within normal range'
            ])
        
        # BEARISH: EMA bearish + some structure
        elif (ema_bearish.iloc[-1] and (bearish_structure or bearish_swing_count > bullish_swing_count) and not high_volatility):
            regime = 'BEARISH'
            regime_confidence = 70
            regime_notes.extend([
                'EMA fast below slow',
                'Some bearish structure present',
                'Lower highs visible'
            ])
        
        # HIGH_VOLATILITY: Take precedence when volatility is extreme
        elif high_volatility:
            # Determine direction within high vol
            if ema_bullish.iloc[-1] and bullish_structure:
                regime = 'HIGH_VOLATILITY'
                regime_confidence = 60
                regime_notes.append('High volatility in bullish mode')
            elif ema_bearish.iloc[-1] and bearish_structure:
                regime = 'HIGH_VOLATILITY'
                regime_confidence = 60
                regime_notes.append('High volatility in bearish mode')
            else:
                regime = 'HIGH_VOLATILITY'
                regime_confidence = 60
                regime_notes.append('High volatility, no clear trend')
        
        # SIDEWAYS: No strong trend in either direction
        elif (not ema_bullish.iloc[-1] and not ema_bearish.iloc[-1] and 
              abs(hh_count - hl_count) < 2 and abs(ll_count - lh_count) < 2):
            regime = 'SIDEWAYS'
            regime_confidence = 55
            regime_notes.extend([
                'EMA flat (no clear alignment)',
                'Balanced high/low counts',
                'Range-bound conditions'
            ])
        
        # BREAKOUT_TRANSITION: Structure suggests breakout
        elif (hh_count > hl_count + 1 and not ema_bullish.iloc[-1]) or \
             (ll_count > lh_count + 1 and not ema_bearish.iloc[-1]):
            regime = 'BREAKOUT_TRANSITION'
            regime_confidence = 65
            regime_notes.append('Breakout structure detected')
        
        # REVERSAL_TRANSITION: Trend showing signs of exhaustion
        elif (bullish_swing_count > 0 and bearish_swing_count > 0 and 
              not high_volatility and not ema_bullish.iloc[-1] and not ema_bearish.iloc[-1]):
            regime = 'REVERSAL_TRANSITION'
            regime_confidence = 60
            regime_notes.append('Reversal patterns visible')
        
        # NO_TRADE: Fallback
        else:
            regime = 'NO_TRADE'
            regime_confidence = 30
            regime_notes.append('Conflicting or uncertain signals')
        
        return {
            'regime': regime,
            'regime_confidence': regime_confidence,
            'regime_notes': regime_notes,
            'features': {
                'ema_bullish': ema_bullish.iloc[-1],
                'ema_bearish': ema_bearish.iloc[-1],
                'trend': trend,
                'bullish_structure': bullish_structure,
                'bearish_structure': bearish_structure,
                'price_vs_vwap_pct': price_vs_vwap,
                'above_vwap': above_vwap,
                'below_vwap': below_vwap,
                'volatility_ratio': volatility_ratio,
                'high_volatility': high_volatility,
                'bullish_swing_count': bullish_swing_count,
                'bearish_swing_count': bearish_swing_count,
                'hh_count': hh_count,
                'hl_count': hl_count,
                'lh_count': lh_count,
                'll_count': ll_count,
                'hh_minus_hl': hh_count - hl_count,
                'll_minus_lh': ll_count - lh_count,
            }
        }
    
    def _calculate_atr(self, high, low, close, period=None):
        """Calculate ATR for volatility assessment."""
        if period is None:
            period = self.atr_period
        
        high_vals = high.values if isinstance(high, pd.Series) else high
        low_vals = low.values if isinstance(low, pd.Series) else low
        close_vals = close.values if isinstance(close, pd.Series) else close
        
        n = len(high_vals)
        tr = np.zeros(n)
        
        for i in range(1, n):
            tr1 = high_vals[i] - low_vals[i]
            tr2 = np.abs(high_vals[i] - close_vals[i-1])
            tr3 = np.abs(low_vals[i] - close_vals[i-1])
            tr[i] = max(tr1, tr2, tr3)
        
        # First TR = high - low
        tr[0] = high_vals[0] - low_vals[0]
        
        # Smoothed ATR
        atr = pd.Series(tr).rolling(window=period).mean()
        return atr
    
    def _default_regime(self, reason='insufficient_data'):
        """Return default regime when data is insufficient."""
        return {
            'regime': 'NO_TRADE',
            'regime_confidence': 10,
            'regime_notes': [f'{reason}: insufficient data for classification'],
            'features': {}
        }