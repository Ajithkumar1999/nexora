"""
AI Setup Agent - Agent 2.

Detects and evaluates trade setups:
- Swing highs/lows
- HH/HL/LH/LL
- BOS
- CHoCH
- Trend
- Range
- Structure invalidation

Produces candidates only. Does not approve or reject trades.
"""

import numpy as np
import pandas as pd
import logging

logger = logging.getLogger(__name__)


class SetupAgent:
    """Agent 2: Market Structure Agent.
    
    Detects market structure elements that form the basis of trade setups.
    All detections are based on measurable rules, not AI discretion.
    """
    
    def __init__(self, config=None):
        self.config = config or {}
        self.swing_lookback = self.config.get('swing_lookback', 5)
    
    def detect_structure(self, data):
        """Detect market structure elements.
        
        Returns:
            Dict with structure detection results
        """
        if data.empty:
            return {}
        
        close = data['close']
        high = data['high']
        low = data['low']
        
        # Detect swing highs and lows
        swing_highs = self._detect_swing_points(high, 'high', self.swing_lookback)
        swing_lows = self._detect_swing_points(low, 'low', self.swing_lookback)
        
        # Calculate HH/HL/LH/LL
        hh_count, hl_count, lh_count, ll_count = self._calculate_hhlLl(swing_highs, swing_lows)
        
        # Detect Break of Structure (BOS)
        bos_bullish = self._detect_bos(swing_highs, 'bullish')
        bos_bearish = self._detect_bos(swing_lows, 'bearish')
        
        # Detect Change of Character (CHOCH)
        choch_bullish = self._detect_choch(swing_highs, swing_lows, 'bullish')
        choch_bearish = self._detect_choch(swing_highs, swing_lows, 'bearish')
        
        # Trend determination
        if hh_count > hl_count and hh_count > lower_highs if 'lower_highs' in dir() else True:
            trend = 'bullish'
        elif ll_count > lh_count:
            trend = 'bearish'
        else:
            trend = 'sideways'
        
        # Structure validity
        structure_valid = self._check_structure_validity(swing_highs, swing_lows, trend)
        
        return {
            'swing_highs': swing_highs,
            'swing_lows': swing_lows,
            'hh_count': hh_count,
            'hl_count': hl_count,
            'lh_count': lh_count,
            'll_count': ll_count,
            'trend': trend,
            'bullish_structure': hh_count > hl_count,
            'bearish_structure': ll_count > lh_count,
            'bos_bullish': bos_bullish,
            'bos_bearish': bos_bearish,
            'choch_bullish': choch_bullish,
            'choch_bearish': choch_bearish,
            'structure_valid': structure_valid,
            'trend_strength': max(hh_count, hl_count, ll_count, lh_count),
        }
    
    def _detect_swing_points(self, price_series, point_type, lookback):
        """Detect swing highs or lows."""
        vals = price_series.values if isinstance(price_series, pd.Series) else price_series
        points = []
        
        for i in range(lookback, len(vals) - lookback):
            if point_type == 'high':
                is_swing = (vals[i] >= vals[i-lookback] and vals[i] >= vals[i+lookback])
            else:  # low
                is_swing = (vals[i] <= vals[i-lookback] and vals[i] <= vals[i+lookback])
            
            if is_swing:
                points.append(vals[i])
        
        return points
    
    def _calculate_hhlLl(self, swing_highs, swing_lows):
        """Calculate higher highs/lower lows counts."""
        hh = 0  # Higher Highs
        hl = 0  # Higher Lows
        lh = 0  # Lower Highs
        ll = 0  # Lower Lows
        
        if len(swing_highs) >= 2:
            sorted_hhs = sorted(swing_highs)
            for i in range(1, len(sorted_hhs)):
                if sorted_hhs[i] > sorted_hhs[i-1]:
                    hh += 1
                else:
                    lh += 1
        
        if len(swing_lows) >= 2:
            sorted_lls = sorted(swing_lows)
            for i in range(1, len(sorted_lls)):
                if sorted_lls[i] > sorted_lls[i-1]:
                    hl += 1
                else:
                    ll += 1
        
        return hh, hl, lh, ll
    
    def _detect_bos(self, swing_points, direction):
        """Detect Break of Structure."""
        if len(swing_points) < 2:
            return False
        
        if direction == 'bullish':
            # Bullish BOS: latest high > previous high
            return swing_points[-1] > swing_points[-2]
        else:
            # Bearish BOS: latest low < previous low
            return swing_points[-1] < swing_points[-2]
    
    def _detect_choch(self, swing_highs, swing_lows, trend_direction):
        """Detect Change of Character."""
        if trend_direction == 'bullish':
            # In bullish trend: CHoCH = lower high
            if len(swing_highs) >= 2:
                return swing_highs[-1] < swing_highs[-2]
        else:
            # In bearish trend: CHoCH = lower low
            if len(swing_lows) >= 2:
                return swing_lows[-1] < swing_lows[-2]
        
        return False
    
    def _check_structure_validity(self, swing_highs, swing_lows, trend):
        """Check if current structure is valid (not invalidated)."""
        if trend == 'bullish':
            # Bullish structure valid if no lower low has formed
            if len(swing_lows) >= 2:
                # Check if most recent low is lower than previous
                sorted_lows = sorted(swing_lows)
                if sorted_lows[-1] < sorted_lows[-2]:
                    return False  # Structure invalidated
        elif trend == 'bearish':
            # Bearish structure valid if no higher high has formed
            if len(swing_highs) >= 2:
                sorted_highs = sorted(swing_highs, reverse=True)
                if sorted_highs[-1] > sorted_highs[-2]:
                    return False  # Structure invalidated
        
        return True
    
    def evaluate_setup(self, data, regime_info, signal_criteria):
        """Evaluate if current market conditions favor a setup.
        
        Returns:
            Dict with setup evaluation and candidate quality
        """
        structure = self.detect_structure(data)
        
        evaluation = {
            'setup_quality': 'unknown',
            'compatible_regime': False,
            'structure_compatible': False,
            'confidence': 0,
            'invalidation_risks': [],
        }
        
        direction = signal_criteria.get('direction', 'LONG')
        setup_type = signal_criteria.get('setup_type', '')
        
        # Check regime compatibility
        regime = regime_info.get('regime', 'NO_TRADE') if isinstance(regime_info, dict) else regime_info
        
        if direction == 'LONG':
            compatible_regimes = ['STRONG_BULLISH', 'BULLISH']
        else:
            compatible_regimes = ['STRONG_BEARISH', 'BEARISH']
        
        evaluation['compatible_regime'] = regime in compatible_regimes
        
        # Check structure compatibility
        structure_compatible = structure.get('bullish_structure', False) if direction == 'LONG' else structure.get('bearish_structure', False)
        evaluation['structure_compatible'] = structure_compatible
        
        # Calculate confidence
        confidence = 0
        if evaluation['compatible_regime']:
            confidence += 30
        if evaluation['structure_compatible']:
            confidence += 30
        if structure.get('structure_valid', False):
            confidence += 20
        if structure.get('bos_bullish', False) if direction == 'LONG' else structure.get('bos_bearish', False):
            confidence += 20
        
        evaluation['confidence'] = min(confidence, 100)
        
        # Identify invalidation risks
        if not structure.get('structure_valid', False):
            evaluation['invalidation_risks'].append('Structure recently invalidated (CHOCH)')
        
        if regime == 'HIGH_VOLATILITY':
            evaluation['invalidation_risks'].append('High volatility - increased reversal risk')
        
        if not evaluation['compatible_regime']:
            evaluation['invalidation_risks'].append(f'Regime {regime} incompatible with {direction} direction')
        
        return evaluation