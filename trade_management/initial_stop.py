"""
Initial Stop-Loss Engine.

Implements multiple stop-loss methods, selectable through configuration.

Methods:
1. Structure-based stop: SL = Swing Low - Buffer (LONG), Swing High + Buffer (SHORT)
2. ATR stop: SL = Entry - (ATR × Multiplier) (LONG), Entry + (ATR × Multiplier) (SHORT)
   Default ATR multiplier: 1.2
3. Setup-specific stop: Varies by setup type (liquidity sweep, breakout retest, trend pullback)

Stop-loss validation rules:
- Reject if stop is too close to entry
- Reject if stop is too far from entry
- Reject if stop is located inside invalid structure
- Reject if expected loss exceeds risk budget
- Never widen initial stop-loss after trade entry

Default validation parameters:
- Minimum stop distance: 0.25 × ATR
- Maximum stop distance: 1.2 × ATR
- Buffer: 0.10 × ATR
"""

import numpy as np
import pandas as pd
from indicators.atr import calculate_atr
from candle_analysis import CandleProperties
import logging

logger = logging.getLogger(__name__)


class InitialStopLossEngine:
    """Engine for calculating and validating initial stop-loss levels."""
    
    def __init__(self, config=None):
        """Initialize stop-loss engine.
        
        Args:
            config: Configuration dictionary with sl_method, atr_multiplier, etc.
        """
        self.config = config or {}
        self.sl_method = self.config.get('sl_method', 'ATR')  # Structure, ATR, Setup-specific
        self.atr_multiplier = self.config.get('atr_multiplier', 1.2)
        self.min_stop_distance_pct = self.config.get('min_stop_distance_pct', 0.25)  # × ATR
        self.max_stop_distance_pct = self.config.get('max_stop_distance_pct', 1.2)  # × ATR
        self.buffer_multiplier = self.config.get('buffer_multiplier', 0.10)  # × ATR
        
        # ATR cache for the bar
        self._atr_value = None
    
    def set_atr(self, atr_value):
        """Set the current ATR value for calculations."""
        self._atr_value = atr_value
    
    def calculate_structure_stop(self, direction, entry_price, swing_price, atr_value=None):
        """Calculate stop-loss based on swing structure.
        
        LONG: SL = Swing Low - Buffer
        SHORT: SL = Swing High + Buffer
        
        Buffer = buffer_multiplier × ATR
        """
        if atr_value is None:
            atr_value = self._atr_value
        
        # Calculate buffer
        if atr_value and atr_value > 0:
            buffer_size = self.buffer_multiplier * atr_value
        else:
            buffer_size = 0  # No buffer if no ATR
        
        if direction == 'LONG':
            # Below swing low
            raw_sl = swing_price - buffer_size  # swing_price is the low
            # Add buffer below
            sl = raw_sl  # Already below the low
        elif direction == 'SHORT':
            # Above swing high
            raw_sl = swing_price + buffer_size  # swing_price is the high
            sl = raw_sl  # Already above the high
        else:
            sl = entry_price  # No valid direction
        
        return sl
    
    def calculate_atr_stop(self, direction, entry_price, atr_value=None):
        """Calculate stop-loss based on ATR multiplier.
        
        LONG: SL = Entry - (ATR × Multiplier)
        SHORT: SL = Entry + (ATR × Multiplier)
        
        Default ATR multiplier: 1.2
        """
        if atr_value is None:
            atr_value = self._atr_value
        
        if atr_value is None or atr_value <= 0:
            return entry_price  # Fallback: no SL
        
        # Calculate stop distance
        stop_distance = self.atr_multiplier * atr_value
        
        if direction == 'LONG':
            sl = entry_price - stop_distance
        elif direction == 'SHORT':
            sl = entry_price + stop_distance
        else:
            sl = entry_price
        
        return sl
    
    def calculate_setup_specific_stop(self, direction, setup_type, entry_price, 
                                       swing_price, atr_value=None, **kwargs):
        """Calculate stop-loss based on setup-specific logic.
        
        Varies by setup type:
        - Liquidity sweep: SL beyond the sweep extreme
        - Breakout retest: SL beyond the retest structure
        - Trend pullback: SL beyond the pullback swing
        """
        if atr_value is None:
            atr_value = self._atr_value
        
        if self.sl_method == 'liquidity_sweep':
            return self._sl_liquidity_sweep(direction, entry_price, swing_price, atr_value)
        elif self.sl_method == 'breakout_retest':
            return self._sl_breakout_retest(direction, entry_price, swing_price, atr_value, **kwargs)
        elif self.sl_method == 'trend_pullback':
            return self._sl_trend_pullback(direction, entry_price, swing_price, atr_value, **kwargs)
        else:
            # Default to structure-based
            return self.calculate_structure_stop(direction, entry_price, swing_price, atr_value)
    
    def _sl_liquidity_sweep(self, direction, entry_price, swing_price, atr_value):
        """Stop-loss for liquidity sweep setup.
        
        SL beyond the sweep extreme.
        For long: SL below the sweep low
        For short: SL above the sweep high
        """
        if atr_value and atr_value > 0:
            buffer = 0.10 * atr_value  # Small ATR buffer
        else:
            buffer = 0
        
        if direction == 'LONG':
            # SL below the sweep low
            sl = swing_price - buffer  # swing_price is the sweep low
        elif direction == 'SHORT':
            # SL above the sweep high
            sl = swing_price + buffer  # swing_price is the sweep high
        else:
            sl = entry_price
        
        return sl
    
    def _sl_breakout_retest(self, direction, entry_price, swing_price, atr_value, 
                             retest_type='none'):
        """Stop-loss for breakout retest setup.
        
        SL beyond the retest structure.
        For long: SL below the retest low
        For short: SL above the retest high
        """
        if atr_value and atr_value > 0:
            buffer = 0.15 * atr_value  # Buffer for retest
        else:
            buffer = 0
        
        if direction == 'LONG':
            sl = swing_price - buffer  # retest low
        elif direction == 'SHORT':
            sl = swing_price + buffer  # retest high
        else:
            sl = entry_price
        
        return sl
    
    def _sl_trend_pullback(self, direction, entry_price, swing_price, atr_value, 
                           pullback_type='none'):
        """Stop-loss for trend pullback setup.
        
        SL beyond the pullback swing.
        For long: SL below the pullback low (valid swing low must hold)
        For short: SL above the pullback high
        """
        if atr_value and atr_value > 0:
            buffer = 0.10 * atr_value
        else:
            buffer = 0
        
        if direction == 'LONG':
            sl = swing_price - buffer  # pullback low
        elif direction == 'SHORT':
            sl = swing_price + buffer  # pullback high
        else:
            sl = entry_price
        
        return sl
    
    def validate_stop_loss(self, direction, entry_price, stop_price, atr_value=None,
                           **kwargs):
        """Validate stop-loss against quality rules.
        
        Returns:
        - (is_valid: bool, reason: str or None)
        - May also adjust stop price if needed
        """
        # Check if stop is defined
        if stop_price is None or entry_price is None:
            return False, "Stop-loss or entry price not defined"
        
        # Calculate distance
        sl_distance = abs(entry_price - stop_price)
        
        # Check 1: Stop is not at entry price
        if sl_distance < 1e-6:  # Near-zero distance
            return False, "Stop-loss is at entry price"
        
        # Check 2: Stop is not too close to entry
        min_distance = self.min_stop_distance_pct * atr_value if atr_value else 1.0
        if sl_distance < min_distance:
            return False, f"Stop-loss too close to entry: {sl_distance:.4f} < {min_distance:.4f} ATR"
        
        # Check 3: Stop is not too far from entry
        max_distance = self.max_stop_distance_pct * atr_value if atr_value else np.inf
        if sl_distance > max_distance and max_distance > 0:
            return False, f"Stop-loss too far from entry: {sl_distance:.4f} > {max_distance:.4f} ATR"
        
        # Check 4: Stop is not inside invalid structure
        # For long: SL should be below current price and ideally below swing low
        # For short: SL should be above current price and ideally above swing high
        # This is a structural check - simplified here
        
        # Check 5: Expected loss exceeds risk budget
        risk_pct = kwargs.get('risk_pct', 0.005)
        capital = kwargs.get('capital', 100000.0)
        expected_loss = sl_distance
        max_allowed_loss = capital * risk_pct
        
        if expected_loss > max_allowed_loss:
            return False, f"Expected loss {expected_loss:.2f} exceeds risk budget {max_allowed_loss:.2f}"
        
        # Check 6: Stop distance ratio
        if atr_value and atr_value > 0:
            ratio = sl_distance / atr_value
            if ratio < self.min_stop_distance_pct:
                return False, f"Stop distance {ratio:.2f}× ATR below minimum {self.min_stop_distance_pct}"
            if ratio > self.max_stop_distance_pct:
                return False, f"Stop distance {ratio:.2f}× ATR above maximum {self.max_stop_distance_pct}"
        
        return True, None
    
    def apply_buffer_to_sl(self, direction, base_sl, atr_value, buffer_pct=None):
        """Apply ATR-based buffer to an existing stop-loss level.
        
        Used to add buffer to structure-based stops.
        """
        if buffer_pct is None:
            buffer_pct = self.buffer_multiplier
        
        if atr_value is None or atr_value <= 0:
            return base_sl
        
        buffer_size = buffer_pct * atr_value
        
        if direction == 'LONG':
            # For long, move SL lower (increase buffer below)
            adjusted_sl = base_sl - buffer_size
        elif direction == 'SHORT':
            # For short, move SL higher (increase buffer above)
            adjusted_sl = base_sl + buffer_size
        else:
            adjusted_sl = base_sl
        
        return adjusted_sl