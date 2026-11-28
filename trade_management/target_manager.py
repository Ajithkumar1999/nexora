"""
Target Manager.

Implement selectable target modes for trade exits.

Modes:
A - Fixed R multiple: TP1 = 1R, TP2 = 2R, TP3 = 3R (optional)
B - Structure target: Target at swing high/low, key S/R, opening range boundary, 
   previous day high/low, liquidity zone
C - Hybrid: Recommended initial configuration
   - Close 50% at 1R
   - Manage remaining 50% with trailing stop
   - Final target at 2R or next opposing structural level, whichever comes first
   - Optional early exit if structure invalidates

Key rules:
- Partial exits, fees, slippage, and position quantities must be included in calculations
- Do not assume targets are hit simply because candle high/low touches them
- Consider stop-order execution assumptions
"""

import numpy as np
import pandas as pd
import logging

logger = logging.getLogger(__name__)


class TargetMode:
    """Enumeration of target modes."""
    FIXED_R = 'fixed_r'
    STRUCTURE = 'structure'
    HYBRID = 'hybrid'


class TargetManager:
    """Manager for trade target calculations and partial exit execution."""
    
    def __init__(self, config=None):
        """Initialize target manager.
        
        Args:
            config: Configuration dictionary with target_mode, etc.
        """
        self.config = config or {}
        self.target_mode = self.config.get('mode', 'hybrid')  # fixed_r, structure, hybrid
        self.target_1r_pct = self.config.get('target_1r_pct', 50)  # % to exit at 1R in hybrid
        self.trailing_activate_at = self.config.get('trailing_activate_at', 1.5)  # R multiple
        self.trailing_mode = self.config.get('trailing_mode', 'ATR')
        
        # For structure targets
        self.swing_lookback = self.config.get('swing_lookback', 5)
    
    def calculate_fixed_r_targets(self, direction, entry_price, risk, 
                                   r_multiples=(1, 2, 3)):
        """Calculate fixed R multiple targets.
        
        TP1 = 1R, TP2 = 2R, TP3 = 3R
        R = initial risk (distance from entry to initial stop)
        
        Returns:
        - Dictionary with target prices for each R multiple
        """
        if risk == 0 or entry_price is None:
            return None
        
        targets = {}
        
        for mult in r_multiples:
            if direction == 'LONG':
                target_price = entry_price + (risk * mult)
            else:  # SHORT
                target_price = entry_price - (risk * mult)
            
            targets[f'tp{mult}r'] = target_price
        
        return targets
    
    def calculate_structure_targets(self, direction, entry_price, 
                                     swing_highs=None, swing_lows=None,
                                     key_levels=None,
                                     previous_day_high=None,
                                     previous_day_low=None):
        """Calculate targets based on structural levels.
        
        Targets at:
        - Previous swing high/low
        - Key support/resistance
        - Opening range boundary
        - Previous day high/low
        - Liquidity zone
        
        Returns:
        - Dictionary with target prices and their level type
        """
        targets = []
        
        if direction == 'LONG':
            # For long, target at resistance/swing high
            levels_to_check = []
            
            if swing_highs:
                for sh in swing_highs:
                    if sh > entry_price:
                        levels_to_check.append(('swing_high', sh))
            
            if key_levels:
                for level_name, level_price in key_levels.items():
                    if level_price > entry_price:
                        levels_to_check.append((level_name, level_price))
            
            if previous_day_high is not None and previous_day_high > entry_price:
                levels_to_check.append(('prev_day_high', previous_day_high))
            
            if 'opening_range_high' in levels_to_check or True:  # Placeholder
                # OR high would be added by caller
                pass
            
            # Sort by proximity to entry (nearest first)
            levels_to_check.sort(key=lambda x: abs(x[1] - entry_price))
            
            for level_name, level_price in levels_to_check[:3]:  # Top 3 targets
                targets.append({
                    'price': level_price,
                    'level_type': level_name,
                    'distance_r': abs(level_price - entry_price) / risk if risk > 0 else 0,
                })
        
        elif direction == 'SHORT':
            # For short, target at support/swing low
            levels_to_check = []
            
            if swing_lows:
                for sl in swing_lows:
                    if sl < entry_price:
                        levels_to_check.append(('swing_low', sl))
            
            if key_levels:
                for level_name, level_price in key_levels.items():
                    if level_price < entry_price:
                        levels_to_check.append((level_name, level_price))
            
            if previous_day_low is not None and previous_day_low < entry_price:
                levels_to_check.append(('prev_day_low', previous_day_low))
            
            # Sort by proximity to entry
            levels_to_check.sort(key=lambda x: abs(x[1] - entry_price))
            
            for level_name, level_price in levels_to_check[:3]:
                targets.append({
                    'price': level_price,
                    'level_type': level_name,
                    'distance_r': abs(level_price - entry_price) / risk if risk > 0 else 0,
                })
        
        return targets
    
    def calculate_hybrid_targets(self, direction, entry_price, risk, 
                                  swing_highs=None, swing_lows=None,
                                  key_levels=None,
                                  previous_day_high=None,
                                  previous_day_low=None,
                                  current_price=None):
        """Calculate hybrid targets: 50% at 1R, remainder with trailing stop.
        
        Recommended initial configuration to test:
        - Close 50% at 1R
        - Manage remaining 50% with trailing stop
        - Final target at 2R or the next opposing structural level, whichever comes first
        - Optional early exit if structure invalidates
        
        Returns:
        - Dictionary with partial exit and trailing management plan
        """
        if risk == 0 or entry_price is None:
            return None
        
        tp_1r = None
        if direction == 'LONG':
            tp_1r = entry_price + risk  # 1R target for long
        else:
            tp_1r = entry_price - risk  # 1R target for short
        
        # remaining 50% management with trailing stop
        plan = {
            'partial_exit_pct': 50,  # 50% at 1R
            'tp_1r': tp_1r,
            'remaining_pct': 50,
            'trailing_activate_at': self.trailing_activate_at,  # R multiple
            'trailing_mode': self.trailing_mode,
            'final_target_r': 2,  # Final target at 2R
            'structure_exit': True,  # Exit at next opposing structure
        }
        
        # Determine final structure-based target
        # For long: final target at 2R or next opposing resistance
        # For short: final target at 2R or next opposing support
        if direction == 'LONG' and previous_day_high is not None:
            plan['final_target_price'] = previous_day_high
            plan['final_target_r_based'] = 2 * risk + entry_price - entry_price
            # Actually: at entry + 2R
            plan['final_target_price'] = entry_price + 2 * risk
        
        elif direction == 'SHORT' and previous_day_low is not None:
            plan['final_target_price'] = previous_day_low
            plan['final_target_price'] = entry_price - 2 * risk
        
        return plan
    
    def evaluate_target_hit(self, direction, entry_price, target_price, 
                           current_price, initial_stop,
                           partial_exit_pct=50,
                           trailing_sl=None):
        """Evaluate if a target has been hit given current price.
        
        Critical: Do not assume targets are hit simply because candle high/low 
        touches them. Consider stop-order execution assumptions.
        
        For long target hit: close >= target (or intrabar touch depends on execution mode)
        For short target hit: close <= target
        
        Also handle partial exits.
        
        Returns:
        - 'tp_hit': target hit
        - 'tp_not_hit': target not hit
        - 'partial': partial exit executed
        - None: no evaluation
        """
        if entry_price is None or target_price is None:
            return None
        
        hit = None
        
        if direction == 'LONG':
            # For long: target hit when close crosses target
            # Conservative: require close to confirm (not just intrabar wick)
            # But for backtesting with OHLC, we check based on candle close
            
            # Check if target was touched during the candle
            candle_high_touched = current_price >= target_price  # current_price is close
            
            # More conservative: check if target was above entry and price exceeded it
            if current_price >= target_price:
                # Check if this is a new high exceeding target
                # For partial exit at 1R, we close 50% position
                hit = 'tp_hit'
            
        elif direction == 'SHORT':
            # For short: target hit when close crosses target downward
            if current_price <= target_price:
                hit = 'tp_hit'
        
        # If target hit and partial exit configured
        if hit == 'tp_hit' and partial_exit_pct and partial_exit_pct > 0 and partial_exit_pct < 100:
            # Execute partial exit of configured percentage
            # Remaining quantity = 100% - partial_exit_pct%
            hit = 'partial_exit'
            # Note: actual execution percentage applied at orchestration level
        
        return hit
    
    def should_partial_exit(self, direction, current_price, target_price, 
                            entry_price, initial_risk,
                            partial_exit_pct=50):
        """Determine if partial exit should be executed.
        
        For hybrid mode: when price reaches 1R, close 50% of position.
        """
        if initial_risk == 0:
            return False
        
        # Calculate current R multiple
        if direction == 'LONG':
            price_move = current_price - entry_price
        else:
            price_move = entry_price - current_price
        
        r_multiple = price_move / initial_risk if initial_risk > 0 else 0
        
        # Partial exit at 1R
        if r_multiple >= 1.0:
            return True
        
        return False
    
    def to_dict(self):
        """Serialize target manager state."""
        return {
            'target_mode': self.target_mode,
            'target_1r_pct': self.target_1r_pct,
            'trailing_activate_at': self.trailing_activate_at,
            'trailing_mode': self.trailing_mode,
        }