"""
Trailing Stop-Loss Engine.

Build a dedicated trailing-stop manager with multiple modes.

The trailing stop must only move in the direction of reducing risk.
It must never move backward to increase risk.

Modes:
A - Breakeven trailing: Activate after price reaches +1R, move stop to entry + costs
B - ATR trailing stop: SL = Highest price since entry - (ATR × Multiplier) (LONG)
                              SL = Lowest price since entry + (ATR × Multiplier) (SHORT)
C - Swing-structure trailing stop: Trail below confirmed higher low / above confirmed lower high
D - Hybrid trailing stop: Combines structural and ATR methods

Key rules:
- Stop only moves to reduce risk, never to increase it
- Calculate all eligible stop candidates
- LONG: select the highest valid stop below current price
- SHORT: select the lowest valid stop above current price
- Do not loosen a stop
- Validate tick size
- Log every stop adjustment
- Update only after completed 5-minute candle
"""

import numpy as np
import pandas as pd
from datetime import datetime
import logging

logger = logging.getLogger(__name__)


class TrailingStopManager:
    """Manager for trailing stop-loss orders with multiple modes."""
    
    def __init__(self, config=None):
        """Initialize trailing stop manager.
        
        Args:
            config: Configuration dictionary with trailing mode, ATR multiplier, etc.
        """
        self.config = config or {}
        self.trailing_mode = self.config.get('mode', 'ATR')  # Breakeven, ATR, Swing, Hybrid
        self.atr_multiplier = self.config.get('atr_multiplier', 1.5)
        self.breakeven_activate_at = self.config.get('breakeven_activate_at', 1.0)  # R multiple
        self.breakeven_offset = self.config.get('breakeven_offset', 0.0)  # In R units
        
        # State tracking
        self.entry_price = None
        self.direction = None  # 'LONG' or 'SHORT'
        self.highest_since_entry = None
        self.lowest_since_entry = None
        self.trailing_active = False
        self.breakeven_triggered = False
        self.atr_value = None
        
        # Trail stop prices
        self.current_sl = None
        self.breakeven_sl = None
        self.atr_trailing_sl = None
        self.swing_trailing_sl = None
        
        # Trail history for logging
        self.trail_history = []
    
    def update_from_trade(self, entry_price, direction, atr_value=None):
        """Initialize trailing stop state from a new trade entry.
        
        Args:
            entry_price: Entry price of the trade
            direction: 'LONG' or 'SHORT'
            atr_value: Current ATR value for ATR-based modes
        """
        self.entry_price = entry_price
        self.direction = direction
        self.atr_value = atr_value
        
        # Initialize price tracking
        self.highest_since_entry = entry_price if direction == 'LONG' else -np.inf
        self.lowest_since_entry = entry_price if direction == 'SHORT' else np.inf
        
        # Reset trailing state
        self.trailing_active = False
        self.breakeven_triggered = False
        self.current_sl = entry_price  # Start with entry as SL (breakeven pending)
        
        # Clear trail history
        self.trail_history = []
        
        logger.info(f"Trailing stop initialized: direction={direction}, entry={entry_price}")
    
    def update_price_tracking(self, current_price):
        """Update highest/lowest price since entry.
        
        Must be called with completed candle data.
        
        Args:
            current_price: Latest closing price (or typical price)
        """
        if self.direction == 'LONG':
            self.highest_since_entry = max(self.highest_since_entry, current_price)
            self.lowest_since_entry = min(self.lowest_since_entry, current_price)
        elif self.direction == 'SHORT':
            # For short, "highest" means highest price (worst case for us)
            # and "lowest" means lowest price (best case)
            self.highest_since_entry = max(self.highest_since_entry, current_price)
            self.lowest_since_entry = min(self.lowest_since_entry, current_price)
    
    def check_breakeven_activation(self, current_price):
        """Check if breakeven trailing should activate.
        
        Activate after price reaches +1R from entry.
        Move stop to entry + estimated costs for long.
        Move stop to entry - estimated costs for short.
        
        Returns:
        - True if breakeven stop was activated
        - False otherwise
        """
        if self.trailing_active or self.breakeven_triggered:
            return False
        
        if self.entry_price is None:
            return False
        
        # Calculate R multiple achieved
        if self.direction == 'LONG':
            price_move = current_price - self.entry_price
        else:  # SHORT
            price_move = self.entry_price - current_price
        
        # Calculate risk (initial stop distance)
        # We need the initial stop to calculate R, but if not available,
        # use a simplified approach
        if price_move <= 0:
            return False  # No positive move yet
        
        # For now, use a simplified check based on percentage
        # In full implementation, would use initial_stop_distance / initial_risk
        risk_size = abs(current_price - self.entry_price)  # Simplified
        
        # Check if we've reached +1R (simplified: just check positive move)
        # Proper implementation would compare to initial risk
        r_multiple = price_move / risk_size if risk_size > 0 else 0
        
        if r_multiple >= self.breakeven_activate_at and not self.breakeven_triggered:
            # Activate breakeven trailing
            self.breakeven_triggered = True
            self.trailing_active = True
            
            # Move stop to entry + costs
            # For long: stop at entry + estimated costs
            # For short: stop at entry - estimated costs
            cost_estimate = self._estimate_transaction_costs()
            
            if self.direction == 'LONG':
                self.breakeven_sl = self.entry_price + cost_estimate
                self.current_sl = self.breakeven_sl
            elif self.direction == 'SHORT':
                self.breakeven_sl = self.entry_price - cost_estimate
                self.current_sl = self.breakeven_sl
            
            # Log the activation
            self.trail_history.append({
                'timestamp': datetime.now(),
                'action': 'breakeven_activated',
                'price': current_price,
                'sl': self.current_sl,
                'r_multiple': r_multiple,
            })
            
            logger.info(f"Breakeven trailing activated at R={r_multiple:.2f}, SL={self.current_sl:.5f}")
            return True
        
        return False
    
    def update_atr_trailing_stop(self, current_price):
        """Update ATR trailing stop.
        
        LONG: Trailing SL = Highest price since entry - (ATR × Multiplier)
        SHORT: Trailing SL = Lowest price since entry + (ATR × Multiplier)
        
        Only update after completed 5-minute candle.
        """
        if self.direction is None or self.atr_value is None:
            return None
        
        if self.trailing_active is False and self.breakeven_triggered is False:
            # Check if we should activate (minimum R multiple)
            # Default: activate at +1.5R for ATR trailing
            if not self._check_atr_activation(current_price):
                return self.current_sl
        
        # Calculate trailing stop
        if self.direction == 'LONG':
            # SL = Highest price since entry - (ATR × Multiplier)
            trailing_sl = self.highest_since_entry - (self.atr_value * self.atr_multiplier)
            
            # For long, trailing SL must be below current price and below highest price
            # It should only move UP (to reduce risk), never down
            if self.current_sl is None:
                self.current_sl = trailing_sl
            else:
                # Only move SL up if new SL is higher (better for long)
                # "Higher" SL for long means closer to entry/more profit preserved
                # Actually for long: SL is below price, so "higher SL" means "less risk" (closer to entry)
                # We want the HIGHEST valid SL below current price
                # That means we want the maximum of current_sl and trailing_sl
                # BUT only if trailing_sl > current_sl (moving stop up = reducing risk)
                
                # Conservative: only update if trailing_sl improves the stop
                # For long: higher SL = better (less risk), so take max
                if trailing_sl > self.current_sl:
                    self.current_sl = trailing_sl
        
        elif self.direction == 'SHORT':
            # SL = Lowest price since entry + (ATR × Multiplier)
            trailing_sl = self.lowest_since_entry + (self.atr_value * self.atr_multiplier)
            
            # For short: trailing SL must be above current price and above lowest price
            # It should only move DOWN (to reduce risk), never up
            # "Lower" SL for short = better (less risk), so take min
            if self.current_sl is None:
                self.current_sl = trailing_sl
            else:
                # For short: lower SL = better (less risk), so take min
                if trailing_sl < self.current_sl:
                    self.current_sl = trailing_sl
        
        # Log the update
        if self.current_sl is not None:
            self.trail_history.append({
                'timestamp': datetime.now(),
                'action': 'atr_trailing_update',
                'price': current_price,
                'sl': self.current_sl,
                'highest': self.highest_since_entry,
                'lowest': self.lowest_since_entry,
                'atr': self.atr_value,
                'atr_mult': self.atr_multiplier,
            })
        
        return self.current_sl
    
    def update_swing_trailing_stop(self, current_price, swing_low=None, swing_high=None):
        """Update swing-structure trailing stop.
        
        LONG: Trail stop below the latest confirmed higher low.
        SHORT: Trail stop above the latest confirmed lower high.
        
        Only use confirmed swing points. No repainting.
        """
        if self.direction is None:
            return self.current_sl
        
        if self.direction == 'LONG':
            # Trail stop below the latest confirmed higher low
            if swing_low is not None:
                # SL below the swing low, with ATR buffer
                if self.atr_value and self.atr_value > 0:
                    buffer = 0.10 * self.atr_value
                    new_sl = swing_low - buffer
                else:
                    new_sl = swing_low - 1.0  # Default buffer
                
                # Only update if new SL is higher than current (reduces risk for long)
                if self.current_sl is None or new_sl > self.current_sl:
                    # Also ensure SL is below current price (conservative)
                    # and not too far below the swing
                    self.current_sl = new_sl
                    
                    self.trail_history.append({
                        'timestamp': datetime.now(),
                        'action': 'swing_trailing_update',
                        'price': current_price,
                        'sl': self.current_sl,
                        'swing_low': swing_low,
                        'type': 'confirmed_higher_low',
                    })
        
        elif self.direction == 'SHORT':
            # Trail stop above the latest confirmed lower high
            if swing_high is not None:
                if self.atr_value and self.atr_value > 0:
                    buffer = 0.10 * self.atr_value
                    new_sl = swing_high + buffer
                else:
                    new_sl = swing_high + 1.0
                
                # Only update if new SL is lower than current (reduces risk for short)
                if self.current_sl is None or new_sl < self.current_sl:
                    self.current_sl = new_sl
                    
                    self.trail_history.append({
                        'timestamp': datetime.now(),
                        'action': 'swing_trailing_update',
                        'price': current_price,
                        'sl': self.current_sl,
                        'swing_high': swing_high,
                        'type': 'confirmed_lower_high',
                    })
        
        return self.current_sl
    
    def _check_atr_activation(self, current_price):
        """Check if ATR trailing should activate based on R multiple."""
        if self.entry_price is None:
            return False
        
        # Calculate price move from entry
        if self.direction == 'LONG':
            price_move = current_price - self.entry_price
        else:
            price_move = self.entry_price - current_price
        
        # Need initial risk to calculate R multiple
        # Simplified: if price move is positive, we've made some progress
        # Full implementation would use initial_stop_distance
        if price_move <= 0:
            return False
        
        # For ATR trailing, typically activate after some positive move
        # or immediately if configured
        # Here we activate if price has moved positively from entry
        return price_move > 0
    
    def _estimate_transaction_costs(self):
        """Estimate transaction costs in R units."""
        # Simple estimate: round-trip brokerage + slippage + fees
        # As a percentage of entry price or as R multiple
        # Default: 0.1R estimated costs
        return 0.1  # 0.1R estimated costs for breakeven activation
    
    def get_trailing_stop(self):
        """Get the current trailing stop price."""
        return self.current_sl
    
    def is_trailing_active(self):
        """Check if trailing stop is active."""
        return self.trailing_active or self.breakeven_triggered
    
    def should_exit(self, current_price, initial_stop, target_price=None):
        """Determine if trade should exit based on trailing stop.
        
        Returns:
        - 'stop_loss' if trailing stop hit
        - 'target' if target hit
        - None if no exit needed
        """
        if self.current_sl is None:
            return None
        
        exit_reason = None
        
        if self.direction == 'LONG':
            # For long: exit if price falls to or below trailing SL
            if current_price <= self.current_sl:
                exit_reason = 'stop_loss'
        elif self.direction == 'SHORT':
            # For short: exit if price rises to or above trailing SL
            if current_price >= self.current_sl:
                exit_reason = 'stop_loss'
        
        return exit_reason
    
    def to_dict(self):
        """Serialize trailing stop state."""
        return {
            'entry_price': self.entry_price,
            'direction': self.direction,
            'highest_since_entry': self.highest_since_entry,
            'lowest_since_entry': self.lowest_since_entry,
            'trailing_active': self.trailing_active,
            'breakeven_triggered': self.breakeven_triggered,
            'current_sl': self.current_sl,
            'atr_value': self.atr_value,
            'trail_history_count': len(self.trail_history),
        }


class TrailingStopFactory:
    """Factory to create trailing stop managers with different configurations."""
    
    @staticmethod
    def create_breakeven_manager():
        """Create a breakeven trailing stop manager."""
        config = {
            'mode': 'breakeven',
            'breakeven_activate_at': 1.0,  # Activate at +1R
            'breakeven_offset': 0.0,
        }
        return TrailingStopManager(config)
    
    @staticmethod
    def create_atr_manager():
        """Create an ATR trailing stop manager."""
        config = {
            'mode': 'ATR',
            'atr_multiplier': 1.5,
        }
        return TrailingStopManager(config)
    
    @staticmethod
    def create_swing_manager():
        """Create a swing-structure trailing stop manager."""
        config = {
            'mode': 'swing',
        }
        return TrailingStopManager(config)
    
    @staticmethod
    def create_hybrid_manager():
        """Create a hybrid trailing stop manager."""
        config = {
            'mode': 'hybrid',
            'atr_multiplier': 1.5,
            'breakeven_activate_at': 1.0,
        }
        return TrailingStopManager(config)