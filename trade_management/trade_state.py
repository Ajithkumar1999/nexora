"""
Trade State Machine.

Implement a deterministic trade state machine with the following states:

States:
- FLAT: No position open
- ENTRY_PENDING: Order pending entry
- OPEN: Position open
- PARTIAL_EXIT: Partial position exited
- BREAKEVEN: Stop moved to breakeven
- TRAILING: Trailing stop active
- EXIT_PENDING: Exit order pending
- CLOSED: Trade completely closed
- REJECTED: Trade rejected

State transitions must be deterministic and logged.
"""

import numpy as np
import pandas as pd
from datetime import datetime
import logging
from enum import Enum, auto

logger = logging.getLogger(__name__)


class TradeState(Enum):
    """Trade state enumeration."""
    FLAT = auto()
    ENTRY_PENDING = auto()
    OPEN = auto()
    PARTIAL_EXIT = auto()
    BREAKEVEN = auto()
    TRAILING = auto()
    EXIT_PENDING = auto()
    CLOSED = auto()
    REJECTED = auto()


class Trade:
    """Trade state machine with deterministic transitions."""
    
    def __init__(self, trade_id, entry_price, quantity, direction, 
                 initial_stop, config=None):
        """Initialize trade state machine.
        
        Args:
            trade_id: Unique identifier for this trade
            entry_price: Entry fill price
            quantity: Position quantity
            direction: 'LONG' or 'SHORT'
            initial_stop: Initial stop-loss price
            config: Configuration dictionary
        """
        self.trade_id = trade_id
        self.direction = direction
        self.config = config or {}
        
        # Core trade data
        self.entry_price = entry_price
        self.quantity = quantity
        self.initial_stop = initial_stop
        self.current_stop = initial_stop  # Current trailing stop
        
        # State management
        self.state = TradeState.FLAT
        self.entry_bar_time = datetime.now()
        
        # P&L tracking
        self.initial_risk = abs(entry_price - initial_stop)
        self.current_r = 0.0  # Current R multiple
        self.highest_price_since_entry = entry_price
        self.lowest_price_since_entry = entry_price
        
        # Realized and unrealized P&L
        self.realized_pnl = 0.0
        self.unrealized_pnl = 0.0
        
        # Fees and slippage
        self.fees = 0.0
        self.slippage = 0.0
        
        # Exit tracking
        self.exit_price = None
        self.exit_bar_time = None
        self.exit_reason = None
        self.exit_state = None  # The state we were in when exiting
        
        # Trade modifications
        self.stop_modifications = 0
        self.partial_exit_pct = 0
        
        # Trail activation
        self.breakeven_triggered = False
        self.trailing_active = False
        
        logger.info(f"Trade initialized: ID={trade_id}, direction={direction}, "
                    f"state={self.state.name}, quantity={quantity}")
    
    def transition_to(self, new_state, reason=None, price=None, bar_time=None):
        """Transition to a new state deterministically.
        
        Args:
            new_state: Target TradeState
            reason: Description of why transition occurred
            price: Price at which transition occurred (if applicable)
            bar_time: Bar timestamp (if applicable)
        """
        old_state = self.state
        
        # Determine valid transitions
        valid_transitions = {
            TradeState.FLAT: [TradeState.ENTRY_PENDING, TradeState.REJECTED],
            TradeState.ENTRY_PENDING: [TradeState.OPEN, TradeState.REJECTED],
            TradeState.OPEN: [TradeState.PARTIAL_EXIT, TradeState.BREAKEVEN, 
                              TradeState.TRAILING, TradeState.EXIT_PENDING, 
                              TradeState.CLOSED, TradeState.REJECTED],
            TradeState.PARTIAL_EXIT: [TradeState.TRAILING, TradeState.EXIT_PENDING,
                                      TradeState.CLOSED],
            TradeState.BREAKEVEN: [TradeState.TRAILING, TradeState.EXIT_PENDING,
                                   TradeState.CLOSED],
            TradeState.TRAILING: [TradeState.EXIT_PENDING, TradeState.CLOSED],
            TradeState.EXIT_PENDING: [TradeState.CLOSED],
            TradeState.CLOSED: [],  # Absorbing state
            TradeState.REJECTED: [],  # Absorbing state
        }
        
        # Check if transition is valid
        allowed = new_state in valid_transitions.get(old_state, [])
        
        if not allowed:
            logger.warning(f"Invalid state transition: {old_state.name} -> {new_state.name}. "
                          f"Allowed: {[s.name for s in valid_transitions.get(old_state, [])]}")
            return False
        
        self.state = new_state
        
        # Log the transition
        logger.info(f"Trade {self.trade_id}: State transition {old_state.name} -> {new_state.name}"
                    f"{f' - Reason: {reason}' if reason else ''}"
                    f"{f' - Price: {price:.5f}' if price else ''}")
        
        # Handle state-specific logic
        self._handle_state_transition(old_state, new_state, price, bar_time)
        
        return True
    
    def _handle_state_transition(self, old_state, new_state, price, bar_time):
        """Handle logic specific to each state transition."""
        if new_state == TradeState.OPEN:
            # Trade just entered
            self.entry_price = price if price else self.entry_price
            self.entry_bar_time = bar_time if bar_time else datetime.now()
            self.highest_price_since_entry = self.entry_price
            self.lowest_price_since_entry = self.entry_price
            self.current_stop = self.initial_stop
            self.breakeven_triggered = False
            self.trailing_active = False
            
        elif new_state == TradeState.PARTIAL_EXIT:
            # Partial exit executed
            self.partial_exit_pct = price if isinstance(price, (int, float)) else 50
            # Reduce quantity by partial exit percentage
            # (Quantity management handled at orchestration level)
            
        elif new_state == TradeState.BREAKEVEN:
            # Stop moved to breakeven
            self.breakeven_triggered = True
            self.current_stop = self.entry_price  # SL at entry
            # May have small offset for costs
            
        elif new_state == TradeState.TRAILING:
            # Trailing stop now active
            self.trailing_active = True
            
        elif new_state == TradeState.EXIT_PENDING:
            # Exit order being processed
            self.exit_price = price
            self.exit_bar_time = bar_time
            
        elif new_state == TradeState.CLOSED:
            # Trade fully closed
            self.realized_pnl = self._calculate_realized_pnl(price)
            self.exit_price = price
            self.exit_bar_time = bar_time
            self.state = TradeState.CLOSED  # Ensure we stay in CLOSED
            
        elif new_state == TradeState.REJECTED:
            # Trade rejected before entry
            self.realized_pnl = 0.0
            self.exit_reason = reason
            
        elif new_state == TradeState.FLAT:
            # Return to flat (should not normally happen from other states
            # except after full close)
            pass
    
    def _calculate_realized_pnl(self, exit_price):
        """Calculate realized P&L for closed trade."""
        if self.exit_price is None:
            return 0.0
        
        if self.direction == 'LONG':
            pnl = (exit_price - self.entry_price) * self.quantity
        else:  # SHORT
            pnl = (self.entry_price - exit_price) * self.quantity
        
        # Deduct fees and slippage
        pnl -= self.fees
        pnl -= self.slippage
        
        # Convert to R multiple
        if self.initial_risk > 0:
            pnl_r = pnl / self.initial_risk
        else:
            pnl_r = 0.0
        
        return pnl
    
    def update_price(self, price):
        """Update highest/lowest price tracking (for trailing stop)."""
        if self.direction == 'LONG':
            self.highest_price_since_entry = max(self.highest_price_since_entry, price)
            self.lowest_price_since_entry = min(self.lowest_price_since_entry, price)
        elif self.direction == 'SHORT':
            # For short: highest = worst price, lowest = best price
            self.highest_price_since_entry = max(self.highest_price_since_entry, price)
            self.lowest_price_since_entry = min(self.lowest_price_since_entry, price)
    
    def should_trailing_update(self, current_price):
        """Check if trailing stop should be updated based on price movement.
        
        For breakeven and trailing logic.
        Returns:
        - 'breakeven': if should move to breakeven
        - 'trailing': if should update trailing SL
        - None: no update needed
        """
        if self.state != TradeState.OPEN and self.state != TradeState.TRAILING:
            return None
        
        if self.breakeven_triggered:
            return 'trailing'  # Breakeven already done, now just trailing
        
        # Check if price has moved enough to consider breakeven
        # This is handled in the trailing manager
        return None
    
    def to_dict(self):
        """Serialize trade state for storage/DB."""
        return {
            'trade_id': self.trade_id,
            'direction': self.direction,
            'state': self.state.name,
            'entry_price': self.entry_price,
            'quantity': self.quantity,
            'initial_stop': self.initial_stop,
            'current_stop': self.current_stop,
            'highest_price_since_entry': self.highest_price_since_entry,
            'lowest_price_since_entry': self.lowest_price_since_entry,
            'current_r': self.current_r,
            'realized_pnl': self.realized_pnl,
            'unrealized_pnl': self.unrealized_pnl,
            'fees': self.fees,
            'slippage': self.slippage,
            'exit_price': self.exit_price,
            'exit_reason': self.exit_reason,
            'exit_state': self.exit_state.name if self.exit_state else None,
            'fees': self.fees,
            'slippage': self.slippage,
            'partial_exit_pct': self.partial_exit_pct,
            'breakeven_triggered': self.breakeven_triggered,
            'trailing_active': self.trailing_active,
            'stop_modifications': self.stop_modifications,
        }


class TradeStateMachine:
    """Orchestrates trade state transitions and manages the lifecycle."""
    
    def __init__(self, config=None):
        self.config = config or {}
        self.trades = {}  # trade_id -> Trade
        self.next_trade_id = 1
    
    def open_trade(self, entry_price, quantity, direction, initial_stop, 
                   config=None):
        """Open a new trade and return the Trade object."""
        trade_id = f"trade_{self.next_trade_id}"
        self.next_trade_id += 1
        
        trade = Trade(trade_id, entry_price, quantity, direction, initial_stop, config)
        trade.transition_to(TradeState.OPEN)
        
        self.trades[trade_id] = trade
        logger.info(f"Trade {trade_id} opened: {direction} {quantity} units at {entry_price:.2f}")
        
        return trade
    
    def close_trade(self, trade_id, exit_price, exit_reason=None, bar_time=None):
        """Close an existing trade."""
        trade = self.trades.get(trade_id)
        if trade is None:
            logger.error(f"Trade {trade_id} not found")
            return None
        
        # Don't allow closing already closed/rejected trades
        if trade.state in [TradeState.CLOSED, TradeState.REJECTED]:
            logger.warning(f"Cannot close trade {trade_id}: already in {trade.state.name} state")
            return trade
        
        # Transition to exit pending first, then closed
        trade.transition_to(TradeState.EXIT_PENDING, reason=exit_reason, price=exit_price, bar_time=bar_time)
        trade.transition_to(TradeState.CLOSED, reason=exit_reason, price=exit_price, bar_time=bar_time)
        
        logger.info(f"Trade {trade_id} closed: P&L={trade.realized_pnl:.2f}, "
                    f"exit_reason={exit_reason}")
        
        return trade
    
    def reject_trade(self, trade_id, reason="Setup criteria not met"):
        """Reject a trade (e.g., before entry or during ENTRY_PENDING)."""
        trade = self.trades.get(trade_id)
        if trade is None:
            logger.error(f"Trade {trade_id} not found")
            return None
        
        trade.transition_to(TradeState.REJECTED, reason=reason)
        logger.info(f"Trade {trade_id} rejected: {reason}")
        
        return trade
    
    def get_trade(self, trade_id):
        """Get a trade by ID."""
        return self.trades.get(trade_id)
    
    def get_open_trades(self):
        """Get all open/active trades."""
        return {tid: t for tid, t in self.trades.items() 
                if t.state in [TradeState.OPEN, TradeState.PARTIAL_EXIT, 
                               TradeState.TRAILING, TradeState.BREAKEVEN,
                               TradeState.EXIT_PENDING]}
    
    def get_state_summary(self):
        """Get summary of all trades by state."""
        summary = {state.name: 0 for state in TradeState}
        for trade in self.trades.values():
            summary[trade.state.name] = summary.get(trade.state.name, 0) + 1
        return summary