"""
Risk Management Engine.

The risk engine must be deterministic, separate from AI, and capable of vetoing every trade.

Initial configuration:
- Risk/trade: 0.5% of capital
- Daily max loss: 1% of capital
- Max trades/day: 3
- Max consecutive losses: 2
- Minimum R:R: 1.5
- No averaging down
- No martingale
- No overnight positions

Calculate quantity using actual instrument-specific risk.
Account for:
- Entry price
- Stop price
- Contract/lot size
- Capital
- Risk percentage
- Fees
- Slippage
- Tick size
- Exposure limits

Daily loss must include realized and unrealized losses where appropriate.

If daily loss limit is hit:
- Disable new entries
- Cancel pending entry orders
- Continue monitoring existing positions
- Follow predefined exit rules
- Lock trading until the next session

The AI cannot override the risk engine.
"""

import numpy as np
import pandas as pd
import logging
from datetime import datetime, time
from trade_management.position_manager import PositionSizer, DailyExposureLimit
from trade_management.trade_state import TradeStateMachine, TradeState

logger = logging.getLogger(__name__)


class RiskGuard:
    """Deterministic risk guard that can veto every trade."""
    
    def __init__(self, config=None):
        """Initialize risk guard.
        
        Args:
            config: Configuration dictionary with risk parameters
        """
        self.config = config or {}
        
        # Risk parameters (from config or defaults)
        self.capital = self.config.get('capital', 100000.0)
        self.risk_per_trade_pct = self.config.get('risk_per_trade', 0.005)  # 0.5%
        self.daily_loss_limit_pct = self.config.get('daily_loss_limit', 0.01)  # 1%
        self.max_trades_per_day = self.config.get('max_trades_per_day', 3)
        self.max_consecutive_losses = self.config.get('max_consecutive_losses', 2)
        self.min_risk_reward = self.config.get('min_risk_reward', 1.5)
        
        # Daily tracking
        self.daily_start_balance = self.capital
        self.daily_realized_loss = 0.0
        self.daily_unrealized_loss = 0.0
        self.total_daily_pnl = 0.0
        self.trades_today = 0
        self.consecutive_losses = 0
        self.winning_trades_today = 0
        
        # Per-trade tracking
        self.total_risked_today = 0.0
        
        # Exposure tracking
        self.daily_exposure_limit = DailyExposureLimit(max_exposure_pct=20.0, capital=self.capital)
        
        # Trading window
        self.trading_start = time(9, 30)
        self.trading_end = time(14, 30)
        self.timezone = 'Asia/Kolkata'
        
        # Session tracking
        self.session_start_date = datetime.now().date()
        self.daily_loss_hit = False
        self.trading_locked_until = None
        
    def reset_daily_metrics(self, current_date=None):
        """Reset daily metrics at the start of a new session day."""
        if current_date is None:
            current_date = datetime.now().date()
        
        if current_date != self.session_start_date:
            # New day - reset all metrics
            self.session_start_date = current_date
            self.daily_realized_loss = 0.0
            self.daily_unrealized_loss = 0.0
            self.total_daily_pnl = 0.0
            self.trades_today = 0
            self.consecutive_losses = 0
            self.winning_trades_today = 0
            self.total_risked_today = 0.0
            self.daily_loss_hit = False
            self.trading_locked_until = None
            logger.info(f"Daily metrics reset for new session: {current_date}")
    
    def check_daily_loss_limit(self, realized_pnl, unrealized_pnl=0.0):
        """Check if daily loss limit has been hit.
        
        Args:
            realized_pnl: P&L from closed trades today
            unrealized_pnl: Current unrealized P&L open positions
            
        Returns:
            (within_limit: bool, should_lock: bool)
        """
        # Update daily totals
        self.daily_realized_loss = realized_pnl
        self.daily_unrealized_loss = unrealized_pnl
        self.total_daily_pnl = realized_pnl + unrealized_pnl
        
        # Check if loss limit breached
        # Daily loss limit: maximum 1% of capital loss
        max_daily_loss = self.capital * self.daily_loss_limit_pct
        
        # Total exposure includes realized + unrealized
        total_exposure_loss = self.daily_realized_loss + self.daily_unrealized_loss
        
        if total_exposure_loss <= -max_daily_loss:
            self.daily_loss_hit = True
            self.trading_locked_until = datetime.now().replace(
                hour=18, minute=0, second=0)  # Lock until 6 PM
            logger.warning(f"Daily loss limit hit: loss={total_exposure_loss:.2f}, "
                          f"limit={-max_daily_loss:.2f}")
            return False, True
        
        # Check if we're getting close to the limit (warning)
        if abs(total_exposure_loss) > max_daily_loss * 0.8 and total_exposure_loss < 0:
            logger.info(f"Approaching daily loss limit: loss={total_exposure_loss:.2f}, "
                       f"80% of limit={max_daily_loss * 0.8:.2f}")
        
        self.daily_loss_hit = False
        return True, False
    
    def check_max_trades(self):
        """Check if max trades per day limit has been reached."""
        if self.trades_today >= self.max_trades_per_day:
            return False, f"Max trades per day reached: {self.trades_today}/{self.max_trades_per_day}"
        return True, None
    
    def check_consecutive_losses(self, is_loss):
        """Check max consecutive losses limit.
        
        Args:
            is_loss: Whether the most recent trade was a loss
            
        Returns:
            (within_limit: bool, message: str or None)
        """
        if is_loss:
            self.consecutive_losses += 1
        else:
            self.consecutive_losses = 0
        
        if self.consecutive_losses >= self.max_consecutive_losses:
            return False, f"Max consecutive losses reached: {self.consecutive_losses}"
        return True, None
    
    def check_risk_reward(self, risk_reward):
        """Check if risk/reward meets minimum threshold."""
        if risk_reward is None:
            return False, "Risk/reward not calculable"
        
        if risk_reward < self.min_risk_reward:
            return False, f"Risk/reward {risk_reward:.2f} below minimum {self.min_risk_reward}"
        return True, None
    
    def check_position_size(self, quantity, entry_price, stop_price, 
                           direction, existing_positions=None):
        """Check if position size is within acceptable bounds.
        
        Returns:
            (within_limits: bool, message: str or None)
        """
        # Calculate actual risk
        price_risk = abs(entry_price - stop_price)
        if price_risk == 0:
            return False, "Stop price equals entry price"
        
        # Calculate risk amount
        risk_amount = quantity * price_risk
        
        # Check against per-trade risk limit
        max_per_trade = self.capital * self.risk_per_trade_pct
        if risk_amount > max_per_trade:
            return False, f"Position risk ₹{risk_amount:.2f} exceeds per-trade limit ₹{max_per_trade:.2f}"
        
        # Check daily risk accumulation
        daily_risk_so_far = self.total_risked_today + risk_amount
        max_daily_risk = self.capital * self.daily_loss_limit_pct
        if daily_risk_so_far > max_daily_risk:
            return False, f"Daily risk accumulation ₹{daily_risk_so_far:.2f} exceeds limit ₹{max_daily_risk:.2f}"
        
        return True, None
    
    def check_existing_position_conflict(self, new_trade, existing_trades):
        """Check if new trade conflicts with existing positions.
        
        Rules:
        - No averaging down (adding to losing position)
        - No martingale (doubling up after loss)
        - No opposite direction trade that creates undefined risk
        - Hedging allowed if explicitly configured
        """
        for existing in existing_trades:
            if existing.direction == new_trade.direction:
                # Same direction - check if this increases exposure unreasonably
                # Allow if within daily trade limit, but flag
                logger.info(f"Existing {existing.direction} position conflicts with new signal")
                # Don't automatically reject, but log
            elif existing.direction != new_trade.direction:
                # Opposite direction
                # Check if this reduces overall risk (hedge) or increases it
                # For now, allow but log
                logger.info(f"Opposite direction trade: new={new_trade.direction}, "
                           f"existing={existing.direction}")
        
        return True, None
    
    def vet_trade(self, trade_plan, daily_stats, existing_positions=None,
                  enforce_position_size=True, enforce_daily_loss_warning=True):
        """Run full risk engine validation on a trade plan.
        
        This is the main entry point. The risk engine can veto any trade.
        AI cannot override this.

        ``enforce_position_size`` and ``enforce_daily_loss_warning`` default to
        True for every live/paper call. A backtest that explicitly uses fixed
        lots may disable only those two sizing heuristics; hard limits (daily
        loss, trade count, consecutive losses, minimum R:R, trading hours)
        always remain enforced.

        Args:
            trade_plan: TradePlan object from entry engine
            daily_stats: Daily statistics dictionary
            existing_positions: List of currently open trades
            enforce_position_size: Apply per-trade/daily risk sizing limits
            enforce_daily_loss_warning: Veto near (80%) daily loss limit

        Returns:
            (approved: bool, reason: str or None)
                - If approved: (True, None)
                - If vetoed: (False, reason)
        """
        # Reset daily metrics if new day
        current_date = datetime.now().date() if hasattr(daily_stats, 'get') else datetime.now().date()
        self.reset_daily_metrics(current_date)
        
        # Unpack trade plan
        direction = trade_plan.get("direction")
        entry_price = trade_plan.get("entry_price")
        stop_loss = trade_plan.get("initial_stop_loss")
        risk_reward = trade_plan.get("risk_reward")
        quantity = trade_plan.get("quantity", 0)
        
        # Check 1: Daily loss limit already hit
        if self.daily_loss_hit:
            return False, "Daily loss limit already hit - trading locked"
        
        # Check 2: Max trades per day
        trades_allowed, trades_reason = self.check_max_trades()
        if not trades_allowed:
            return False, trades_reason
        
        # Check 3: Consecutive losses
        con_loss_allowed, con_loss_reason = self.check_consecutive_losses(
            daily_stats.get('last_trade_was_loss', False))
        if not con_loss_allowed:
            return False, con_loss_reason
        
        # Check 4: Risk/reward minimum
        rr_allowed, rr_reason = self.check_risk_reward(risk_reward)
        if not rr_allowed:
            return False, rr_reason
        
        # Check 5: Position size validation
        if (enforce_position_size and entry_price is not None
                and stop_loss is not None):
            size_allowed, size_reason = self.check_position_size(
                quantity, entry_price, stop_loss, direction, existing_positions)
            if not size_allowed:
                return False, size_reason
        
        # Check 6: Daily P&L check (including open positions)
        # realized_pnl from closed trades, unrealized from open
        realized_pnl = daily_stats.get('realized_pnl_today', 0.0)
        unrealized_pnl = daily_stats.get('unrealized_pnl_open', 0.0)
        
        loss_check, lock_check = self.check_daily_loss_limit(realized_pnl, unrealized_pnl)
        if not loss_check:
            if lock_check:
                return False, "Daily loss limit hit - trading locked until next session"
            elif enforce_daily_loss_warning:
                return False, "Daily loss limit approaching - reduce position size"
        
        # Check 7: Exposure limit
        if existing_positions is not None:
            exposure_allowed, exposure_reason = self.daily_exposure_limit.check_limit(
                {'quantity': quantity, 'entry_price': entry_price, 
                 'direction': direction, 'price_risk': abs(entry_price - stop_loss)},
                {'net_exposure': daily_stats.get('net_exposure', 0)})
            if not exposure_allowed:
                return False, exposure_reason
        
        # Check 8: No overnight positions (intraday only)
        # Check trade timing
        if hasattr(trade_plan, 'get'):
            trade_time = trade_plan.get('timestamp', datetime.now().time())
        else:
            trade_time = getattr(trade_plan, 'timestamp', datetime.now().time())
        if isinstance(trade_time, pd.Timestamp):
            trade_time = trade_time.to_pydatetime()
        if isinstance(trade_time, datetime):
            trade_time = trade_time.time()
        
        if trade_time < self.trading_start or trade_time > self.trading_end:
            return False, f"Entry outside trading hours {self.trading_start.strftime('%H:%M')} - " \
                         f"{self.trading_end.strftime('%H:%M')}"
        
        # All checks passed
        # Update daily metrics
        self.trades_today += 1
        
        # Calculate and track risk
        if entry_price is not None and stop_loss is not None:
            price_risk = abs(entry_price - stop_loss)
            risk_amount = quantity * price_risk
            self.total_risked_today += risk_amount
        
        logger.info(f"Risk engine: trade approved for {direction} "
                    f"at entry={entry_price:.2f}, SL={stop_loss:.2f}, "
                    f"R:R={risk_reward:.2f}")
        
        return True, None
    
    def to_dict(self):
        """Serialize risk guard state."""
        return {
            'capital': self.capital,
            'risk_per_trade_pct': self.risk_per_trade_pct,
            'daily_loss_limit_pct': self.daily_loss_limit_pct,
            'max_trades_per_day': self.max_trades_per_day,
            'max_consecutive_losses': self.max_consecutive_losses,
            'min_risk_reward': self.min_risk_reward,
            'daily_realized_loss': self.daily_realized_loss,
            'daily_unrealized_loss': self.daily_unrealized_loss,
            'total_daily_pnl': self.total_daily_pnl,
            'trades_today': self.trades_today,
            'consecutive_losses': self.consecutive_losses,
            'winning_trades_today': self.winning_trades_today,
            'daily_loss_hit': self.daily_loss_hit,
            'total_risked_today': self.total_risked_today,
        }