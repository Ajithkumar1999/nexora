"""
AI Risk Agent - Agent 5.

Validates:
- Quantity
- SL
- Risk/reward
- Daily limits
- Max trades
- Cooldown
- Exposure

It can reject any trade. The deterministic risk engine always has final approval.
"""

import numpy as np
import pandas as pd
import logging

logger = logging.getLogger(__name__)


class RiskAgent:
    """Agent 5: Risk Validation Agent.
    
    Validates trade parameters against risk management rules.
    Can reject any trade, but cannot override the deterministic risk engine.
    """
    
    def __init__(self, risk_config=None, capital=None):
        self.risk_config = risk_config or {}
        self.capital = capital or 100000.0
        
        # Risk parameters
        self.risk_per_trade_pct = self.risk_config.get('risk_per_trade', 0.005)
        self.daily_loss_limit_pct = self.risk_config.get('daily_loss_limit', 0.01)
        self.max_trades_per_day = self.risk_config.get('max_trades_per_day', 3)
        self.max_consecutive_losses = self.risk_config.get('max_consecutive_losses', 2)
        self.min_risk_reward = self.risk_config.get('min_risk_reward', 1.5)
    
    def validate(self, trade_plan, daily_stats):
        """Validate trade plan against all risk rules.
        
        Args:
            trade_plan: Dict with trade parameters
            daily_stats: Dict with daily trading statistics
            
        Returns:
            Dict with 'approved': bool and 'reasons': list
        """
        reasons = []
        approved = True
        
        direction = trade_plan.get('direction', 'LONG')
        entry_price = trade_plan.get('entry_price')
        stop_loss = trade_plan.get('initial_stop_loss')
        risk_reward = trade_plan.get('risk_reward')
        quantity = trade_plan.get('quantity', 0)
        
        # 1. Minimum risk/reward check
        if risk_reward is not None and risk_reward < self.min_risk_reward:
            approved = False
            reasons.append(f"R:R {risk_reward:.2f} below minimum {self.min_risk_reward}")
        
        # 2. Entry price and stop validation
        if entry_price is None or stop_loss is None:
            approved = False
            reasons.append("Entry price or stop-loss not defined")
        
        # 3. Stop-loss distance checks
        if entry_price is not None and stop_loss is not None:
            sl_distance = abs(entry_price - stop_loss)
            
            # Minimum stop distance
            min_dist = self.capital * self.risk_per_trade_pct * 0.01  # Simplified
            # Actually, we check in terms of ATR or price distance
            if sl_distance < 1.0:  # Too close
                if not approved:
                    reasons.append("Stop-loss too close to entry")
                else:
                    approved = False
                    reasons.append("Stop-loss too close to entry")
            
            # Maximum stop distance (as % of capital risk)
            max_risk = self.capital * self.risk_per_trade_pct
            # If stop distance implies risk > per-trade limit
            implied_risk = sl_distance * (quantity / 25)  # Rough: assuming 25 lot size
            if implied_risk > max_risk:
                if not approved:
                    reasons.append(f"Position risk ₹{implied_risk:.2f} exceeds per-trade limit ₹{max_risk:.2f}")
                else:
                    approved = False
                    reasons.append(f"Position risk ₹{implied_risk:.2f} exceeds per-trade limit ₹{max_risk:.2f}")
        
        # 4. Daily trade limit
        total_trades_today = daily_stats.get('total_trades_today', 0) if daily_stats else 0
        if total_trades_today >= self.max_trades_per_day:
            approved = False
            reasons.append(f"Max trades per day reached: {total_trades_today}/{self.max_trades_per_day}")
        
        # 5. Consecutive losses check
        consecutive_losses = daily_stats.get('consecutive_losses', 0) if daily_stats else 0
        if consecutive_losses >= self.max_consecutive_losses:
            approved = False
            reasons.append(f"Max consecutive losses reached: {consecutive_losses}")
        
        # 6. Daily loss limit
        realized_pnl = daily_stats.get('realized_pnl_today', 0) if daily_stats else 0
        max_daily_loss = self.capital * self.daily_loss_limit_pct
        if realized_pnl <= -max_daily_loss:
            approved = False
            reasons.append(f"Daily loss limit hit: loss ₹{abs(realized_pnl):.2f} >= limit ₹{max_daily_loss:.2f}")
        
        # 7. Exposure check (simplified)
        # Check if adding this position exceeds reasonable exposure
        existing_exposure = daily_stats.get('net_exposure', 0) if daily_stats else 0
        position_exposure = quantity * entry_price if direction == 'LONG' else -quantity * entry_price
        total_exposure = existing_exposure + position_exposure
        max_exposure = self.capital * 0.25  # 25% max exposure
        if abs(total_exposure) > max_exposure and total_exposure != 0:
            approved = False
            reasons.append(f"Exposure ₹{total_exposure:.2f} exceeds 25% capital limit")
        
        return {
            'approved': approved,
            'reasons': reasons,
            'approval_details': {
                'risk_per_trade_pct': self.risk_per_trade_pct,
                'daily_loss_limit_pct': self.daily_loss_limit_pct,
                'max_trades_per_day': self.max_trades_per_day,
                'min_risk_reward': self.min_risk_reward,
            }
        }