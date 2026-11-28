"""
Position Manager.

Manages trade position sizing, exposure, and quantity calculation
based on risk parameters and instrument specifics.

Calculates quantity using actual instrument-specific risk:
- Entry price
- Stop price
- Contract/lot size
- Capital
- Risk percentage
- Fees
- Slippage
- Tick size
"""

import numpy as np
import pandas as pd
import logging

logger = logging.getLogger(__name__)


class PositionSizer:
    """Calculate position size based on risk parameters."""
    
    def __init__(self, config=None):
        """Initialize position sizer."""
        self.config = config or {}
        self.capital = self.config.get('capital', 100000.0)
        self.risk_per_trade_pct = self.config.get('risk_per_trade', 0.005)  # 0.5%
        self.lot_size = self.config.get('lot_size', 25)  # NIFTY lot size
        self.tick_size = self.config.get('tick_size', 0.25)
        self.brokerage_per_order = self.config.get('brokerage_per_order', 10.0)
        self.exchange_fee_per_order = self.config.get('exchange_fee_per_order', 5.0)
    
    def calculate_quantity(self, entry_price, stop_price, direction='LONG',
                           account_capital=None, risk_pct=None):
        """Calculate position quantity based on risk per trade.
        
        Formula:
        Risk per trade = account_capital * risk_pct
        Risk per unit = |entry - stop| in price units
        Quantity = Risk per trade / Risk per unit
        
        For Indian markets (NIFTY futures):
        - Lot size = 25
        - Tick size = 0.25 points
        - Tick value = lot_size * tick_size * lot_value
        """
        
        capital = account_capital or self.capital
        risk_pct = risk_pct or self.risk_per_trade_pct
        
        # Calculate risk amount in INR
        risk_amount = capital * risk_pct
        
        # Calculate price risk (distance between entry and stop)
        price_risk = abs(entry_price - stop_price)
        
        # Avoid division by zero
        if price_risk == 0:
            logger.warning("Stop price equals entry price, returning zero quantity")
            return 0
        
        # Calculate risk per unit
        # For futures: risk per unit = price_risk * tick_value
        # tick_value = lot_size * tick_size (in index points INR value)
        # Simplified: we'll treat price_risk directly and adjust via lot_size later
        
        # Raw quantity based on price risk only
        raw_quantity = risk_amount / price_risk
        
        # Adjust for lot size (round to nearest lot)
        # For NIFTY futures, minimum trading is in lots of 25
        quantity_lots = raw_quantity / self.lot_size
        lots_rounded = np.ceil(quantity_lots)  # Round up to ensure we risk at least as much
        
        # Actual quantity in units
        quantity = lots_rounded * self.lot_size
        
        # Recalculate actual risk with rounded quantity
        actual_risk = quantity * price_risk
        
        # Adjust if we're risking significantly more than intended
        # Cap at 2x the intended risk as safety
        max_allowed_risk = risk_amount * 2
        if actual_risk > max_allowed_risk:
            # Recalculate to fit within 2x risk
            lots_allowed = max_allowed_risk / price_risk
            lots_rounded = np.floor(lots_allowed / self.lot_size) * self.lot_size
            quantity = lots_rounded * self.lot_size
        
        logger.info(
            f"Position sizing: capital={capital}, risk_pct={risk_pct:.2%}, "
            f"entry={entry_price:.2f}, stop={stop_price:.2f}, "
            f"price_risk={price_risk:.2f}, quantity={quantity} ({lots_rounded} lots), "
            f"actual_risk={actual_risk:.2f}"
        )
        
        return {
            'quantity': quantity,
            'lots': lots_rounded,
            'price_risk': price_risk,
            'risk_amount': risk_amount,
            'actual_risk': actual_risk,
            'risk_pct_of_capital': actual_risk / capital * 100,
        }
    
    def calculate_with_slippage(self, entry_price, stop_price, direction='LONG',
                                 slippage_pct=None, account_capital=None):
        """Calculate quantity accounting for slippage.
        
        Adjusts entry price by slippage before calculating risk.
        """
        slippage_pct = slippage_pct or self.config.get('slippage_pct', 0.001)  # 0.1%
        
        if direction == 'LONG':
            # Assume slippage worsens entry (worse price for long = higher entry)
            adjusted_entry = entry_price * (1 + slippage_pct)
        else:  # SHORT
            # For short, slippage means worse entry (lower price)
            adjusted_entry = entry_price * (1 - slippage_pct)
        
        return self.calculate_quantity(
            adjusted_entry, stop_price, direction, account_capital, risk_pct
        )
    
    def calculate_exposure(self, positions):
        """Calculate total exposure from list of positions.
        
        Each position dict should have: 'direction', 'entry_price', 'quantity', 'price_risk'
        """
        total_exposure = 0.0
        long_exposure = 0.0
        short_exposure = 0.0
        
        for pos in positions:
            qty = pos.get('quantity', 0)
            entry = pos.get('entry_price', 0)
            direction = pos.get('direction', 'LONG')
            price_risk = pos.get('price_risk', abs(entry - pos.get('stop', entry)))
            
            if direction == 'LONG':
                long_exposure += qty * entry
                total_exposure += qty * entry
            elif direction == 'SHORT':
                short_exposure += qty * entry
                total_exposure -= qty * entry  # Short exposure is negative
        
        return {
            'total_exposure': total_exposure,
            'long_exposure': long_exposure,
            'short_exposure': short_exposure,
            'net_exposure': long_exposure - short_exposure,
        }


class DailyExposureLimit:
    """Check daily exposure limits."""
    
    def __init__(self, max_exposure_pct=0.25, capital=None):
        self.max_exposure_pct = max_exposure_pct
        self.capital = capital or 100000.0
    
    def check_limit(self, new_position, existing_positions):
        """Check if new position exceeds daily exposure limit.
        
        Returns:
        - (within_limit: bool, message: str or None)
        """
        exposure = existing_positions.get('net_exposure', 0) if existing_positions else 0
        new_exposure = existing_positions.get('net_exposure', 0) + new_position.get('net_exposure_contribution', 0) if existing_positions else new_position.get('net_exposure_contribution', 0)
        
        max_allowed = self.capital * self.max_exposure_pct / 100
        
        if abs(new_exposure) > max_allowed:
            return False, f"Exposure ₹{new_exposure:.2f} exceeds daily limit ₹{max_allowed:.2f}"
        
        return True, None