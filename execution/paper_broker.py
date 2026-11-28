"""Internal paper broker — real prices, simulated orders, no broker orders.

This class has no broker adapter reference. It is structurally incapable of
reaching a real broker. It also refuses to operate unless the active backend
mode is PAPER.
"""

from __future__ import annotations

import logging
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple

from backtesting.engine import FillModel
from broker.models import TradingMode
from modes.mode_manager import ModeManager

from .models import (
    ExecutionIntent,
    Fill,
    OrderSide,
    OrderStatus,
    SimulatedPosition,
)
from .order_manager import OrderManager, OrderStateError

logger = logging.getLogger(__name__)


class PaperBroker:
    """Simulated execution engine with cost, slippage and stop management."""

    def __init__(self, mode_manager: ModeManager, capital: float = 100000.0,
                 config: Optional[Dict[str, Any]] = None):
        self.mode_manager = mode_manager
        self.config = dict(config or {})
        self.initial_capital = float(capital)
        self.cash = float(capital)
        self.positions: Dict[str, SimulatedPosition] = {}
        self.closed_trades: List[Dict[str, Any]] = []
        self.orders = OrderManager()
        self.fill_model = FillModel(
            mode=self.config.get('fill_mode', 'conservative'),
            slippage_pct=self.config.get('slippage_pct', 0.0005),
            brokerage=self.config.get('brokerage', 20.0),
            exchange_fee=self.config.get('exchange_fee', 5.0),
            gst=self.config.get('gst', 0.18),
            stt=self.config.get('stt', 0.001),
        )

    # --------------------------------------------------------------- guards
    def _guard(self) -> None:
        self.mode_manager.assert_mode(TradingMode.PAPER, 'PaperBroker')

    def _sync_mode_state(self) -> None:
        """Keep backend mode isolation aware of real simulated exposure."""
        state = self.mode_manager.state(TradingMode.PAPER)
        state.positions = dict(self.positions)
        state.orders = {r.intent.order_id: r for r in self.orders.all_orders()}
        state.trades = list(self.closed_trades)
        state.realized_pnl = sum(t['net_pnl'] for t in self.closed_trades)

    # ---------------------------------------------------------------- entries
    def place_entry(self, intent: ExecutionIntent, price: float,
                    timestamp: Optional[datetime] = None) -> SimulatedPosition:
        """Fill a simulated entry at the given *real* market price."""
        self._guard()
        ts = timestamp or datetime.now()
        try:
            record = self.orders.register(intent)
        except OrderStateError as exc:
            raise ValueError(f'Duplicate paper order blocked: {exc}') from exc
        if intent.side == OrderSide.BUY:
            fill_result = self.fill_model.fill_long_entry(price)
            direction = 'LONG'
        else:
            fill_result = self.fill_model.fill_short_entry(price)
            direction = 'SHORT'
        fill_price = float(fill_result['fill_price'])
        fees = float(fill_result['fees'])
        quantity = intent.quantity
        if self.cash < quantity * fill_price + fees:
            self.orders.update(record.intent.order_id, OrderStatus.REJECTED,
                               message='Insufficient paper capital')
            raise ValueError('Insufficient paper capital')

        self.cash -= quantity * fill_price + fees
        position = SimulatedPosition(
            position_id=f'PP-{uuid.uuid4().hex[:10].upper()}',
            symbol=intent.symbol,
            exchange=intent.exchange,
            direction=direction,
            quantity=quantity,
            remaining_quantity=quantity,
            entry_price=fill_price,
            stop_loss=float(intent.stop_loss or (fill_price * 0.99 if direction == 'LONG'
                                                 else fill_price * 1.01)),
            target=intent.target,
            entry_fees=fees,
            opened_at=ts,
            meta={'setup': intent.setup_type, 'reason': intent.reason,
                  'order_id': intent.order_id},
        )
        self.positions[position.position_id] = position
        fill = Fill(
            order_id=intent.order_id, quantity=quantity, price=fill_price,
            timestamp=ts, fees=fees,
            slippage=abs(fill_price - price),
        )
        self.orders.update(intent.order_id, OrderStatus.FILLED, fill=fill)
        logger.info('Paper entry filled: %s %s %s @ %.2f', direction, intent.symbol,
                    quantity, fill_price)
        self._sync_mode_state()
        return position

    # --------------------------------------------------------------- exits
    def _exit_fill(self, direction: str, price: float) -> Dict[str, float]:
        return (self.fill_model.fill_long_exit(price) if direction == 'LONG'
                else self.fill_model.fill_short_exit(price))

    def close_position(self, position_id: str, price: float, reason: str,
                       quantity: Optional[int] = None,
                       timestamp: Optional[datetime] = None) -> Dict[str, Any]:
        self._guard()
        position = self.positions.get(position_id)
        if position is None or not position.is_open:
            raise ValueError(f'No open paper position {position_id}')
        qty = min(quantity or position.remaining_quantity, position.remaining_quantity)
        result = self._exit_fill(position.direction, price)
        fill_price = float(result['fill_price'])
        fees = float(result['fees'])
        signed = 1 if position.direction == 'LONG' else -1
        gross = (fill_price - position.entry_price) * qty * signed
        net = gross - fees - (position.entry_fees * qty / position.quantity)
        position.realized_pnl += net
        position.remaining_quantity -= qty
        self.cash += fill_price * qty - fees
        trade = {
            'position_id': position_id,
            'symbol': position.symbol,
            'direction': position.direction,
            'quantity': qty,
            'entry_price': position.entry_price,
            'exit_price': fill_price,
            'gross_pnl': gross,
            'net_pnl': net,
            'fees': fees,
            'reason': reason,
            'setup': position.meta.get('setup', ''),
            'timestamp': timestamp or datetime.now(),
        }
        self.closed_trades.append(trade)
        position.updated_at = timestamp or datetime.now()
        if not position.is_open:
            self.positions.pop(position_id, None)
        self._sync_mode_state()
        return trade

    def update_trailing_stop(self, position: SimulatedPosition, candle: Dict[str, float],
                             mode: str = 'hybrid', atr: Optional[float] = None,
                             swing_price: Optional[float] = None) -> None:
        """Move stops only in the risk-reducing direction."""
        self._guard()
        entry = position.entry_price
        risk = abs(entry - position.stop_loss)
        if risk <= 0:
            return
        progress_r = ((candle['close'] - entry) if position.direction == 'LONG'
                      else (entry - candle['close'])) / risk
        candidate: Optional[float] = None
        if mode in ('breakeven', 'hybrid') and progress_r >= 1.0:
            candidate = entry
        if mode in ('atr', 'hybrid') and atr:
            if position.direction == 'LONG':
                candidate = max(candidate or 0, candle['close'] - 2 * atr)
            else:
                candidate = min(candidate if candidate is not None else float('inf'),
                                candle['close'] + 2 * atr)
        if mode == 'swing' and swing_price is not None:
            candidate = swing_price
        if candidate is None:
            return
        if position.direction == 'LONG':
            position.trailing_stop = max(position.trailing_stop or 0, candidate)
        else:
            current = position.trailing_stop if position.trailing_stop is not None else float('inf')
            position.trailing_stop = min(current, candidate)

    def process_bar(self, candle: Dict[str, float], timestamp: Optional[datetime] = None,
                    trailing_mode: str = 'hybrid',
                    atr: Optional[float] = None) -> List[Dict[str, Any]]:
        """Process real OHLC for stops/targets. Adverse outcome wins on collisions."""
        self._guard()
        events: List[Dict[str, Any]] = []
        for position in list(self.positions.values()):
            stop = position.effective_stop
            if position.direction == 'LONG':
                stop_hit = candle['low'] <= stop
                target_hit = (position.target is not None and
                              candle['high'] >= position.target)
            else:
                stop_hit = candle['high'] >= stop
                target_hit = (position.target is not None and
                              candle['low'] <= position.target)

            if stop_hit:
                events.append(self.close_position(position.position_id, stop,
                                                  'STOP_LOSS', timestamp=timestamp))
                continue
            # Partial profit at 1R (hybrid target management).
            risk = abs(position.entry_price - position.stop_loss)
            one_r = (position.entry_price + risk if position.direction == 'LONG'
                     else position.entry_price - risk)
            if (not position.partial_exit_done and risk > 0 and
                    position.remaining_quantity > 1 and
                    ((position.direction == 'LONG' and candle['high'] >= one_r) or
                     (position.direction == 'SHORT' and candle['low'] <= one_r))):
                half = max(1, position.quantity // 2)
                events.append(self.close_position(position.position_id, one_r,
                                                  'PARTIAL_1R', quantity=half,
                                                  timestamp=timestamp))
                # Remaining quantity keeps its final target; only the 1R
                # partial is book-kept here.
                position.partial_exit_done = True
            if target_hit and position.is_open:
                events.append(self.close_position(position.position_id, position.target,
                                                  'TARGET', timestamp=timestamp))
                continue
            self.update_trailing_stop(position, candle, mode=trailing_mode, atr=atr)
        return events

    # ------------------------------------------------------------- reporting
    def equity(self, latest_prices: Optional[Dict[str, float]] = None) -> float:
        """Mark-to-market equity using real prices."""
        total = self.cash
        latest_prices = latest_prices or {}
        for position in self.positions.values():
            price = latest_prices.get(position.symbol, position.entry_price)
            signed = 1 if position.direction == 'LONG' else -1
            total += (price - position.entry_price) * position.remaining_quantity * signed
        return total

    def snapshot(self, latest_prices: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
        return {
            'cash': self.cash,
            'equity': self.equity(latest_prices),
            'initial_capital': self.initial_capital,
            'positions': [p.__dict__ for p in self.positions.values()],
            'closed_trades': list(self.closed_trades),
            'total_realized_pnl': sum(t['net_pnl'] for t in self.closed_trades),
        }
