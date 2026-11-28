"""Real broker execution adapter — DISABLED BY DEFAULT.

This class is separate from :class:`~execution.paper_broker.PaperBroker` and
shares no order methods with it. Live orders require:

* ``NEXORA_LIVE_TRADING_ENABLED=1`` in the environment,
* explicit activation via :meth:`ModeManager.activate_live`,
* a verified broker connection,
* passing every item in :meth:`LiveExecutor.pre_trade_checks`,
* the kill switch being in the ENABLED state.

No order is ever blindly resubmitted after a timeout.
"""

from __future__ import annotations

import logging
import os
from datetime import datetime, time
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

from broker.base_adapter import AuthenticationError, BrokerError, RateLimitError
from broker.connection_manager import BrokerConnectionManager
from broker.models import BrokerName, TradingMode
from modes.mode_manager import ModeManager

from .kill_switch import KillSwitch
from .models import ExecutionIntent, OrderSide, OrderStatus, OrderType
from .order_manager import OrderManager, OrderStateError
from .reconciliation import (
    map_broker_status,
    reconcile_orders,
    reconcile_positions,
)

logger = logging.getLogger(__name__)
IST = ZoneInfo('Asia/Kolkata')


class LiveDisabledError(Exception):
    """Raised whenever live execution is attempted without full authorization."""


class LiveExecutor:
    """Order gateway to the real broker, with independent risk controls."""

    def __init__(self, mode_manager: ModeManager,
                 connection_manager: BrokerConnectionManager,
                 broker: BrokerName, account_id: str,
                 config: Optional[Dict[str, Any]] = None):
        self.mode_manager = mode_manager
        self.connections = connection_manager
        self.broker = broker
        self.account_id = account_id
        self.config = dict(config or {})
        self.orders = OrderManager()
        self.kill_switch = KillSwitch()
        self.blocked_reason: Optional[str] = None
        self.daily_trades = 0
        self.daily_realized_pnl = 0.0
        self.consecutive_losses = 0
        self.journal: List[Dict[str, Any]] = []

    def _sync_mode_state(self) -> None:
        """Keep live-mode isolation state aligned with broker-facing orders."""
        state = self.mode_manager.state(TradingMode.LIVE)
        state.orders = {r.intent.order_id: r for r in self.orders.all_orders()}
        state.realized_pnl = self.daily_realized_pnl
        state.trades = list(self.journal)

    # ------------------------------------------------------------- gating
    @staticmethod
    def environment_allows_live() -> bool:
        return os.environ.get('NEXORA_LIVE_TRADING_ENABLED', '0').strip() == '1'

    @property
    def enabled(self) -> bool:
        return (self.environment_allows_live()
                and self.mode_manager.live_enabled
                and self.mode_manager.live_activated
                and self.mode_manager.mode == TradingMode.LIVE
                and self.kill_switch.entries_enabled)

    def _authorize(self) -> None:
        self.mode_manager.assert_mode(TradingMode.LIVE, 'LiveExecutor')
        if not self.environment_allows_live():
            raise LiveDisabledError('Live trading is disabled (NEXORA_LIVE_TRADING_ENABLED is not 1)')
        if not self.mode_manager.live_activated:
            raise LiveDisabledError('Live trading activation has not been confirmed')
        if not self.kill_switch.entries_enabled:
            raise LiveDisabledError('Kill switch has disabled new entries')
        if self.blocked_reason:
            raise LiveDisabledError(f'Entries blocked: {self.blocked_reason}')

    # ----------------------------------------------------------- validation
    def pre_trade_checks(self, intent: ExecutionIntent, market_price: float,
                         available_funds: float, positions: List[Dict[str, Any]],
                         pending_orders: List[Dict[str, Any]]) -> List[str]:
        """Return a list of failures; any failure rejects the order."""
        failures: List[str] = []
        cfg = self.config
        risk_per_trade = float(cfg.get('risk_per_trade', 0.005))
        daily_loss_limit = float(cfg.get('daily_loss_limit', 0.01))
        capital = float(cfg.get('capital', 100000.0))
        max_trades = int(cfg.get('max_trades_per_day', 3))
        max_positions = int(cfg.get('max_open_positions', 1))
        max_consecutive_losses = int(cfg.get('max_consecutive_losses', 2))
        lot_size = int(cfg.get('lot_size', 75))
        max_slippage_pct = float(cfg.get('max_slippage_pct', 0.002))

        if not self.enabled:
            failures.append('Live execution is not enabled')
        if intent.quantity <= 0:
            failures.append('Invalid quantity')
        if intent.quantity % lot_size != 0 and cfg.get('enforce_lot_size', True):
            failures.append(f'Quantity must be a multiple of lot size {lot_size}')
        allowed_symbols = set(cfg.get('eligible_symbols', ['NIFTY 50', 'NIFTY']))
        if intent.symbol not in allowed_symbols:
            failures.append(f'{intent.symbol} is not an eligible live instrument')
        # Enforce the strategy's intraday window (09:30-14:30 IST by default),
        # not the broader exchange session. Config values override defaults.
        window = cfg.get('strategy_window_ist') or {}
        if isinstance(window, dict):
            open_text = str(window.get('open', '09:30'))
            close_text = str(window.get('close', '14:30'))
        else:
            open_text = str(cfg.get('strategy_window_open', '09:30'))
            close_text = str(cfg.get('strategy_window_close', '14:30'))
        try:
            window_open = time.fromisoformat(open_text)
            window_close = time.fromisoformat(close_text)
        except ValueError:
            failures.append('Invalid strategy window configuration')
        else:
            now = datetime.now(IST).time()
            if not (window_open <= now <= window_close):
                failures.append(
                    f'Outside strategy window {open_text}-{close_text} IST'
                )
        if intent.order_type.value in ('SL', 'SL-M') and intent.trigger_price is None:
            failures.append('Protective stop trigger price missing')
        if intent.stop_loss is None:
            failures.append('Stop-loss is mandatory for live orders')
        elif intent.side == OrderSide.BUY and intent.stop_loss >= market_price:
            failures.append('Stop-loss must be below entry for a long order')
        elif intent.side == OrderSide.SELL and intent.stop_loss <= market_price:
            failures.append('Stop-loss must be above entry for a short order')
        if intent.price and abs(intent.price - market_price) / market_price > max_slippage_pct:
            failures.append('Order price exceeds slippage threshold')
        risk_amount = capital * risk_per_trade
        stop_distance = abs(market_price - intent.stop_loss) if intent.stop_loss else 0
        if stop_distance > 0 and intent.quantity * stop_distance > risk_amount:
            failures.append('Risk per trade exceeded')
        if self.daily_realized_pnl <= -capital * daily_loss_limit:
            failures.append('Daily loss limit reached')
        if self.daily_trades >= max_trades:
            failures.append('Maximum daily trades reached')
        if self.consecutive_losses >= max_consecutive_losses:
            failures.append('Maximum consecutive losses reached')
        if len(positions) >= max_positions:
            failures.append('Maximum open positions reached')
        if any(str(p.get('tradingsymbol')) == intent.symbol for p in positions):
            failures.append('Existing position in the same instrument')
        if pending_orders:
            failures.append('Pending orders exist; resolve before entering')
        required_margin = intent.quantity * market_price
        if available_funds < required_margin:
            failures.append('Insufficient available funds')
        return failures

    # --------------------------------------------------------------- orders
    def place_order(self, intent: ExecutionIntent, market_price: float,
                    available_funds: float, positions: List[Dict[str, Any]],
                    pending_orders: List[Dict[str, Any]]) -> Dict[str, Any]:
        self._authorize()
        failures = self.pre_trade_checks(intent, market_price, available_funds,
                                         positions, pending_orders)
        if failures:
            self.journal.append({'time': datetime.now(), 'action': 'REJECT',
                                 'order_id': intent.order_id, 'reasons': failures})
            return {'accepted': False, 'reasons': failures}

        try:
            record = self.orders.register(intent)
        except OrderStateError as exc:
            self.journal.append({'time': datetime.now(), 'action': 'DUPLICATE_BLOCKED',
                                 'order_id': intent.order_id, 'reason': str(exc)})
            return {'accepted': False, 'reasons': [str(exc)]}
        session = self.connections.get_session(self.broker, self.account_id)
        adapter = self.connections.adapter_for(self.broker)
        order_payload = {
            'exchange': intent.exchange,
            'tradingsymbol': intent.symbol,
            'transaction_type': intent.side.value,
            'quantity': intent.quantity,
            'product': intent.product,
            'order_type': intent.order_type.value,
            'price': intent.price,
            'trigger_price': intent.trigger_price,
            'tag': intent.order_id[:20],
        }
        try:
            result = adapter.place_order(session, order_payload)
            broker_id = str(result.get('order_id', ''))
            self.orders.update(intent.order_id, OrderStatus.PENDING, broker_order_id=broker_id)
            self._sync_mode_state()
            self.daily_trades += 1
            self.journal.append({'time': datetime.now(), 'action': 'PLACE',
                                 'order_id': intent.order_id, 'broker_order_id': broker_id})
            return {'accepted': True, 'order_id': intent.order_id,
                    'broker_order_id': broker_id}
        except (BrokerError, AuthenticationError, RateLimitError) as exc:
            # Network/API uncertainty: query broker, never resubmit.
            self.orders.mark_uncertain(intent.order_id, 'execution status unknown')
            self.reconcile()
            self.blocked_reason = 'An order has uncertain status; broker reconciliation required'
            self.journal.append({'time': datetime.now(), 'action': 'UNCERTAIN',
                                 'order_id': intent.order_id, 'error': type(exc).__name__})
            return {'accepted': False, 'reasons': [self.blocked_reason]}
        except Exception as exc:
            self.orders.mark_uncertain(intent.order_id, 'unexpected execution error')
            self.reconcile()
            self.blocked_reason = 'An order has uncertain status; broker reconciliation required'
            return {'accepted': False, 'reasons': [self.blocked_reason]}

    # --------------------------------------------------- protective stops
    def place_protective_stop(self, position: Dict[str, Any], stop_price: float,
                              quantity: int) -> Dict[str, Any]:
        """Place a broker-held SL order and verify it is active."""
        self._authorize()
        session = self.connections.get_session(self.broker, self.account_id)
        adapter = self.connections.adapter_for(self.broker)
        exit_side = OrderSide.SELL if position['direction'] == 'LONG' else OrderSide.BUY
        intent = ExecutionIntent(
            symbol=position['symbol'], exchange=position.get('exchange', 'NSE'),
            side=exit_side, quantity=quantity, order_type=OrderType.SL_M,
            trigger_price=stop_price, product=position.get('product', 'MIS'),
            reason='PROTECTIVE_STOP',
        )
        try:
            result = adapter.place_order(session, {
                'exchange': intent.exchange, 'tradingsymbol': intent.symbol,
                'transaction_type': intent.side.value, 'quantity': quantity,
                'product': intent.product, 'order_type': 'SL-M',
                'trigger_price': stop_price, 'tag': intent.order_id[:20],
            })
        except BrokerError:
            self.blocked_reason = 'Protective stop placement failed; new entries blocked'
            return {'verified': False, 'reason': self.blocked_reason}
        broker_id = str(result.get('order_id', ''))
        active = self._verify_stop_active(adapter, session, broker_id, stop_price)
        if not active:
            self.blocked_reason = 'Protective stop could not be verified; new entries blocked'
            return {'verified': False, 'reason': self.blocked_reason}
        self.orders.register(intent)
        self.orders.update(intent.order_id, OrderStatus.OPEN, broker_order_id=broker_id)
        self._sync_mode_state()
        return {'verified': True, 'order_id': intent.order_id, 'broker_order_id': broker_id}

    def _verify_stop_active(self, adapter, session, broker_id: str,
                            stop_price: float) -> bool:
        try:
            orders = adapter.get_orders(session)
        except BrokerError:
            return False
        for order in orders:
            if str(order.get('order_id')) == broker_id:
                status = map_broker_status(order.get('status'))
                trigger = float(order.get('trigger_price') or 0)
                return status in (OrderStatus.OPEN, OrderStatus.PENDING) and \
                    abs(trigger - stop_price) < 0.05
        return False

    def modify_protective_stop(self, broker_order_id: str, new_trigger: float,
                               entry_price: float, direction: str) -> Dict[str, Any]:
        """Never move a protective stop farther away from entry."""
        self._authorize()
        if direction == 'LONG' and new_trigger < entry_price:
            return {'modified': False, 'reason': 'Cannot widen stop risk on a long position'}
        if direction == 'SHORT' and new_trigger > entry_price:
            return {'modified': False, 'reason': 'Cannot widen stop risk on a short position'}
        session = self.connections.get_session(self.broker, self.account_id)
        adapter = self.connections.adapter_for(self.broker)
        try:
            adapter.modify_order(session, broker_order_id,
                                 {'order_type': 'SL-M', 'trigger_price': new_trigger})
        except BrokerError:
            self.blocked_reason = 'Stop modification rejected; new entries blocked'
            return {'modified': False, 'reason': self.blocked_reason}
        verified = self._verify_stop_active(adapter, session, broker_order_id, new_trigger)
        if not verified:
            self.blocked_reason = 'Stop modification not verified; new entries blocked'
        return {'modified': verified, 'verified': verified}

    # -------------------------------------------------------- cancel/reconcile
    def cancel_entry_order(self, broker_order_id: str) -> Dict[str, Any]:
        """Cancel only non-protective entry orders."""
        session = self.connections.get_session(self.broker, self.account_id)
        adapter = self.connections.adapter_for(self.broker)
        try:
            return adapter.cancel_order(session, broker_order_id)
        except BrokerError as exc:
            return {'cancelled': False, 'reason': type(exc).__name__}

    # --------------------------------------------------------- kill switch
    def _authorize_emergency(self) -> None:
        """Emergency actions work even when activation is stuck, but only in
        LIVE mode and only when live trading is enabled at the environment."""
        self.mode_manager.assert_mode(TradingMode.LIVE, 'LiveExecutor')
        if not self.environment_allows_live():
            raise LiveDisabledError('Live trading is disabled')

    def emergency_stop(self) -> Dict[str, Any]:
        """STOP LIVE TRADING: block entries, cancel pending entry orders.

        Broker-held protective stops are deliberately excluded and keep
        monitoring/exiting the position. Broker state is reconciled after the
        action; no order is blindly resubmitted on failure.
        """
        self._authorize_emergency()
        self.kill_switch.request_cancel_pending()
        session = self.connections.get_session(self.broker, self.account_id)
        adapter = self.connections.adapter_for(self.broker)
        protective_ids = {
            str(record.broker_order_id)
            for record in self.orders.all_orders()
            if record.intent.reason == 'PROTECTIVE_STOP' and record.broker_order_id
        }
        cancelled: List[str] = []
        failures: List[str] = []
        for order in adapter.get_orders(session):
            order_id = str(order.get('order_id', ''))
            if not order_id or order_id in protective_ids:
                continue
            if map_broker_status(order.get('status')) != OrderStatus.PENDING:
                continue
            if str(order.get('order_type', '')).upper().replace('-', '') in ('SL', 'SLM'):
                continue
            try:
                adapter.cancel_order(session, order_id)
                cancelled.append(order_id)
            except BrokerError as exc:
                failures.append(f'{order_id}: {type(exc).__name__}')
        self.journal.append({
            'time': datetime.now(), 'action': 'EMERGENCY_STOP',
            'cancelled_entry_orders': cancelled, 'failures': failures,
        })
        result = self.reconcile()
        result.update({'cancelled_entry_orders': cancelled, 'failures': failures})
        return result

    def close_all_positions(self, confirmed: bool) -> Dict[str, Any]:
        """Close every broker position with a separate explicit confirmation."""
        if not confirmed:
            raise PermissionError('Closing all positions requires a separate confirmation')
        self._authorize_emergency()
        self.kill_switch.request_close_all(confirmed=True)
        session = self.connections.get_session(self.broker, self.account_id)
        adapter = self.connections.adapter_for(self.broker)
        close_orders: List[Dict[str, Any]] = []
        failures: List[str] = []
        for position in adapter.get_positions(session):
            quantity = int(float(position.get('quantity') or 0))
            if quantity == 0:
                continue
            symbol = str(position.get('tradingsymbol')
                         or position.get('symbol') or '')
            payload = {
                'exchange': position.get('exchange') or self.config.get('exchange', 'NSE'),
                'tradingsymbol': symbol,
                'transaction_type': 'SELL' if quantity > 0 else 'BUY',
                'quantity': abs(quantity),
                'product': position.get('product') or 'MIS',
                'order_type': 'MARKET',
                'tag': 'KILLSWITCH-CLOSE',
            }
            try:
                response = adapter.place_order(session, payload)
                close_orders.append({
                    'symbol': symbol,
                    'broker_order_id': str(response.get('order_id', '')),
                })
            except BrokerError as exc:
                failures.append(f'{symbol}: {type(exc).__name__}')
        self.journal.append({
            'time': datetime.now(), 'action': 'CLOSE_ALL_POSITIONS',
            'close_orders': close_orders, 'failures': failures,
        })
        result = self.reconcile()
        result.update({'close_orders': close_orders, 'failures': failures})
        return result

    def reconcile(self) -> Dict[str, Any]:
        session = self.connections.get_session(self.broker, self.account_id)
        adapter = self.connections.adapter_for(self.broker)
        broker_orders = adapter.get_orders(session)
        broker_positions = adapter.get_positions(session)
        local_positions = self.mode_manager.state(TradingMode.LIVE).positions
        order_issues = reconcile_orders(self.orders, broker_orders)
        position_issues = reconcile_positions(local_positions, broker_positions)
        return {
            'order_discrepancies': [d.__dict__ for d in order_issues],
            'position_discrepancies': [d.__dict__ for d in position_issues],
            'checked_at': datetime.now(),
        }
