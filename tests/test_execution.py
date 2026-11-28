"""Paper execution, order safety, SL and live-gating tests."""

from __future__ import annotations

import copy
from datetime import datetime
from unittest.mock import patch
from zoneinfo import ZoneInfo

import pytest

from broker.models import BrokerName, TradingMode
from execution.kill_switch import KillSwitch
from execution.live_executor import LiveDisabledError, LiveExecutor
from execution.models import (
    ExecutionIntent,
    Fill,
    OrderSide,
    OrderStatus,
    OrderType,
    SimulatedPosition,
)
from execution.order_manager import OrderManager, OrderStateError
from execution.paper_broker import PaperBroker
from execution.reconciliation import reconcile_orders, reconcile_positions
from modes.mode_manager import ModeManager, ModeSwitchError

IST = ZoneInfo('Asia/Kolkata')


def _paper_manager() -> ModeManager:
    manager = ModeManager()
    manager.switch(TradingMode.PAPER, confirmed=True)
    return manager


def _intent(side: OrderSide = OrderSide.BUY, quantity: int = 75,
            stop_loss: float = 99.0, target: float = 103.0) -> ExecutionIntent:
    return ExecutionIntent(
        symbol='NIFTY 50', exchange='NSE', side=side, quantity=quantity,
        order_type=OrderType.MARKET, stop_loss=stop_loss, target=target,
        setup_type='Liquidity Sweep', reason='unit test', mode='PAPER',
    )


def _position(direction: str = 'LONG', entry: float = 100.0,
              stop: float = 99.0, target: float = 103.0,
              quantity: int = 10) -> SimulatedPosition:
    return SimulatedPosition(
        position_id='P-TEST', symbol='NIFTY 50', exchange='NSE',
        direction=direction, quantity=quantity, remaining_quantity=quantity,
        entry_price=entry, stop_loss=stop, target=target,
    )


# ------------------------------------------------------------ paper execution
def test_paper_entry_and_exit_use_internal_broker_only():
    manager = _paper_manager()
    paper = PaperBroker(manager, capital=200000, config={'slippage_pct': 0.001})

    position = paper.place_entry(_intent(), 100.0)
    assert position.entry_price == pytest.approx(100.1)
    assert position.position_id in manager.state(TradingMode.PAPER).positions
    assert position.quantity == 75

    trade = paper.close_position(position.position_id, 103.0, 'TARGET')
    assert trade['reason'] == 'TARGET'
    assert trade['exit_price'] == pytest.approx(103.0 * 0.999)
    assert paper.snapshot()['total_realized_pnl'] == pytest.approx(trade['net_pnl'])


def test_paper_broker_refuses_when_mode_is_not_paper():
    manager = ModeManager()
    paper = PaperBroker(manager)
    with pytest.raises(ModeSwitchError):
        paper.place_entry(_intent(), 100.0)


def test_duplicate_paper_order_is_blocked():
    manager = _paper_manager()
    paper = PaperBroker(manager)
    intent = _intent()
    paper.place_entry(intent, 100.0)

    with pytest.raises(ValueError, match='Duplicate paper order blocked'):
        paper.place_entry(copy.deepcopy(intent), 100.0)


# --------------------------------------------------------------- order safety
def test_idempotency_blocks_duplicate_orders():
    orders = OrderManager()
    intent = _intent()
    orders.register(intent)

    with pytest.raises(OrderStateError):
        orders.register(copy.deepcopy(intent))


def test_partial_fill_bookkeeping_and_state_validation():
    orders = OrderManager()
    intent = _intent()
    record = orders.register(intent)

    orders.update(intent.order_id, OrderStatus.PARTIALLY_FILLED,
                   broker_order_id='B-1',
                   fill=Fill(intent.order_id, 25, 100.0, datetime.now()))
    assert needs_reconciliation(orders) is True

    orders.update(intent.order_id, OrderStatus.FILLED,
                   fill=Fill(intent.order_id, 25, 100.0, datetime.now()))
    assert record.filled_quantity == 50
    assert needs_reconciliation(orders) is False

    with pytest.raises(OrderStateError):
        orders.update(intent.order_id, OrderStatus.PENDING)


def needs_reconciliation(orders: OrderManager) -> bool:
    return bool(orders.needs_reconciliation())


# ------------------------------------------------------------- stops and exits
def test_trailing_stop_never_widens_risk():
    paper = PaperBroker(_paper_manager())
    long_position = _position()
    paper.update_trailing_stop(long_position, {'close': 102.0}, mode='breakeven')
    assert long_position.trailing_stop == 100.0

    paper.update_trailing_stop(long_position, {'close': 98.0}, mode='breakeven')
    assert long_position.trailing_stop == 100.0
    assert long_position.effective_stop == 100.0

    paper.update_trailing_stop(long_position, {'close': 105.0}, mode='atr', atr=1.0)
    assert long_position.trailing_stop == 103.0
    paper.update_trailing_stop(long_position, {'close': 104.0}, mode='atr', atr=1.0)
    assert long_position.trailing_stop == 103.0

    short_position = _position(direction='SHORT', stop=101.0)
    paper.update_trailing_stop(short_position, {'close': 98.0}, mode='breakeven')
    assert short_position.trailing_stop == 100.0
    assert short_position.effective_stop == 100.0
    paper.update_trailing_stop(short_position, {'close': 102.0}, mode='breakeven')
    assert short_position.trailing_stop == 100.0


def test_intrabar_collision_favours_stop_loss():
    paper = PaperBroker(_paper_manager())
    position = _position()
    paper.positions[position.position_id] = position

    events = paper.process_bar({'open': 100, 'high': 105, 'low': 98.5, 'close': 104})

    assert len(events) == 1
    assert events[0]['reason'] == 'STOP_LOSS'


def test_partial_profit_then_final_target():
    paper = PaperBroker(_paper_manager())
    position = _position()
    paper.positions[position.position_id] = position

    first = paper.process_bar({'open': 100, 'high': 101, 'low': 100, 'close': 101})
    assert any(event['reason'] == 'PARTIAL_1R' for event in first)
    assert position.remaining_quantity == 5
    assert position.target == 103.0

    second = paper.process_bar({'open': 101, 'high': 103, 'low': 101, 'close': 103})
    assert any(event['reason'] == 'TARGET' for event in second)
    assert not position.is_open


# ------------------------------------------------------------ reconciliation
def test_order_reconciliation_uses_broker_truth():
    orders = OrderManager()
    intent = _intent()
    orders.register(intent)
    orders.update(intent.order_id, OrderStatus.PENDING, broker_order_id='B-1')

    discrepancies = reconcile_orders(orders, [{
        'order_id': 'B-1', 'status': 'COMPLETE', 'filled_quantity': 75,
    }])

    assert orders.get(intent.order_id).status == OrderStatus.FILLED
    assert any(d.kind == 'status_mismatch' for d in discrepancies)
    assert any(d.kind == 'fill_quantity_mismatch' for d in discrepancies)


def test_missing_broker_order_stays_uncertain():
    orders = OrderManager()
    intent = _intent()
    orders.register(intent)
    orders.update(intent.order_id, OrderStatus.PENDING, broker_order_id='B-1')
    orders.mark_uncertain(intent.order_id)

    discrepancies = reconcile_orders(orders, [])

    assert orders.get(intent.order_id).status == OrderStatus.UNCERTAIN
    assert any(d.kind == 'order_missing_at_broker' for d in discrepancies)


def test_position_reconciliation_finds_untracked_broker_position():
    discrepancies = reconcile_positions({}, [{
        'exchange': 'NSE', 'tradingsymbol': 'NIFTY 50', 'quantity': 75,
    }])
    assert any(d.kind == 'untracked_broker_position' for d in discrepancies)


# --------------------------------------------------------------- kill switch
def test_kill_switch_actions_are_distinct_and_confirmed():
    switch = KillSwitch()
    switch.disable_entries()
    assert switch.entries_enabled is False
    assert switch.pending_cancel_requested is False

    switch.request_cancel_pending()
    assert switch.pending_cancel_requested is True
    assert switch.close_all_requested is False

    with pytest.raises(PermissionError):
        switch.request_close_all(confirmed=False)

    switch.request_close_all(confirmed=True)
    assert switch.close_all_requested is True
    with pytest.raises(PermissionError):
        switch.re_enable_entries(confirmed=True)

    switch.reset(confirmed=True)
    assert switch.entries_enabled is True
    assert switch.status()['close_all'] == 'NO'


# ------------------------------------------------------------- live execution
def _live_manager(monkeypatch):
    monkeypatch.setenv('NEXORA_LIVE_TRADING_ENABLED', '1')
    manager = ModeManager(live_enabled=True)
    manager.switch(TradingMode.LIVE, confirmed=True)
    manager.activate_live(
        confirmed=True, broker_connected=True,
        market_data_ok=True, risk_configured=True,
    )
    return manager


def _dummy_connections(adapter):
    class Connections:
        def get_session(self, *args, **kwargs):
            return object()

        def adapter_for(self, *args, **kwargs):
            return adapter

    return Connections()


def test_live_orders_are_disabled_by_default(monkeypatch):
    monkeypatch.delenv('NEXORA_LIVE_TRADING_ENABLED', raising=False)
    manager = ModeManager(live_enabled=True)
    manager.switch(TradingMode.LIVE, confirmed=True)
    live = LiveExecutor(manager, None, BrokerName.ZERODHA, 'TESTACC001')

    with pytest.raises(LiveDisabledError):
        live.place_order(_intent(), 100.0, 1000000.0, [], [])


def test_env_flag_alone_never_authorizes_live_orders(monkeypatch):
    """The environment flag enables the flow but not order placement."""
    monkeypatch.setenv('NEXORA_LIVE_TRADING_ENABLED', '1')
    manager = ModeManager(live_enabled=True)
    manager.switch(TradingMode.LIVE, confirmed=True)
    live = LiveExecutor(manager, None, BrokerName.ZERODHA, 'TESTACC001')

    assert live.environment_allows_live() is True
    assert live.enabled is False
    with pytest.raises(LiveDisabledError, match='activation'):
        live.place_order(_intent(), 100.0, 1000000.0, [], [])

    # Even with activation confirmed, all hard gates must pass together.
    with pytest.raises(Exception, match='required'):
        manager.activate_live(
            confirmed=True, broker_connected=False,
            market_data_ok=True, risk_configured=True)
    assert manager.live_activated is False


def test_live_pre_trade_checks_validate_risk_and_session(monkeypatch, fake_adapter):
    live = LiveExecutor(
        _live_manager(monkeypatch), _dummy_connections(fake_adapter),
        BrokerName.ZERODHA, 'TESTACC001',
        config={'capital': 200000.0, 'risk_per_trade': 0.005,
                'lot_size': 75, 'max_slippage_pct': 0.002},
    )
    intent = ExecutionIntent(
        symbol='NIFTY 50', exchange='NSE', side=OrderSide.BUY, quantity=75,
        price=25000.0, stop_loss=24990.0, target=25020.0,
    )

    with patch('execution.live_executor.datetime') as mocked:
        mocked.now.return_value = datetime(2026, 1, 1, 10, 0, tzinfo=IST)
        failures = live.pre_trade_checks(intent, 25000.0, 5000000.0, [], [])

    assert failures == []

    intent.stop_loss = None
    with patch('execution.live_executor.datetime') as mocked:
        mocked.now.return_value = datetime(2026, 1, 1, 10, 0, tzinfo=IST)
        failures = live.pre_trade_checks(intent, 25000.0, 5000000.0, [], [])
    assert 'Stop-loss is mandatory for live orders' in failures


def test_live_rejects_bad_order_without_calling_broker(monkeypatch, fake_adapter):
    live = LiveExecutor(
        _live_manager(monkeypatch), _dummy_connections(fake_adapter),
        BrokerName.ZERODHA, 'TESTACC001',
    )
    bad = ExecutionIntent(
        symbol='RELIANCE', exchange='NSE', side=OrderSide.BUY,
        quantity=1, stop_loss=99.0,
    )

    result = live.place_order(bad, 100.0, 1000000.0, [], [])

    assert result['accepted'] is False
    assert fake_adapter.placed_orders == []


def test_live_duplicate_order_is_blocked_before_broker(monkeypatch, fake_adapter):
    live = LiveExecutor(
        _live_manager(monkeypatch), _dummy_connections(fake_adapter),
        BrokerName.ZERODHA, 'TESTACC001',
        config={'capital': 200000.0, 'risk_per_trade': 0.005, 'lot_size': 75},
    )
    intent = ExecutionIntent(
        symbol='NIFTY 50', exchange='NSE', side=OrderSide.BUY, quantity=75,
        price=25000.0, stop_loss=24990.0, target=25020.0,
    )

    with patch('execution.live_executor.datetime') as mocked:
        mocked.now.return_value = datetime(2026, 1, 1, 10, 0, tzinfo=IST)
        first = live.place_order(intent, 25000.0, 5000000.0, [], [])
        duplicate = live.place_order(copy.deepcopy(intent), 25000.0,
                                     5000000.0, [], [])

    assert first['accepted'] is True
    assert duplicate['accepted'] is False
    assert len(fake_adapter.placed_orders) == 1


def test_live_stop_modification_never_widens_risk(monkeypatch, fake_adapter):
    live = LiveExecutor(
        _live_manager(monkeypatch), _dummy_connections(fake_adapter),
        BrokerName.ZERODHA, 'TESTACC001',
    )

    long_result = live.modify_protective_stop('B-1', 95.0, 100.0, 'LONG')
    short_result = live.modify_protective_stop('B-2', 105.0, 100.0, 'SHORT')

    assert long_result['modified'] is False
    assert short_result['modified'] is False
    assert fake_adapter.modifications == []


def test_emergency_stop_cancels_entries_but_preserves_protective_exits(
        monkeypatch, fake_adapter):
    live = LiveExecutor(
        _live_manager(monkeypatch), _dummy_connections(fake_adapter),
        BrokerName.ZERODHA, 'TESTACC001',
    )
    fake_adapter.orders = [
        {'order_id': 'ENTRY-1', 'status': 'OPEN PENDING', 'order_type': 'MARKET'},
        {'order_id': 'SL-1', 'status': 'OPEN PENDING', 'order_type': 'SL-M'},
        {'order_id': 'DONE-1', 'status': 'COMPLETE', 'order_type': 'MARKET'},
    ]

    result = live.emergency_stop()

    assert fake_adapter.cancelled == ['ENTRY-1']
    assert live.kill_switch.entries_enabled is False
    assert live.kill_switch.pending_cancel_requested is True
    assert result['cancelled_entry_orders'] == ['ENTRY-1']


def test_close_all_requires_confirmation_and_places_real_market_exits(
        monkeypatch, fake_adapter):
    live = LiveExecutor(
        _live_manager(monkeypatch), _dummy_connections(fake_adapter),
        BrokerName.ZERODHA, 'TESTACC001',
    )
    fake_adapter.positions = [{
        'tradingsymbol': 'NIFTY 50', 'quantity': 75,
        'exchange': 'NSE', 'product': 'MIS',
    }]

    with pytest.raises(PermissionError):
        live.close_all_positions(False)

    result = live.close_all_positions(True)

    assert fake_adapter.placed_orders[-1]['transaction_type'] == 'SELL'
    assert fake_adapter.placed_orders[-1]['order_type'] == 'MARKET'
    assert fake_adapter.placed_orders[-1]['tag'] == 'KILLSWITCH-CLOSE'
    assert live.kill_switch.close_all_requested is True
    assert result['close_orders'][0]['symbol'] == 'NIFTY 50'
