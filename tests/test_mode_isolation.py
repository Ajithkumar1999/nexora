"""Backend-enforced trading mode isolation tests."""

from __future__ import annotations

import pytest

from broker.models import TradingMode
from modes.mode_manager import ModeManager, ModeSwitchError


def test_mode_switch_requires_explicit_confirmation():
    manager = ModeManager()
    with pytest.raises(ModeSwitchError, match='confirmation'):
        manager.switch(TradingMode.PAPER, confirmed=False)

    assert manager.switch(TradingMode.PAPER, confirmed=True) == TradingMode.PAPER
    assert manager.mode == TradingMode.PAPER


def test_active_state_blocks_switch_and_is_not_carried_over():
    manager = ModeManager()
    manager.switch(TradingMode.PAPER, confirmed=True)
    manager.state(TradingMode.PAPER).positions['P-1'] = {'quantity': 75}

    with pytest.raises(ModeSwitchError, match='Close or cancel'):
        manager.switch(TradingMode.BACKTEST, confirmed=True)

    manager.clear_state(TradingMode.PAPER)
    manager.switch(TradingMode.BACKTEST, confirmed=True)

    assert manager.mode == TradingMode.BACKTEST
    assert not manager.state(TradingMode.PAPER).positions
    assert not manager.state(TradingMode.PAPER).orders


def test_mode_states_are_independent():
    manager = ModeManager()
    manager.state(TradingMode.BACKTEST).realized_pnl = 1000.0

    manager.switch(TradingMode.PAPER, confirmed=True)
    assert manager.state(TradingMode.PAPER).realized_pnl == 0.0
    assert manager.state(TradingMode.BACKTEST).realized_pnl == 1000.0


def test_executors_must_check_backend_mode():
    manager = ModeManager()
    with pytest.raises(ModeSwitchError, match='bound to PAPER'):
        manager.assert_mode(TradingMode.PAPER, 'PaperBroker')


def test_live_mode_is_disabled_until_all_gates_pass():
    manager = ModeManager(live_enabled=False)
    with pytest.raises(ModeSwitchError, match='disabled'):
        manager.switch(TradingMode.LIVE, confirmed=True)

    enabled = ModeManager(live_enabled=True)
    with pytest.raises(ModeSwitchError, match='explicit confirmation'):
        enabled.activate_live(
            confirmed=False, broker_connected=True,
            market_data_ok=True, risk_configured=True,
        )
    with pytest.raises(ModeSwitchError, match='required'):
        enabled.activate_live(
            confirmed=True, broker_connected=False,
            market_data_ok=True, risk_configured=True,
        )

    enabled.activate_live(
        confirmed=True, broker_connected=True,
        market_data_ok=True, risk_configured=True,
    )
    assert enabled.live_activated is True

    enabled.deactivate_live()
    assert enabled.live_activated is False
