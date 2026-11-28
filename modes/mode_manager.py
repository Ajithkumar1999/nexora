"""Trading mode state machine with backend-enforced isolation.

A UI selector alone never authorizes execution. Every executor must pass the
active mode from :class:`ModeManager` into :meth:`assert_mode`, and that value
is independent of what the UI happens to display.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from broker.models import TradingMode

logger = logging.getLogger(__name__)


class ModeSwitchError(Exception):
    """Raised when a mode switch is not permitted."""


@dataclass
class ModeState:
    """Per-mode, completely separate account state."""

    mode: TradingMode
    capital: float = 0.0
    positions: Dict[str, Any] = field(default_factory=dict)
    orders: Dict[str, Any] = field(default_factory=dict)
    trades: List[Dict[str, Any]] = field(default_factory=list)
    realized_pnl: float = 0.0

    @property
    def has_active_state(self) -> bool:
        return bool(self.positions or self.orders)


class ModeManager:
    """Owns the active mode and enforces isolation between modes."""

    def __init__(self, live_enabled: bool = False, initial: TradingMode = TradingMode.BACKTEST):
        self._mode = initial
        self._live_enabled = live_enabled
        self._states: Dict[TradingMode, ModeState] = {
            mode: ModeState(mode=mode) for mode in TradingMode
        }
        self._live_activated = False

    @property
    def mode(self) -> TradingMode:
        return self._mode

    @property
    def live_enabled(self) -> bool:
        return self._live_enabled

    @property
    def live_activated(self) -> bool:
        return self._live_activated

    def state(self, mode: Optional[TradingMode] = None) -> ModeState:
        return self._states[mode or self._mode]

    def can_switch(self, target: TradingMode, confirmed: bool) -> Tuple[bool, str]:
        """Return (allowed, reason). No switch is silent."""
        if target == self._mode:
            return True, 'Already active'
        if not confirmed:
            return False, 'Explicit confirmation is required before switching modes.'
        if target == TradingMode.LIVE and not self._live_enabled:
            return False, ('Live trading is disabled. Set NEXORA_LIVE_TRADING_ENABLED=1 '
                           'and complete the live activation flow.')
        # Activation gates order placement (see LiveExecutor._authorize), not
        # the mode display. Selecting LIVE before activation is allowed so the
        # activation checklist can be completed on the Live Trading page.
        current = self._states[self._mode]
        if current.has_active_state:
            return False, ('Close or cancel all active positions and orders in the current '
                           'mode before switching. State is never carried across modes.')
        return True, 'OK'

    def switch(self, target: TradingMode, confirmed: bool) -> TradingMode:
        allowed, reason = self.can_switch(target, confirmed)
        if not allowed:
            raise ModeSwitchError(reason)
        previous = self._mode
        self._mode = target
        logger.info('Trading mode switched from %s to %s', previous.value, target.value)
        return target

    def assert_mode(self, expected: TradingMode, component: str) -> None:
        """Backend guard used by execution components."""
        if self._mode != expected:
            raise ModeSwitchError(
                f'{component} is bound to {expected.value} but active mode is {self._mode.value}'
            )

    def activate_live(self, confirmed: bool, broker_connected: bool,
                      market_data_ok: bool, risk_configured: bool) -> None:
        if not confirmed:
            raise ModeSwitchError('Live activation requires explicit confirmation')
        if not self._live_enabled:
            raise ModeSwitchError('Live trading is disabled by environment configuration')
        if not (broker_connected and market_data_ok and risk_configured):
            raise ModeSwitchError(
                'Broker connection, verified market data and risk configuration are all required'
            )
        self._live_activated = True
        logger.warning('Live trading activation confirmed')

    def deactivate_live(self) -> None:
        self._live_activated = False
        logger.warning('Live trading activation removed')

    def clear_state(self, mode: TradingMode) -> None:
        """Wipe one mode's state without touching any other mode."""
        self._states[mode] = ModeState(mode=mode)
