"""Live trading kill switch with three distinct, non-equivalent actions."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)


@dataclass
class KillSwitchEvent:
    action: str
    timestamp: datetime
    detail: str = ''


class KillSwitch:
    """Emergency controls for live trading.

    1. disable new entries
    2. cancel pending entry orders (never protective exits)
    3. close all open positions (requires separate confirmation)
    """

    def __init__(self):
        self.entries_enabled = True
        self.pending_cancel_requested = False
        self.close_all_requested = False
        self.activated_at: Optional[datetime] = None
        self.events: List[KillSwitchEvent] = []

    def _log(self, action: str, detail: str = '') -> None:
        self.events.append(KillSwitchEvent(action, datetime.now(), detail))
        logger.warning('Kill switch action: %s %s', action, detail)

    def disable_entries(self) -> None:
        self.entries_enabled = False
        self.activated_at = datetime.now()
        self._log('DISABLE_NEW_ENTRIES')

    def request_cancel_pending(self) -> None:
        """Only entry orders; protective exit orders are explicitly preserved."""
        self.pending_cancel_requested = True
        self.entries_enabled = False
        self.activated_at = datetime.now()
        self._log('CANCEL_PENDING_ENTRY_ORDERS', 'Protective exits excluded')

    def request_close_all(self, confirmed: bool) -> None:
        if not confirmed:
            raise PermissionError('Closing all positions requires a separate confirmation')
        self.close_all_requested = True
        self.entries_enabled = False
        self.activated_at = datetime.now()
        self._log('CLOSE_ALL_POSITIONS', 'Explicitly confirmed')

    def re_enable_entries(self, confirmed: bool) -> None:
        if not confirmed:
            raise PermissionError('Re-enabling entries requires explicit confirmation')
        if self.close_all_requested:
            raise PermissionError('Reset the kill switch after close-all before re-enabling')
        self.entries_enabled = True
        self.pending_cancel_requested = False
        self.activated_at = None
        self._log('RE_ENABLE_ENTRIES')

    def reset(self, confirmed: bool) -> None:
        if not confirmed:
            raise PermissionError('Reset requires explicit confirmation')
        self.__init__()

    def status(self) -> Dict[str, Any]:
        return {
            'new_entries': 'ENABLED' if self.entries_enabled else 'DISABLED',
            'pending_entry_cancellation': 'REQUESTED' if self.pending_cancel_requested else 'NO',
            'close_all': 'REQUESTED' if self.close_all_requested else 'NO',
            'activated_at': self.activated_at,
            'events': [e.__dict__ for e in self.events],
        }
