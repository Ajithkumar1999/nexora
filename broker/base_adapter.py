"""Abstract broker adapter.

Every adapter implements this interface using the broker's *official* API.
No adapter may fabricate data, success, or orders. Live order methods are only
meaningful on adapters that declare ``supports_order_placement = True``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any, Dict, List, Optional

from .models import AccountProfile, BrokerName, BrokerSession, Candle


class BrokerError(Exception):
    """Base error for broker API failures."""

    def __init__(self, message: str, code: Optional[str] = None,
                 status_code: Optional[int] = None):
        super().__init__(message)
        self.code = code
        self.status_code = status_code


class AuthenticationError(BrokerError):
    """Session invalid or expired (HTTP 403)."""


class RateLimitError(BrokerError):
    """Broker rate limit reached (HTTP 429)."""


class BrokerAdapter(ABC):
    """Contract implemented by each broker integration."""

    broker: BrokerName
    supports_order_placement: bool = False
    supports_refresh_token: bool = False
    supports_websocket: bool = False

    # ------------------------------------------------------------------ auth
    @abstractmethod
    def build_login_url(self, session: BrokerSession, redirect_uri: str,
                        state: str) -> str:
        """Return the official broker authorization URL, with CSRF state."""

    @abstractmethod
    def exchange_request_token(self, session: BrokerSession,
                               request_token: str) -> Dict[str, Any]:
        """Exchange a one-time request token for an access token."""

    @abstractmethod
    def get_profile(self, session: BrokerSession) -> AccountProfile:
        """Fetch the authenticated account profile."""

    @abstractmethod
    def invalidate_session(self, session: BrokerSession) -> bool:
        """Invalidate the access token server-side."""

    # ------------------------------------------------------------ data reads
    @abstractmethod
    def resolve_instrument(self, session: BrokerSession, exchange: str,
                           tradingsymbol: str) -> Dict[str, Any]:
        """Resolve a tradingsymbol to broker instrument metadata."""

    @abstractmethod
    def get_quote(self, session: BrokerSession, instruments: List[str]) -> Dict[str, Any]:
        """Fetch real market quotes for broker instrument keys."""

    @abstractmethod
    def get_historical_candles(self, session: BrokerSession, instrument_token: str,
                               interval: str, start: datetime,
                               end: datetime) -> List[Candle]:
        """Fetch real OHLCV candles from the broker."""

    @abstractmethod
    def get_funds(self, session: BrokerSession) -> Dict[str, Any]:
        """Fetch real funds/margin data."""

    @abstractmethod
    def get_positions(self, session: BrokerSession) -> List[Dict[str, Any]]:
        """Fetch actual broker positions."""

    @abstractmethod
    def get_orders(self, session: BrokerSession) -> List[Dict[str, Any]]:
        """Fetch actual broker orders for the day."""

    @abstractmethod
    def get_trades(self, session: BrokerSession) -> List[Dict[str, Any]]:
        """Fetch actual broker trades for the day."""

    # ---------------------------------------------------------- order writes
    def place_order(self, session: BrokerSession, order: Dict[str, Any]) -> Dict[str, Any]:
        raise NotImplementedError(f'{self.broker.value} does not support order placement')

    def modify_order(self, session: BrokerSession, order_id: str,
                     changes: Dict[str, Any]) -> Dict[str, Any]:
        raise NotImplementedError(f'{self.broker.value} does not support order modification')

    def cancel_order(self, session: BrokerSession, order_id: str,
                     variety: str = 'regular') -> Dict[str, Any]:
        raise NotImplementedError(f'{self.broker.value} does not support order cancellation')
