"""Deterministic fake broker adapter used only by unit tests.

No method here reaches a network. It exists to exercise state transitions,
error mapping and gating without real credentials or real orders.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional

from broker.base_adapter import (
    AuthenticationError,
    BrokerAdapter,
    BrokerError,
    RateLimitError,
)
from broker.models import AccountProfile, BrokerName, BrokerSession, Candle


class FakeAdapter(BrokerAdapter):
    broker = BrokerName.ZERODHA
    supports_order_placement = True
    supports_refresh_token = True

    def __init__(self):
        self.login_states: List[str] = []
        self.invalidate_calls = 0
        self.placed_orders: List[Dict[str, Any]] = []
        self.modifications: List[Dict[str, Any]] = []
        self.cancelled: List[str] = []
        self.orders: List[Dict[str, Any]] = []
        self.positions: List[Dict[str, Any]] = []
        self.profile_error: Optional[Exception] = None
        self.exchange_error: Optional[Exception] = None
        self.quote_error: Optional[Exception] = None

    # ------------------------------------------------------------------ auth
    def build_login_url(self, session: BrokerSession, redirect_uri: str,
                        state: str) -> str:
        self.login_states.append(state)
        return f'https://login.example/connect?state={state}&redirect={redirect_uri}'

    def exchange_request_token(self, session: BrokerSession,
                               request_token: str) -> Dict[str, Any]:
        if self.exchange_error:
            raise self.exchange_error
        if request_token != 'valid-request-token':
            raise AuthenticationError('Invalid request token')
        return {
            'access_token': 'fake-access-token',
            'refresh_token': None,
            'user_id': 'TESTACC001',
            'profile': self.get_profile_dict(),
        }

    @staticmethod
    def get_profile_dict() -> Dict[str, Any]:
        return {
            'user_id': 'TESTACC001',
            'user_name': 'Test User',
            'email': 'test@example.com',
            'broker': 'Zerodha',
            'exchanges': ['NSE', 'BSE'],
            'products': ['MIS', 'CNC'],
            'order_types': ['MARKET', 'LIMIT', 'SL', 'SL-M'],
        }

    def get_profile(self, session: BrokerSession) -> AccountProfile:
        if self.profile_error:
            raise self.profile_error
        data = self.get_profile_dict()
        return AccountProfile(**data)

    def invalidate_session(self, session: BrokerSession) -> bool:
        self.invalidate_calls += 1
        return True

    # ------------------------------------------------------------ market data
    def resolve_instrument(self, session: BrokerSession, exchange: str,
                           tradingsymbol: str) -> Dict[str, Any]:
        return {
            'instrument_token': 12345,
            'tradingsymbol': tradingsymbol,
            'exchange': exchange,
        }

    def get_quote(self, session: BrokerSession, instruments: List[str]) -> Dict[str, Any]:
        if self.quote_error:
            raise self.quote_error
        return {key: {'last_price': 25000.0, 'volume': 1000} for key in instruments}

    def get_historical_candles(self, session: BrokerSession, instrument_token: str,
                               interval: str, start: datetime,
                               end: datetime) -> List[Candle]:
        return [Candle(datetime(2026, 1, 1, 10, 0), 100, 101, 99, 100.5, 1000)]

    def get_funds(self, session: BrokerSession) -> Dict[str, Any]:
        return {'equity': {'available': {'cash': 100000.0}}}

    def get_positions(self, session: BrokerSession) -> List[Dict[str, Any]]:
        return list(self.positions)

    def get_orders(self, session: BrokerSession) -> List[Dict[str, Any]]:
        return list(self.orders)

    def get_trades(self, session: BrokerSession) -> List[Dict[str, Any]]:
        return []

    # ----------------------------------------------------------- order writes
    def place_order(self, session: BrokerSession, order: Dict[str, Any]) -> Dict[str, Any]:
        self.placed_orders.append(dict(order))
        return {'order_id': 'BROKER-ORDER-1'}

    def modify_order(self, session: BrokerSession, order_id: str,
                     changes: Dict[str, Any]) -> Dict[str, Any]:
        self.modifications.append({'order_id': order_id, **changes})
        return {'order_id': order_id}

    def cancel_order(self, session: BrokerSession, order_id: str,
                     variety: str = 'regular') -> Dict[str, Any]:
        self.cancelled.append(order_id)
        return {'order_id': order_id}
