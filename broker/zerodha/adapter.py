"""Real Zerodha Kite Connect v3 adapter.

Implements the documented OAuth handshake and REST APIs using Zerodha's
official ``kiteconnect`` SDK. No request token, access token, or API secret is
logged, persisted here, or sent to the frontend.

Reference: https://kite.trade/docs/connect/v3/
"""

from __future__ import annotations

import logging
from datetime import date, datetime, timedelta
from typing import Any, Dict, List, Optional
from urllib.parse import urlencode

from kiteconnect import KiteConnect
from kiteconnect.exceptions import KiteException
from zoneinfo import ZoneInfo

from ..base_adapter import (
    AuthenticationError,
    BrokerAdapter,
    BrokerError,
    RateLimitError,
)
from ..models import AccountProfile, BrokerName, BrokerSession, Candle

logger = logging.getLogger(__name__)

IST = ZoneInfo('Asia/Kolkata')
INTERVALS = {'1m': 'minute', '3m': '3minute', '5m': '5minute',
             '10m': '10minute', '15m': '15minute', '30m': '30minute',
             '60m': '60minute', '1h': '60minute', '1d': 'day'}


class ZerodhaAdapter(BrokerAdapter):
    """Adapter backed by the official Kite Connect REST API."""

    broker = BrokerName.ZERODHA
    supports_order_placement = True
    supports_refresh_token = True
    supports_websocket = True

    def __init__(self):
        self._instruments_cache: Dict[str, tuple[date, List[dict]]] = {}

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def _client(session: BrokerSession) -> KiteConnect:
        kite = KiteConnect(api_key=session.api_key)
        kite.set_access_token(session.access_token)
        return kite

    @staticmethod
    def _translate(exc: Exception) -> BrokerError:
        """Map SDK exceptions without ever logging authentication payloads."""
        status = getattr(exc, 'status_code', None) or getattr(exc, 'code', None)
        message = type(exc).__name__
        if status == 403 or 'TokenException' in type(exc).__name__:
            return AuthenticationError('Broker session expired or invalid', code='AUTH_EXPIRED', status_code=403)
        if status == 429:
            return RateLimitError('Broker rate limit reached', code='RATE_LIMITED', status_code=429)
        return BrokerError(f'Broker API error ({message})', code=str(status) if status else None,
                           status_code=status)

    def _call(self, func, *args, **kwargs):
        try:
            return func(*args, **kwargs)
        except KiteException as exc:
            raise self._translate(exc) from None
        except Exception as exc:  # network/transport errors
            raise BrokerError(f'Broker request failed ({type(exc).__name__})') from None

    # ------------------------------------------------------------------- auth
    def build_login_url(self, session: BrokerSession, redirect_uri: str, state: str) -> str:
        """Build the official login URL with a CSRF state echoed back to us."""
        kite = KiteConnect(api_key=session.api_key)
        base = kite.login_url()
        separator = '&' if '?' in base else '?'
        # `redirect_params` carries a URL-encoded query string back to our
        # registered redirect URL, per Zerodha's documented login flow.
        redirect_params = urlencode({'state': state})
        return f'{base}{separator}{urlencode({"redirect_params": redirect_params})}'

    def exchange_request_token(self, session: BrokerSession,
                               request_token: str) -> Dict[str, Any]:
        """POST request_token + api_secret to /session/token (server-side)."""
        if not session.api_secret:
            raise AuthenticationError('API secret is not configured', code='MISSING_SECRET')
        kite = KiteConnect(api_key=session.api_key)
        data = self._call(kite.generate_session, request_token, session.api_secret)
        if not isinstance(data, dict) or not data.get('access_token'):
            raise AuthenticationError('Broker did not return an access token', code='NO_TOKEN')
        return {
            'access_token': data['access_token'],
            'refresh_token': data.get('refresh_token') or None,
            'user_id': data.get('user_id', ''),
            'profile': {
                'user_id': data.get('user_id', ''),
                'user_name': data.get('user_name', ''),
                'email': data.get('email', ''),
                'broker': data.get('broker', ''),
                'exchanges': data.get('exchanges', []),
                'products': data.get('products', []),
                'order_types': data.get('order_types', []),
            },
        }

    def get_profile(self, session: BrokerSession) -> AccountProfile:
        data = self._call(self._client(session).profile)
        return AccountProfile(
            user_id=str(data.get('user_id', '')),
            user_name=data.get('user_name', ''),
            email=data.get('email', ''),
            broker=data.get('broker', ''),
            exchanges=list(data.get('exchanges', [])),
            products=list(data.get('products', [])),
            order_types=list(data.get('order_types', [])),
        )

    def invalidate_session(self, session: BrokerSession) -> bool:
        try:
            self._call(self._client(session).invalidate_access_token)
            return True
        except BrokerError:
            return False

    # ------------------------------------------------------------ market data
    def resolve_instrument(self, session: BrokerSession, exchange: str,
                           tradingsymbol: str) -> Dict[str, Any]:
        cache_key = exchange.upper()
        cached = self._instruments_cache.get(cache_key)
        today = datetime.now(IST).date()
        if not cached or cached[0] != today:
            instruments = self._call(self._client(session).instruments, cache_key)
            cached = (today, list(instruments))
            self._instruments_cache[cache_key] = cached
        target = tradingsymbol.strip().upper()
        for item in cached[1]:
            if str(item.get('tradingsymbol', '')).strip().upper() == target:
                return dict(item)
        for item in cached[1]:
            if str(item.get('name', '')).strip().upper() == target:
                return dict(item)
        raise BrokerError(f'Instrument {exchange}:{tradingsymbol} not found at broker')

    def get_quote(self, session: BrokerSession, instruments: List[str]) -> Dict[str, Any]:
        if not instruments:
            return {}
        return self._call(self._client(session).quote, *instruments)

    def get_historical_candles(self, session: BrokerSession, instrument_token: str,
                               interval: str, start: datetime,
                               end: datetime) -> List[Candle]:
        kite_interval = INTERVALS.get(interval, interval)
        rows = self._call(
            self._client(session).historical_data,
            int(instrument_token), start, end, kite_interval, False, False,
        )
        candles: List[Candle] = []
        for row in rows or []:
            try:
                ts = datetime.fromisoformat(str(row[0]))
                if ts.tzinfo is None:
                    ts = ts.replace(tzinfo=IST)
                candles.append(Candle(
                    timestamp=ts.astimezone(IST),
                    open=float(row[1]), high=float(row[2]), low=float(row[3]),
                    close=float(row[4]), volume=float(row[5]),
                    open_interest=float(row[6]) if len(row) > 6 else 0.0,
                ))
            except (ValueError, IndexError, TypeError):
                continue
        return candles

    def get_funds(self, session: BrokerSession) -> Dict[str, Any]:
        return self._call(self._client(session).margins)

    def get_positions(self, session: BrokerSession) -> List[Dict[str, Any]]:
        data = self._call(self._client(session).positions) or {}
        return list(data.get('net', []))

    def get_orders(self, session: BrokerSession) -> List[Dict[str, Any]]:
        return list(self._call(self._client(session).orders) or [])

    def get_trades(self, session: BrokerSession) -> List[Dict[str, Any]]:
        return list(self._call(self._client(session).trades) or [])

    # ----------------------------------------------------------- live orders
    def place_order(self, session: BrokerSession, order: Dict[str, Any]) -> Dict[str, Any]:
        client = self._client(session)
        args = dict(
            variety=order.get('variety', 'regular'),
            exchange=order['exchange'],
            tradingsymbol=order['tradingsymbol'],
            transaction_type=order['transaction_type'],
            quantity=int(order['quantity']),
            product=order.get('product', 'MIS'),
            order_type=order.get('order_type', 'LIMIT'),
            price=order.get('price'),
            trigger_price=order.get('trigger_price'),
            validity=order.get('validity', 'DAY'),
            tag=str(order.get('tag', 'NEXORA'))[:20],
            market_protection=order.get('market_protection', -1),
        )
        result = self._call(client.place_order, **args)
        return result if isinstance(result, dict) else {'order_id': str(result)}

    def modify_order(self, session: BrokerSession, order_id: str,
                     changes: Dict[str, Any]) -> Dict[str, Any]:
        args = dict(variety=changes.pop('variety', 'regular'), order_id=order_id)
        allowed = {'quantity', 'price', 'order_type', 'trigger_price', 'validity',
                   'disclosed_quantity', 'market_protection'}
        args.update({k: v for k, v in changes.items() if k in allowed})
        return self._call(self._client(session).modify_order, **args)

    def cancel_order(self, session: BrokerSession, order_id: str,
                     variety: str = 'regular') -> Dict[str, Any]:
        return self._call(self._client(session).cancel_order, variety, order_id)
