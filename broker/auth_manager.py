"""Broker OAuth/session lifecycle helpers.

The flow follows the official broker documentation. For Zerodha Kite Connect:

1. build the official login URL with a random CSRF ``state``;
2. broker redirects to the registered URI with ``request_token`` and the echoed
   ``state``;
3. the backend verifies state, then exchanges ``request_token`` + ``api_secret``
   at ``/session/token``;
4. the returned access token is stored encrypted and validated with a profile
   call before the connection is marked CONNECTED.

No token is fabricated and no secret is exposed to the frontend.
"""

from __future__ import annotations

import secrets
from datetime import datetime, timedelta
from typing import Dict, Optional, Tuple
from zoneinfo import ZoneInfo

from .base_adapter import AuthenticationError, BrokerAdapter, BrokerError
from .models import AccountProfile, BrokerName, BrokerSession, StoredCredentialRecord

IST = ZoneInfo('Asia/Kolkata')

# Zerodha access tokens are valid for the trading day and expire before the
# next market open. We use a conservative 05:45 IST next-day cut-off and also
# treat an HTTP 403 as authoritative expiry.
TOKEN_EXPIRY_HOUR = 5
TOKEN_EXPIRY_MINUTE = 45


class AuthError(Exception):
    """Safe, user-presentable authentication failure (no secret contents)."""


class AuthManager:
    """Stateless helpers plus in-memory pending OAuth state."""

    def __init__(self):
        self._pending_states: Dict[str, str] = {}

    @staticmethod
    def _pending_key(broker: BrokerName, account_id: str) -> str:
        return f'{broker.value}::{account_id.strip().upper()}'

    def begin_login(self, adapter: BrokerAdapter, session: BrokerSession,
                    redirect_uri: str) -> Tuple[str, str]:
        state = secrets.token_urlsafe(24)
        self._pending_states[self._pending_key(session.broker, session.account_id)] = state
        try:
            url = adapter.build_login_url(session, redirect_uri, state)
        except BrokerError as exc:
            raise AuthError('Unable to build the broker login URL') from exc
        return url, state

    def verify_callback(self, broker: BrokerName, account_id: str,
                        received_state: Optional[str],
                        broker_status: Optional[str]) -> None:
        expected = self._pending_states.get(self._pending_key(broker, account_id))
        if not expected:
            raise AuthError('No login was started for this account. Click Connect again.')
        if broker_status and broker_status.lower() not in ('success', 'ok', 'true'):
            self._pending_states.pop(self._pending_key(broker, account_id), None)
            raise AuthError('Broker rejected the authorization request')
        if not received_state or not secrets.compare_digest(received_state, expected):
            raise AuthError('Authorization state mismatch. Possible invalid callback; retry login.')
        self._pending_states.pop(self._pending_key(broker, account_id), None)

    @staticmethod
    def exchange_token(adapter: BrokerAdapter, session: BrokerSession,
                       request_token: str) -> Tuple[str, Optional[str], AccountProfile]:
        if not request_token or len(request_token) > 512:
            raise AuthError('Invalid request token received from broker')
        try:
            data = adapter.exchange_request_token(session, request_token)
        except AuthenticationError as exc:
            raise AuthError('Broker rejected the token exchange (session or secret invalid)') from exc
        except BrokerError as exc:
            raise AuthError('Token exchange failed at broker') from exc
        profile_data = data.get('profile', {})
        try:
            profile = AccountProfile(
                user_id=str(profile_data.get('user_id', '')),
                user_name=profile_data.get('user_name', ''),
                email=profile_data.get('email', ''),
                broker=profile_data.get('broker', ''),
                exchanges=list(profile_data.get('exchanges', [])),
                products=list(profile_data.get('products', [])),
                order_types=list(profile_data.get('order_types', [])),
            )
        except (TypeError, ValueError) as exc:
            raise AuthError('Broker returned an invalid profile') from exc
        return data['access_token'], data.get('refresh_token'), profile

    @staticmethod
    def compute_token_expiry(now: Optional[datetime] = None) -> datetime:
        now_ist = (now or datetime.now()).astimezone(IST)
        expiry = (now_ist + timedelta(days=1)).replace(
            hour=TOKEN_EXPIRY_HOUR, minute=TOKEN_EXPIRY_MINUTE, second=0, microsecond=0
        )
        return expiry

    @staticmethod
    def is_expired(record: StoredCredentialRecord,
                   now: Optional[datetime] = None) -> bool:
        if not record.access_token:
            return True
        if record.token_expires_at is None:
            return True
        reference = (now or datetime.now()).astimezone(IST)
        expiry = record.token_expires_at
        if expiry.tzinfo is None:
            expiry = expiry.replace(tzinfo=IST)
        return reference >= expiry
