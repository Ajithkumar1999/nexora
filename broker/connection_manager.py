"""Broker connection service.

This is the ONLY module permitted to read the credential vault. It creates
short-lived :class:`BrokerSession` objects and hands them directly to adapters.
Secrets are never returned to callers, placed in session state, or logged.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

from .auth_manager import AuthError, AuthManager
from .base_adapter import (
    AuthenticationError,
    BrokerAdapter,
    BrokerError,
    RateLimitError,
)
from .credential_store import CredentialStore, CredentialStoreError
from .models import (
    AccountProfile,
    BrokerCredentials,
    BrokerName,
    BrokerSession,
    ConnectionState,
    ConnectionStatus,
    ConnectionTestResult,
    HealthState,
    StoredCredentialRecord,
    mask_identifier,
)
from .zerodha.adapter import ZerodhaAdapter, IST

logger = logging.getLogger(__name__)


class BrokerNotImplementedError(Exception):
    """Raised for brokers that do not yet have a real adapter."""


class BrokerConnectionManager:
    """Orchestrates configuration, OAuth, status and connection testing."""

    def __init__(self, credential_store: Optional[CredentialStore] = None,
                 default_exchange: str = 'NSE',
                 default_symbol: str = 'NIFTY 50'):
        self.store = credential_store or CredentialStore()
        self.auth = AuthManager()
        self._adapters: Dict[BrokerName, BrokerAdapter] = {
            BrokerName.ZERODHA: ZerodhaAdapter(),
        }
        self.default_exchange = default_exchange
        self.default_symbol = default_symbol

    # ------------------------------------------------------------- adapters
    def adapter_for(self, broker: BrokerName) -> BrokerAdapter:
        adapter = self._adapters.get(broker)
        if adapter is None:
            raise BrokerNotImplementedError(
                f'{broker.value} adapter is not implemented yet. '
                'Only Zerodha Kite Connect is supported in this release.'
            )
        return adapter

    @staticmethod
    def supported_brokers() -> List[Dict[str, Any]]:
        return [
            {
                'broker': BrokerName.ZERODHA,
                'label': 'Zerodha Kite Connect',
                'available': True,
                'notes': 'Official Kite Connect v3 REST API + OAuth. '
                         'Requires API key, secret and a registered redirect URL.',
            },
            {'broker': BrokerName.ANGEL_ONE, 'label': 'Angel One SmartAPI',
             'available': False, 'notes': 'Adapter planned; not connected in this release.'},
            {'broker': BrokerName.UPSTOX, 'label': 'Upstox',
             'available': False, 'notes': 'Adapter planned; not connected in this release.'},
            {'broker': BrokerName.DHAN, 'label': 'Dhan',
             'available': False, 'notes': 'Adapter planned; not connected in this release.'},
            {'broker': BrokerName.OTHER, 'label': 'Other (future adapter)',
             'available': False, 'notes': 'Implement BrokerAdapter before use.'},
        ]

    # -------------------------------------------------------- configuration
    def save_configuration(self, broker: BrokerName, account_id: str, api_key: str,
                           api_secret: str, redirect_uri: str,
                           client_id: Optional[str] = None) -> None:
        credentials = BrokerCredentials(
            broker=broker,
            account_id=account_id.strip(),
            api_key=api_key.strip(),
            api_secret=api_secret.strip() if api_secret else None,
            redirect_uri=redirect_uri.strip() if redirect_uri else None,
            client_id=client_id.strip() if client_id else None,
        )
        credentials.validate()
        existing = self.store.load(broker, credentials.account_id)
        record = StoredCredentialRecord(
            credentials=credentials,
            access_token=existing.access_token if existing else None,
            refresh_token=existing.refresh_token if existing else None,
            token_obtained_at=existing.token_obtained_at if existing else None,
            token_expires_at=existing.token_expires_at if existing else None,
            profile=existing.profile if existing else None,
        )
        # Saving new API credentials invalidates any previous session.
        if existing and existing.credentials.api_key != credentials.api_key:
            record.access_token = None
            record.token_expires_at = None
        self.store.save(record)

    def has_configuration(self, broker: BrokerName, account_id: str) -> bool:
        return self.store.load(broker, account_id) is not None

    def list_accounts(self) -> List[Tuple[BrokerName, str]]:
        return self.store.list_accounts()

    def delete_credentials(self, broker: BrokerName, account_id: str) -> bool:
        return self.store.delete(broker, account_id)

    # -------------------------------------------------------------- session
    def _record(self, broker: BrokerName, account_id: str) -> StoredCredentialRecord:
        record = self.store.load(broker, account_id)
        if record is None:
            raise AuthError('No saved configuration for this broker account')
        return record

    def _session(self, broker: BrokerName, account_id: str,
                 require_token: bool = True) -> BrokerSession:
        record = self._record(broker, account_id)
        if require_token and not record.access_token:
            raise AuthError('Broker is not connected. Complete the login flow first.')
        return record.session(allow_unauthenticated=not require_token)

    def get_session(self, broker: BrokerName, account_id: str) -> BrokerSession:
        """Return an authenticated session for adapter use only."""
        record = self._record(broker, account_id)
        if not record.access_token:
            raise AuthError('Broker is not connected. Complete the login flow first.')
        if self.auth.is_expired(record):
            raise AuthenticationError('Broker session expired', code='AUTH_EXPIRED')
        return record.session()

    # ------------------------------------------------------------------ auth
    def begin_login(self, broker: BrokerName, account_id: str) -> Tuple[str, str]:
        adapter = self.adapter_for(broker)
        record = self._record(broker, account_id)
        if not record.credentials.redirect_uri:
            raise AuthError('A registered redirect URI is required before connecting')
        session = self._session(broker, account_id, require_token=False)
        return self.auth.begin_login(adapter, session, record.credentials.redirect_uri)

    def complete_login(self, broker: BrokerName, account_id: str,
                       request_token: str, received_state: str,
                       broker_status: Optional[str]) -> ConnectionStatus:
        adapter = self.adapter_for(broker)
        self.auth.verify_callback(broker, account_id, received_state, broker_status)
        record = self._record(broker, account_id)
        # Token exchange is the step that creates the access token; it must be
        # able to build a session from credentials alone.
        session = record.session(allow_unauthenticated=True)
        token, refresh_token, profile = self.auth.exchange_token(adapter, session, request_token)
        record.access_token = token
        record.refresh_token = refresh_token
        record.token_obtained_at = datetime.now(IST)
        record.token_expires_at = self.auth.compute_token_expiry()
        record.profile = profile
        record.updated_at = datetime.now(IST)
        self.store.save(record)
        logger.info('Completed broker login for %s account %s',
                    broker.value, mask_identifier(account_id))
        return self.get_status(broker, account_id)

    def disconnect(self, broker: BrokerName, account_id: str) -> None:
        record = self._record(broker, account_id)
        if record.access_token:
            try:
                self.adapter_for(broker).invalidate_session(record.session())
            except BrokerError:
                logger.info('Broker-side logout failed; local session still cleared')
        record.access_token = None
        record.refresh_token = None
        record.token_expires_at = None
        record.updated_at = datetime.now(IST)
        self.store.save(record)

    # ---------------------------------------------------------------- status
    def get_status(self, broker: BrokerName, account_id: str) -> ConnectionStatus:
        try:
            record = self.store.load(broker, account_id)
        except CredentialStoreError:
            return ConnectionStatus(
                broker=broker, account_id_masked=mask_identifier(account_id),
                state=ConnectionState.CONNECTION_ERROR,
                last_error='Credential vault is unavailable or corrupted',
            )
        status = ConnectionStatus(
            broker=broker,
            account_id_masked=mask_identifier(account_id),
            state=ConnectionState.NOT_CONFIGURED if record is None else ConnectionState.DISCONNECTED,
            configured=record is not None,
            token_expiry=record.token_expires_at if record else None,
        )
        if record is None:
            return status
        if not record.access_token:
            status.last_error = 'Not authenticated. Click Connect Broker.'
            return status
        if self.auth.is_expired(record):
            status.state = ConnectionState.AUTH_EXPIRED
            status.last_error = 'Session expired. Reconnect required.'
            return status
        status.authenticated = True
        status.state = ConnectionState.CONNECTED
        status.last_success = record.token_obtained_at
        return status

    # ---------------------------------------------------------- test connection
    def test_connection(self, broker: BrokerName, account_id: str) -> ConnectionTestResult:
        """Perform real read-only API checks. CONNECTED only on full success."""
        result = ConnectionTestResult(checked_at=datetime.now(IST))
        try:
            session = self.get_session(broker, account_id)
            adapter = self.adapter_for(broker)
            profile = adapter.get_profile(session)
            result.authentication = True
            result.profile = bool(profile.user_id)
            try:
                adapter.get_funds(session)
                adapter.get_positions(session)
                result.funds_and_positions = True
            except BrokerError:
                result.funds_and_positions = False
            try:
                instrument = adapter.resolve_instrument(
                    session, self.default_exchange, self.default_symbol)
                quotes = adapter.get_quote(
                    session, [f'{self.default_exchange}:{instrument["tradingsymbol"]}'])
                result.market_data = bool(quotes)
            except BrokerError:
                result.market_data = False
            result.order_api_permissions = bool(
                set(profile.order_types or []) & {'MARKET', 'LIMIT', 'SL', 'SL-M'}
            )
        except AuthenticationError:
            result.state = ConnectionState.AUTH_EXPIRED
            result.detail = 'Session expired — reconnect required'
            self._mark(broker, account_id, ConnectionState.AUTH_EXPIRED, result.detail)
            return result
        except RateLimitError:
            result.state = ConnectionState.RATE_LIMITED
            result.detail = 'Broker rate limit reached — retry later'
            self._mark(broker, account_id, ConnectionState.RATE_LIMITED, result.detail)
            return result
        except (BrokerError, AuthError, BrokerNotImplementedError) as exc:
            result.state = ConnectionState.CONNECTION_ERROR
            result.detail = str(exc)
            self._mark(broker, account_id, ConnectionState.CONNECTION_ERROR, result.detail)
            return result

        if result.all_ok:
            result.state = ConnectionState.CONNECTED
            result.detail = 'Authentication, profile, market data and order permissions verified'
            self._mark(broker, account_id, ConnectionState.CONNECTED, '', success=True)
        else:
            result.state = ConnectionState.CONNECTION_ERROR
            failed = [k for k, ok in {
                'profile': result.profile,
                'market data': result.market_data,
                'funds/positions': result.funds_and_positions,
                'order permissions': result.order_api_permissions,
            }.items() if not ok]
            result.detail = 'Checks failed: ' + ', '.join(failed)
            self._mark(broker, account_id, ConnectionState.CONNECTION_ERROR, result.detail)
        return result

    def _mark(self, broker: BrokerName, account_id: str, state: ConnectionState,
              error: str, success: bool = False) -> None:
        """Persist non-secret status metadata only."""
        record = self.store.load(broker, account_id)
        if not record:
            return
        if success:
            record.updated_at = datetime.now(IST)
        try:
            self.store.save(record)
        except CredentialStoreError:
            logger.warning('Could not persist connection status metadata')

    # ------------------------------------------------------------ market data
    def fetch_candles(self, broker: BrokerName, account_id: str, interval: str,
                      start: datetime, end: datetime,
                      exchange: Optional[str] = None,
                      symbol: Optional[str] = None):
        """Fetch *real* broker candles. Used by paper trading only."""
        session = self.get_session(broker, account_id)
        adapter = self.adapter_for(broker)
        exch = exchange or self.default_exchange
        sym = symbol or self.default_symbol
        instrument = adapter.resolve_instrument(session, exch, sym)
        return adapter.get_historical_candles(
            session, str(instrument['instrument_token']), interval, start, end)

    def fetch_quote(self, broker: BrokerName, account_id: str,
                    exchange: Optional[str] = None, symbol: Optional[str] = None):
        """Fetch a *real* broker quote. Used by paper trading only."""
        session = self.get_session(broker, account_id)
        adapter = self.adapter_for(broker)
        exch = exchange or self.default_exchange
        sym = symbol or self.default_symbol
        instrument = adapter.resolve_instrument(session, exch, sym)
        quotes = adapter.get_quote(session, [f'{exch}:{instrument["tradingsymbol"]}'])
        key = f'{exch}:{instrument["tradingsymbol"]}'
        return quotes.get(key) or {}
