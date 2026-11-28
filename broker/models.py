"""Shared data models for broker connectivity.

These models are deliberately free of any secret-bearing behaviour. Secrets are
only ever held in :class:`BrokerSession` objects created by the connection
service and passed directly to an adapter; they are never stored in UI state,
logs, or persisted by any other module.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, List, Optional


class TradingMode(str, Enum):
    """The three strictly isolated operating modes."""

    BACKTEST = 'BACKTEST'
    PAPER = 'PAPER'
    LIVE = 'LIVE'

    @property
    def color_label(self) -> str:
        return {
            TradingMode.BACKTEST: ':blue[BACKTEST]',
            TradingMode.PAPER: ':green[PAPER TRADING]',
            TradingMode.LIVE: ':red[LIVE TRADING]',
        }[self]


class BrokerName(str, Enum):
    ZERODHA = 'ZERODHA'
    ANGEL_ONE = 'ANGEL_ONE'
    UPSTOX = 'UPSTOX'
    DHAN = 'DHAN'
    OTHER = 'OTHER'


class ConnectionState(str, Enum):
    NOT_CONFIGURED = 'NOT_CONFIGURED'
    DISCONNECTED = 'DISCONNECTED'
    CONNECTING = 'CONNECTING'
    CONNECTED = 'CONNECTED'
    AUTH_EXPIRED = 'AUTH_EXPIRED'
    CONNECTION_ERROR = 'CONNECTION_ERROR'
    RATE_LIMITED = 'RATE_LIMITED'


class HealthState(str, Enum):
    UNKNOWN = 'UNKNOWN'
    OK = 'OK'
    DEGRADED = 'DEGRADED'
    UNAVAILABLE = 'UNAVAILABLE'


@dataclass
class BrokerCredentials:
    """Non-secret plus secret configuration for one broker account.

    ``api_secret`` is only transiently present when saving configuration. It is
    encrypted at rest and is never returned to the UI once saved.
    """

    broker: BrokerName
    account_id: str
    api_key: str
    api_secret: Optional[str] = None
    redirect_uri: Optional[str] = None
    client_id: Optional[str] = None
    extra: Dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if not isinstance(self.api_key, str) or not self.api_key.strip():
            raise ValueError('API key is required')
        if self.api_secret is not None and not isinstance(self.api_secret, str):
            raise ValueError('Invalid API secret')
        if not self.account_id or not self.account_id.strip():
            raise ValueError('Account identifier is required')
        if len(self.api_key) > 256 or (self.api_secret and len(self.api_secret) > 256):
            raise ValueError('Credential field too long')
        if not isinstance(self.broker, BrokerName):
            raise ValueError('Unknown broker')

    def masked(self) -> Dict[str, str]:
        """Return a safe representation for display."""
        return {
            'broker': self.broker.value,
            'account_id': mask_identifier(self.account_id),
            'api_key': mask_secret(self.api_key),
            'redirect_uri': self.redirect_uri or '',
            'client_id': mask_identifier(self.client_id) if self.client_id else '',
        }


@dataclass
class StoredCredentialRecord:
    """Encrypted-at-rest record, decrypted only inside the connection service."""

    credentials: BrokerCredentials
    access_token: Optional[str] = None
    refresh_token: Optional[str] = None
    token_obtained_at: Optional[datetime] = None
    token_expires_at: Optional[datetime] = None
    profile: Optional['AccountProfile'] = None
    updated_at: Optional[datetime] = None

    def session(self, allow_unauthenticated: bool = False) -> 'BrokerSession':
        """Build an ephemeral session for adapter calls.

        OAuth bootstrap (login URL and token exchange) needs credentials but
        cannot have an access token yet. All market-data and order calls must
        use the default authenticated path.
        """
        if not self.access_token and not allow_unauthenticated:
            raise PermissionError('No active broker session')
        return BrokerSession(
            broker=self.credentials.broker,
            account_id=self.credentials.account_id,
            api_key=self.credentials.api_key,
            api_secret=self.credentials.api_secret,
            access_token=self.access_token or '',
            extra=dict(self.credentials.extra),
        )


@dataclass
class BrokerSession:
    """Short-lived, in-process only. Never serialize or log this object."""

    broker: BrokerName
    account_id: str
    api_key: str
    api_secret: Optional[str]
    access_token: str
    extra: Dict[str, Any] = field(default_factory=dict)

    def __repr__(self) -> str:  # pragma: no cover - defensive
        return f'<BrokerSession broker={self.broker.value} account={mask_identifier(self.account_id)}>'


@dataclass
class AccountProfile:
    user_id: str
    user_name: str = ''
    email: str = ''
    broker: str = ''
    exchanges: List[str] = field(default_factory=list)
    products: List[str] = field(default_factory=list)
    order_types: List[str] = field(default_factory=list)


@dataclass
class ConnectionStatus:
    broker: BrokerName
    account_id_masked: str
    state: ConnectionState
    configured: bool = False
    authenticated: bool = False
    last_success: Optional[datetime] = None
    token_expiry: Optional[datetime] = None
    market_data: HealthState = HealthState.UNKNOWN
    order_api: HealthState = HealthState.UNKNOWN
    funds_api: HealthState = HealthState.UNKNOWN
    last_error: Optional[str] = None
    last_error_code: Optional[str] = None

    def to_display_dict(self) -> Dict[str, Any]:
        return {
            'Broker': self.broker.value,
            'Account': self.account_id_masked,
            'Status': self.state.value,
            'Last successful connection': _fmt(self.last_success),
            'Token / session expiry': _fmt(self.token_expiry),
            'Market data': self.market_data.value,
            'Order API': self.order_api.value,
            'Funds / positions': self.funds_api.value,
            'Authentication': 'OK' if self.authenticated else 'NOT AUTHENTICATED',
            'Last error': self.last_error or '-',
        }


@dataclass
class ConnectionTestResult:
    authentication: bool = False
    profile: bool = False
    market_data: bool = False
    funds_and_positions: bool = False
    order_api_permissions: bool = False
    state: ConnectionState = ConnectionState.CONNECTION_ERROR
    detail: str = ''
    checked_at: Optional[datetime] = None

    @property
    def all_ok(self) -> bool:
        return all([
            self.authentication,
            self.profile,
            self.market_data,
            self.funds_and_positions,
            self.order_api_permissions,
        ])


@dataclass
class Candle:
    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0
    open_interest: float = 0.0

    def as_dict(self) -> Dict[str, Any]:
        return {
            'timestamp': self.timestamp,
            'open': self.open,
            'high': self.high,
            'low': self.low,
            'close': self.close,
            'volume': self.volume,
        }


def mask_secret(value: Optional[str]) -> str:
    """Mask a secret so it can never be displayed in full."""
    if not value:
        return '(not set)'
    value = str(value)
    if len(value) <= 4:
        return '*' * len(value)
    return f'{value[:2]}{"*" * min(8, len(value) - 4)}{value[-2:]}'


def mask_identifier(value: Optional[str]) -> str:
    """Mask an account identifier."""
    if not value:
        return '(not set)'
    value = str(value)
    if len(value) <= 4:
        return '*' * len(value)
    return f'{value[:2]}{"*" * (len(value) - 4)}{value[-2:]}'


def _fmt(value: Optional[datetime]) -> str:
    return value.strftime('%Y-%m-%d %H:%M:%S %Z') if value else '-'
