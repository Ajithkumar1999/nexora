"""Broker connection state, auth and error-mapping tests."""

from __future__ import annotations

from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from broker.auth_manager import AuthError, AuthManager
from broker.base_adapter import AuthenticationError, BrokerError, RateLimitError
from broker.connection_manager import BrokerConnectionManager, BrokerNotImplementedError
from broker.models import BrokerName, ConnectionState

IST = ZoneInfo('Asia/Kolkata')
BROKER = BrokerName.ZERODHA
ACCOUNT = 'TESTACC001'
TOKEN = 'valid-request-token'


def _login(manager):
    _, state = manager.begin_login(BROKER, ACCOUNT)
    return manager.complete_login(BROKER, ACCOUNT, TOKEN, state, 'success')


def test_oauth_flow_marks_connected_only_after_exchange(configured_manager, fake_adapter):
    url, state = configured_manager.begin_login(BROKER, ACCOUNT)
    assert state in url
    assert fake_adapter.login_states[-1] == state

    status = configured_manager.complete_login(
        BROKER, ACCOUNT, TOKEN, state, 'success')

    assert status.state == ConnectionState.CONNECTED
    assert status.authenticated is True
    assert status.token_expiry is not None


def test_callback_state_mismatch_is_rejected(configured_manager):
    configured_manager.begin_login(BROKER, ACCOUNT)
    with pytest.raises(AuthError):
        configured_manager.complete_login(
            BROKER, ACCOUNT, TOKEN, 'wrong-state', 'success')


def test_auth_failure_is_not_fabricated_as_success(configured_manager, fake_adapter):
    configured_manager.begin_login(BROKER, ACCOUNT)
    fake_adapter.exchange_error = AuthenticationError('invalid secret')

    with pytest.raises(AuthError):
        configured_manager.complete_login(
            BROKER, ACCOUNT, TOKEN, fake_adapter.login_states[-1], 'success')


def test_token_expiry_is_detected(configured_manager):
    status = _login(configured_manager)
    assert status.state == ConnectionState.CONNECTED

    record = configured_manager.store.load(BROKER, ACCOUNT)
    record.token_expires_at = datetime.now(IST) - timedelta(minutes=1)
    configured_manager.store.save(record)

    expired = configured_manager.get_status(BROKER, ACCOUNT)
    assert expired.state == ConnectionState.AUTH_EXPIRED
    with pytest.raises(AuthenticationError):
        configured_manager.get_session(BROKER, ACCOUNT)


def test_expiry_boundary_is_deterministic():
    now = datetime(2026, 1, 1, 10, 0, tzinfo=IST)
    expiry = AuthManager.compute_token_expiry(now)
    assert expiry == datetime(2026, 1, 2, 5, 45, tzinfo=IST)
    assert AuthManager.is_expired(
        type('R', (), {'access_token': 'x', 'token_expires_at': expiry})(),
        datetime(2026, 1, 2, 5, 44, tzinfo=IST),
    ) is False
    assert AuthManager.is_expired(
        type('R', (), {'access_token': 'x', 'token_expires_at': expiry})(),
        expiry,
    ) is True


def test_connection_test_verifies_real_capabilities(configured_manager, fake_adapter):
    _login(configured_manager)

    result = configured_manager.test_connection(BROKER, ACCOUNT)
    assert result.all_ok is True
    assert result.state == ConnectionState.CONNECTED

    fake_adapter.quote_error = BrokerError('quote unavailable')
    result = configured_manager.test_connection(BROKER, ACCOUNT)
    assert result.market_data is False
    assert result.state == ConnectionState.CONNECTION_ERROR


def test_authentication_error_maps_to_auth_expired(configured_manager, fake_adapter):
    _login(configured_manager)
    fake_adapter.profile_error = AuthenticationError('403')

    result = configured_manager.test_connection(BROKER, ACCOUNT)
    assert result.state == ConnectionState.AUTH_EXPIRED
    assert 'reconnect' in result.detail.lower()


def test_rate_limit_is_mapped_and_never_treated_as_connected(
        configured_manager, fake_adapter):
    _login(configured_manager)
    fake_adapter.profile_error = RateLimitError('429')

    result = configured_manager.test_connection(BROKER, ACCOUNT)
    assert result.state == ConnectionState.RATE_LIMITED
    assert result.all_ok is False


def test_disconnect_clears_local_session(configured_manager, fake_adapter):
    _login(configured_manager)
    configured_manager.disconnect(BROKER, ACCOUNT)

    assert fake_adapter.invalidate_calls == 1
    assert configured_manager.get_status(BROKER, ACCOUNT).state == ConnectionState.DISCONNECTED
    with pytest.raises(AuthError):
        configured_manager.get_session(BROKER, ACCOUNT)


def test_unimplemented_broker_is_rejected(configured_manager):
    with pytest.raises(BrokerNotImplementedError):
        configured_manager.adapter_for(BrokerName.UPSTOX)
