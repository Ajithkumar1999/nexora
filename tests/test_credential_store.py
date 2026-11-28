"""Encrypted credential storage tests."""

from __future__ import annotations

import pytest

from broker.credential_store import CredentialStore, CredentialStoreError
from broker.models import (
    BrokerCredentials,
    BrokerName,
    StoredCredentialRecord,
    mask_secret,
)


def _record(account_id: str, secret: str = 'super-secret-value'):
    return StoredCredentialRecord(
        credentials=BrokerCredentials(
            broker=BrokerName.ZERODHA,
            account_id=account_id,
            api_key='test-api-key',
            api_secret=secret,
            redirect_uri='https://localhost/callback',
            client_id=account_id,
        ),
        access_token='token-abc-123',
    )


def test_encrypted_roundtrip_has_no_plaintext(store, isolated_key):
    store.save(_record('ACC001'))

    loaded = store.load(BrokerName.ZERODHA, 'ACC001')
    assert loaded is not None
    assert loaded.credentials.api_secret == 'super-secret-value'
    assert loaded.access_token == 'token-abc-123'

    blob = isolated_key.read_bytes()
    assert b'super-secret-value' not in blob
    assert b'token-abc-123' not in blob
    assert b'test-api-key' not in blob


def test_missing_encryption_key_fails_closed(monkeypatch, tmp_path):
    monkeypatch.delenv('NEXORA_ENCRYPTION_KEY', raising=False)
    monkeypatch.setenv('NEXORA_KEY_FILE', str(tmp_path / 'missing.key'))
    monkeypatch.setenv('NEXORA_CREDENTIAL_FILE', str(tmp_path / 'vault.enc'))

    with pytest.raises(CredentialStoreError):
        CredentialStore()

    assert not (tmp_path / 'vault.enc').exists()


def test_corrupted_vault_fails_closed(store, isolated_key):
    store.save(_record('ACC001'))
    isolated_key.write_bytes(b'not-a-fernet-token')

    with pytest.raises(CredentialStoreError):
        store.load(BrokerName.ZERODHA, 'ACC001')


def test_credentials_are_separate_per_broker_and_account(store):
    store.save(_record('ACC001'))
    store.save(_record('ACC002'))

    accounts = store.list_accounts()
    assert accounts == [(BrokerName.ZERODHA, 'ACC001'),
                        (BrokerName.ZERODHA, 'ACC002')]

    assert store.delete(BrokerName.ZERODHA, 'ACC001') is True
    assert store.load(BrokerName.ZERODHA, 'ACC001') is None
    assert store.load(BrokerName.ZERODHA, 'ACC002') is not None

    store.save(_record('ACC001'))
    store.delete_all()
    assert not store.credential_path.exists()


def test_credential_validation_and_masking():
    with pytest.raises(ValueError):
        BrokerCredentials(
            broker=BrokerName.ZERODHA, account_id='ACC001', api_key=''
        ).validate()

    masked = BrokerCredentials(
        broker=BrokerName.ZERODHA, account_id='ACC001', api_key='abcdef123456'
    ).masked()
    assert 'abcdef123456' not in str(masked)
    assert mask_secret(None) == '(not set)'
    assert mask_secret('abcd') == '****'
