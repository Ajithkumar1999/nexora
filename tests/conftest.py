"""Shared pytest fixtures for NIFTY PA-5 broker/execution tests."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from cryptography.fernet import Fernet

import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from broker.connection_manager import BrokerConnectionManager
from broker.credential_store import CredentialStore


@pytest.fixture
def isolated_key(monkeypatch, tmp_path):
    """Use a throwaway Fernet key and vault outside the user's home."""
    monkeypatch.delenv('NEXORA_KEY_FILE', raising=False)
    monkeypatch.setenv('NEXORA_ENCRYPTION_KEY', Fernet.generate_key().decode())
    monkeypatch.setenv('NEXORA_CREDENTIAL_FILE', str(tmp_path / 'vault.enc'))
    return tmp_path / 'vault.enc'


@pytest.fixture
def store(isolated_key):
    return CredentialStore()


@pytest.fixture
def fake_adapter():
    from tests.fakes import FakeAdapter
    return FakeAdapter()


@pytest.fixture
def configured_manager(isolated_key, fake_adapter):
    """Manager with encrypted saved config and a fake, non-network adapter."""
    manager = BrokerConnectionManager(CredentialStore())
    manager.save_configuration(
        manager_adapter_broker(), 'TESTACC001', 'test-api-key',
        'test-api-secret', 'https://localhost/callback', 'TESTACC001',
    )
    manager._adapters[manager_adapter_broker()] = fake_adapter
    return manager


def manager_adapter_broker():
    from broker.models import BrokerName
    return BrokerName.ZERODHA
