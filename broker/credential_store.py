"""Encrypted credential storage at rest.

Security properties
-------------------
* Fernet (AES-128-CBC + HMAC-SHA256) authenticated encryption.
* The key is NEVER stored with the encrypted credentials:
  1. ``NEXORA_ENCRYPTION_KEY`` environment variable, or
  2. a key file at ``NEXORA_KEY_FILE`` (default ``~/.nexora/keys/fernet.key``),
     while credentials live in ``~/.nexora/vault/credentials.enc``.
* If no key is available the store raises ``CredentialStoreError``. It never
  falls back to plaintext.
* Only :class:`~broker.connection_manager.BrokerConnectionManager` should use
  this class. No secret is ever logged or returned to a UI widget.

Local development setup: call ``initialize_local_key()`` once, or export a
Fernet key generated with ``python -c "from cryptography.fernet import Fernet;
print(Fernet.generate_key().decode())"``.
"""

from __future__ import annotations

import json
import logging
import os
import secrets
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from cryptography.fernet import Fernet, InvalidToken

from .models import (
    AccountProfile,
    BrokerCredentials,
    BrokerName,
    StoredCredentialRecord,
    mask_identifier,
)

logger = logging.getLogger(__name__)

DEFAULT_KEY_PATH = Path.home() / '.nexora' / 'keys' / 'fernet.key'
DEFAULT_CREDENTIAL_PATH = Path.home() / '.nexora' / 'vault' / 'credentials.enc'


class CredentialStoreError(Exception):
    """Raised for any credential storage failure (always fail closed)."""


class CredentialStore:
    """Fernet-backed encrypted store for broker credentials and tokens."""

    def __init__(self, key: Optional[str] = None,
                 credential_path: Optional[Path] = None):
        self._key_path = Path(os.environ.get('NEXORA_KEY_FILE', str(DEFAULT_KEY_PATH))).expanduser()
        self._credential_path = Path(
            os.environ.get('NEXORA_CREDENTIAL_FILE', str(DEFAULT_CREDENTIAL_PATH))
        ).expanduser()

        resolved_key = key or os.environ.get('NEXORA_ENCRYPTION_KEY')
        if resolved_key:
            self._fernet = self._make_fernet(resolved_key)
            self._uses_env_key = True
        elif self._key_path.exists():
            raw = self._key_path.read_bytes().strip().decode('ascii')
            self._fernet = self._make_fernet(raw)
            self._uses_env_key = False
        else:
            raise CredentialStoreError(
                'Encryption key is missing. Set NEXORA_ENCRYPTION_KEY or call '
                'initialize_local_key() once. Plaintext storage is never used.'
            )

    @staticmethod
    def _make_fernet(key: str) -> Fernet:
        try:
            return Fernet(key.encode('ascii') if isinstance(key, str) else key)
        except (ValueError, TypeError) as exc:
            raise CredentialStoreError('Invalid encryption key format') from exc

    # ---------------------------------------------------------- key lifecycle
    @classmethod
    def initialize_local_key(cls, key_path: Optional[Path] = None) -> Path:
        """Create a local encryption key file outside the credential store.

        This is an explicit operator action. The key file is created with the
        strictest permissions the OS permits and must be excluded from Git.
        """
        path = Path(key_path or os.environ.get('NEXORA_KEY_FILE', str(DEFAULT_KEY_PATH))).expanduser()
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():
            raise CredentialStoreError('Encryption key already exists; refusing to overwrite it')
        key = Fernet.generate_key()
        fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, 'wb') as handle:
            handle.write(key)
            handle.flush()
            os.fsync(handle.fileno())
        try:
            os.chmod(path, 0o600)
        except OSError:  # pragma: no cover - Windows may ignore POSIX mode
            pass
        logger.info('Created local encryption key at %s', path)
        return path

    @classmethod
    def key_is_available(cls) -> bool:
        return bool(os.environ.get('NEXORA_ENCRYPTION_KEY')) or \
            Path(os.environ.get('NEXORA_KEY_FILE', str(DEFAULT_KEY_PATH))).expanduser().exists()

    # -------------------------------------------------------------- internals
    def _read_all(self) -> Dict[str, dict]:
        if not self._credential_path.exists():
            return {}
        try:
            ciphertext = self._credential_path.read_bytes()
            plaintext = self._fernet.decrypt(ciphertext)
            payload = json.loads(plaintext.decode('utf-8'))
        except InvalidToken as exc:
            raise CredentialStoreError('Credential vault failed authentication; data may be corrupt') from exc
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            raise CredentialStoreError('Unable to read credential vault') from exc
        return payload if isinstance(payload, dict) else {}

    def _write_all(self, payload: Dict[str, dict]) -> None:
        self._credential_path.parent.mkdir(parents=True, exist_ok=True)
        plaintext = json.dumps(payload, separators=(',', ':')).encode('utf-8')
        ciphertext = self._fernet.encrypt(plaintext)
        temp_path = self._credential_path.with_suffix('.tmp')
        with open(temp_path, 'wb') as handle:
            handle.write(ciphertext)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, self._credential_path)
        try:
            os.chmod(self._credential_path, 0o600)
        except OSError:  # pragma: no cover
            pass

    @staticmethod
    def _key(broker: BrokerName, account_id: str) -> str:
        return f'{broker.value}::{account_id.strip().upper()}'

    # ------------------------------------------------------------ public API
    @staticmethod
    def _dt(value: Optional[str]) -> Optional[datetime]:
        return datetime.fromisoformat(value) if value else None

    def load(self, broker: BrokerName, account_id: str) -> Optional[StoredCredentialRecord]:
        raw = self._read_all().get(self._key(broker, account_id))
        if not raw:
            return None
        cred_raw = raw['credentials']
        credentials = BrokerCredentials(
            broker=BrokerName(cred_raw['broker']),
            account_id=cred_raw['account_id'],
            api_key=cred_raw['api_key'],
            api_secret=cred_raw.get('api_secret'),
            redirect_uri=cred_raw.get('redirect_uri'),
            client_id=cred_raw.get('client_id'),
            extra=cred_raw.get('extra', {}),
        )
        profile_raw = raw.get('profile')
        profile = None
        if profile_raw:
            profile = AccountProfile(
                user_id=profile_raw.get('user_id', ''),
                user_name=profile_raw.get('user_name', ''),
                email=profile_raw.get('email', ''),
                broker=profile_raw.get('broker', ''),
                exchanges=profile_raw.get('exchanges', []),
                products=profile_raw.get('products', []),
                order_types=profile_raw.get('order_types', []),
            )
        return StoredCredentialRecord(
            credentials=credentials,
            access_token=raw.get('access_token'),
            refresh_token=raw.get('refresh_token'),
            token_obtained_at=self._dt(raw.get('token_obtained_at')),
            token_expires_at=self._dt(raw.get('token_expires_at')),
            profile=profile,
            updated_at=self._dt(raw.get('updated_at')),
        )

    def save(self, record: StoredCredentialRecord) -> None:
        record.credentials.validate()
        all_records = self._read_all()
        credentials = record.credentials
        all_records[self._key(credentials.broker, credentials.account_id)] = {
            'credentials': {
                'broker': credentials.broker.value,
                'account_id': credentials.account_id,
                'api_key': credentials.api_key,
                'api_secret': credentials.api_secret,
                'redirect_uri': credentials.redirect_uri,
                'client_id': credentials.client_id,
                'extra': credentials.extra,
            },
            'access_token': record.access_token,
            'refresh_token': record.refresh_token,
            'token_obtained_at': record.token_obtained_at.isoformat() if record.token_obtained_at else None,
            'token_expires_at': record.token_expires_at.isoformat() if record.token_expires_at else None,
            'profile': {
                'user_id': record.profile.user_id,
                'user_name': record.profile.user_name,
                'email': record.profile.email,
                'broker': record.profile.broker,
                'exchanges': record.profile.exchanges,
                'products': record.profile.products,
                'order_types': record.profile.order_types,
            } if record.profile else None,
            'updated_at': datetime.now().isoformat(),
        }
        self._write_all(all_records)
        logger.info('Saved encrypted credentials for %s account %s',
                    credentials.broker.value, mask_identifier(credentials.account_id))

    def delete(self, broker: BrokerName, account_id: str) -> bool:
        all_records = self._read_all()
        key = self._key(broker, account_id)
        if key not in all_records:
            return False
        del all_records[key]
        self._write_all(all_records)
        logger.info('Deleted stored credentials for %s account %s',
                    broker.value, mask_identifier(account_id))
        return True

    def delete_all(self) -> None:
        """Securely remove the entire vault (overwrite before unlink)."""
        if not self._credential_path.exists():
            return
        size = self._credential_path.stat().st_size
        with open(self._credential_path, 'wb') as handle:
            handle.write(secrets.token_bytes(max(size, 4096)))
            handle.flush()
            os.fsync(handle.fileno())
        self._credential_path.unlink()
        logger.info('Securely deleted credential vault')

    def list_accounts(self) -> List[Tuple[BrokerName, str]]:
        result = []
        for composite in self._read_all().keys():
            if '::' in composite:
                broker, account = composite.split('::', 1)
                try:
                    result.append((BrokerName(broker), account))
                except ValueError:
                    continue
        return result

    @property
    def credential_path(self) -> Path:
        return self._credential_path
