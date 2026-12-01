"""Encrypt locked result cards so one cached response serves every caller.

Each render gets a random key id. Its AES-256-GCM key is derived from
RESULT_KEY_SECRET, so the key endpoint can rebuild it without storage.
"""

import base64
import binascii
import hashlib
import hmac
import os
import secrets
from typing import NewType

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

ResultKeyId = NewType("ResultKeyId", str)

RESULT_KEY_SECRET = os.getenv("RESULT_KEY_SECRET", "")
RESULT_KEY_SECRET_MIN_LENGTH = 32
_KEY_ID_BYTES = 16
_NONCE_BYTES = 12
_KEY_LABEL = b"classifast-result-key-v1:"


def require_result_key_secret() -> None:
    """Fail startup when sealed results could not be decrypted later.

    Cached fragments live for 7 days, so a random fallback key would strand
    every sealed card after a restart.
    """
    if len(RESULT_KEY_SECRET) < RESULT_KEY_SECRET_MIN_LENGTH:
        raise RuntimeError(
            "RESULT_LOCK_ENABLED=1 requires RESULT_KEY_SECRET with at least "
            f"{RESULT_KEY_SECRET_MIN_LENGTH} characters"
        )


def parse_result_key_id(raw: str) -> ResultKeyId | None:
    """Accept only the unpadded base64url encoding of 16 bytes."""
    if len(raw) != 22:
        return None
    try:
        decoded = base64.urlsafe_b64decode(raw + "==")
    except (binascii.Error, ValueError):
        return None
    if base64.urlsafe_b64encode(decoded).rstrip(b"=").decode("ascii") != raw:
        return None
    return ResultKeyId(raw)


def derive_result_key(key_id: ResultKeyId) -> bytes:
    return hmac.new(
        RESULT_KEY_SECRET.encode(),
        _KEY_LABEL + key_id.encode("ascii"),
        hashlib.sha256,
    ).digest()


class ResultSeal:
    """One render's key. Every card sealed by it opens with the same key."""

    def __init__(self) -> None:
        self.key_id = ResultKeyId(
            base64.urlsafe_b64encode(secrets.token_bytes(_KEY_ID_BYTES))
            .rstrip(b"=")
            .decode("ascii")
        )
        self._aead = AESGCM(derive_result_key(self.key_id))

    def seal(self, html: str) -> str:
        """Return base64 of nonce || ciphertext || tag."""
        nonce = secrets.token_bytes(_NONCE_BYTES)
        sealed = self._aead.encrypt(nonce, html.encode(), None)
        return base64.b64encode(nonce + sealed).decode("ascii")
