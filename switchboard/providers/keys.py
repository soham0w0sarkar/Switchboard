"""Encrypted BYOK provider key storage (Fernet)."""

from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from cryptography.fernet import Fernet, InvalidToken

logger = logging.getLogger(__name__)

ProviderName = Literal["openai", "anthropic", "gemini", "deepseek"]
PROVIDERS: tuple[ProviderName, ...] = ("openai", "anthropic", "gemini", "deepseek")

DEFAULT_STORE = Path("data/providers/keys.json")


@dataclass(slots=True)
class ProviderRecord:
    provider: ProviderName
    api_key_encrypted: str
    created_at: str
    fingerprint: str


def _derive_fernet(secret: str) -> Fernet:
    digest = hashlib.sha256(secret.encode("utf-8")).digest()
    return Fernet(base64.urlsafe_b64encode(digest))


def resolve_fernet_key() -> str:
    secret = os.environ.get("SWITCHBOARD_FERNET_KEY") or os.environ.get(
        "SWITCHBOARD_SECRET_KEY"
    )
    if not secret:
        # Local demo fallback — never use this for production deployments.
        secret = "switchboard-local-dev-only-change-me"
        logger.warning("Using insecure local Fernet fallback; set SWITCHBOARD_FERNET_KEY")
    return secret


def mask_key(raw: str) -> str:
    text = raw.strip()
    if len(text) <= 8:
        return "****"
    return f"{text[:4]}****{text[-4:]}"


class ProviderKeyStore:
    """Persist encrypted API keys; never return full secrets after save."""

    def __init__(
        self,
        path: Path | str = DEFAULT_STORE,
        *,
        secret: str | None = None,
    ) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fernet = _derive_fernet(secret or resolve_fernet_key())
        self._records = self._load()

    def _load(self) -> dict[str, ProviderRecord]:
        if not self.path.exists():
            return {}
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        out: dict[str, ProviderRecord] = {}
        for key, value in payload.items():
            out[key] = ProviderRecord(**value)
        return out

    def _save(self) -> None:
        payload = {key: asdict(value) for key, value in self._records.items()}
        self.path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    def save_key(self, provider: ProviderName, api_key: str) -> dict[str, str | bool]:
        raw = api_key.strip()
        if not raw:
            raise ValueError("api_key must be non-empty")
        if provider not in PROVIDERS:
            raise ValueError(f"Unsupported provider: {provider}")
        encrypted = self._fernet.encrypt(raw.encode("utf-8")).decode("utf-8")
        fingerprint = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:12]
        record = ProviderRecord(
            provider=provider,
            api_key_encrypted=encrypted,
            created_at=datetime.now(timezone.utc).isoformat(),
            fingerprint=fingerprint,
        )
        self._records[provider] = record
        self._save()
        logger.info(
            "Saved encrypted provider key",
            extra={"provider": provider, "fingerprint": fingerprint},
        )
        return {
            "provider": provider,
            "connected": True,
            "masked_key": mask_key(raw),
            "created_at": record.created_at,
        }

    def status(self) -> list[dict[str, str | bool]]:
        rows: list[dict[str, str | bool]] = []
        for provider in PROVIDERS:
            record = self._records.get(provider)
            if record is None:
                rows.append(
                    {
                        "provider": provider,
                        "connected": False,
                        "masked_key": None,
                        "created_at": None,
                    }
                )
                continue
            # Decrypt only to produce a masked display; never return plaintext.
            try:
                plaintext = self._fernet.decrypt(
                    record.api_key_encrypted.encode("utf-8")
                ).decode("utf-8")
                masked = mask_key(plaintext)
            except InvalidToken:
                masked = "****invalid****"
            rows.append(
                {
                    "provider": provider,
                    "connected": True,
                    "masked_key": masked,
                    "created_at": record.created_at,
                }
            )
        return rows

    def get_decrypted(self, provider: ProviderName) -> str | None:
        record = self._records.get(provider)
        if record is None:
            return None
        try:
            return self._fernet.decrypt(
                record.api_key_encrypted.encode("utf-8")
            ).decode("utf-8")
        except InvalidToken:
            logger.error("Failed to decrypt provider key", extra={"provider": provider})
            return None
