"""Structured errors for the typed configuration resolver."""

from __future__ import annotations

from enum import Enum
from types import MappingProxyType
from typing import Mapping


class ErrorCode(str, Enum):
    """Stable error codes emitted by the typed configuration layer."""

    DUPLICATE_KEY = "duplicate_key"
    INVALID_INHERITANCE = "invalid_inheritance"
    INVALID_REFERENCE = "invalid_reference"
    INVALID_RESOLUTION_MODE = "invalid_resolution_mode"
    INVALID_SCHEMA = "invalid_schema"
    OWNER_CONFLICT = "owner_conflict"
    PROTOCOL_REQUIRED = "protocol_required"
    UNSUPPORTED_TYPED_BACKEND = "unsupported_typed_backend"
    VALIDATION_FAILED = "validation_failed"


class DualKeyConfigError(Exception):
    """
    Input: stable error code, message, optional field path and details.
    Output: exception with machine-readable fields.
    Core logic stores immutable metadata for CLI/report consumers.
    Side effects: none.
    """

    def __init__(
        self,
        code: ErrorCode | str,
        message: str,
        *,
        path: tuple[str, ...] = (),
        details: Mapping[str, object] | None = None,
    ) -> None:
        self.code = ErrorCode(code) if not isinstance(code, ErrorCode) else code
        self.message = str(message)
        self.path = tuple(str(item) for item in path)
        self.details = MappingProxyType(dict(details or {}))
        super().__init__(self.format_message())

    def format_message(self) -> str:
        """Input stored error metadata; output stable human-readable message; no side effects."""
        field_path = ".".join(self.path)
        if field_path:
            return f"{self.code.value}: {field_path}: {self.message}"
        return f"{self.code.value}: {self.message}"

    def to_record(self) -> dict[str, object]:
        """Input stored error metadata; output JSON-safe record; no side effects."""
        return {
            "code": self.code.value,
            "message": self.message,
            "path": list(self.path),
            "details": dict(self.details),
        }
