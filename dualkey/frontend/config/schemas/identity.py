"""Versioned content identity models for real PR-04 locks."""

from __future__ import annotations

import hashlib
from typing import Annotated, Literal

from pydantic import Field, PositiveInt, model_validator

from .common import FrozenModel, NonEmptyString, Sha256Digest, Slug


class FileAssetIdentityV2(FrozenModel):
    """Immutable file identity; excludes machine-local source paths."""

    kind: Literal["file"] = "file"
    logical_id: Slug
    sha256: Sha256Digest
    size_bytes: int = Field(ge=0)
    media_type: NonEmptyString


class DirectoryTreeAssetIdentityV2(FrozenModel):
    """Deterministic directory-tree identity using the PR-04 tree hash algorithm."""

    kind: Literal["directory_tree"] = "directory_tree"
    logical_id: Slug
    sha256: Sha256Digest
    file_count: PositiveInt
    total_bytes: int = Field(ge=0)
    digest_algorithm: Literal["dualkey_tree_sha256_v1"] = "dualkey_tree_sha256_v1"


class InlineTextAssetIdentityV2(FrozenModel):
    """Inline text identity with digest recomputation at validation time."""

    kind: Literal["inline_text"] = "inline_text"
    logical_id: Slug
    sha256: Sha256Digest
    text: NonEmptyString
    encoding: Literal["utf-8"] = "utf-8"
    newline_policy: Literal["exact"] = "exact"

    @model_validator(mode="after")
    def validate_digest(self) -> "InlineTextAssetIdentityV2":
        """Input inline text identity; output validated identity; no side effects."""
        digest = hashlib.sha256(self.text.encode(self.encoding)).hexdigest()
        if digest != self.sha256:
            raise ValueError("inline_text sha256 does not match text bytes")
        return self


AssetIdentityV2 = Annotated[
    FileAssetIdentityV2 | DirectoryTreeAssetIdentityV2 | InlineTextAssetIdentityV2,
    Field(discriminator="kind"),
]
