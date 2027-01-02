"""`ProfileImportRequest` as miServer 9077b6d2 shipped it (`miserver/api/routes/management/profiles.py`)."""

from typing import Any

from pydantic import BaseModel, Field

SAE_ID_MAX_LENGTH = 100


class ProfileImportRequest(BaseModel):
    """Request schema for importing a profile."""

    version: str = Field(default="1.0", description="Export format version")
    kind: str | None = Field(
        default=None,
        description="Present only in cluster documents — triggers a redirect "
                    "to /api/clusters/import",
    )
    name: str = Field(..., min_length=1, max_length=100)
    description: str | None = None
    # Both are written to String(100) columns (`profiles.model_id`, `profiles.sae_id`): longer was a database error
    # (a 500 on PostgreSQL) instead of a refusal (train S-4).
    model_id: str | None = Field(default=None, max_length=100)
    sae_id: str | None = Field(default=None, max_length=SAE_ID_MAX_LENGTH)
    layer: int | None = Field(default=None, ge=0)
    steering: dict[str, Any] = Field(default_factory=dict)
