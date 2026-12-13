import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict


class MediaAssetResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    media_type: str
    original_filename: str | None
    status: str
    caption_draft: str | None
    social_account_id: uuid.UUID | None
    published_external_id: str | None
    created_at: datetime
    updated_at: datetime
    url: str | None = None
