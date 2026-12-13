import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict


class ConnectResponse(BaseModel):
    authorize_url: str


class SocialAccountResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    platform: str
    external_account_id: str
    name: str | None
    status: str
    created_at: datetime
