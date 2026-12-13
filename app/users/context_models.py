import uuid
from datetime import datetime

from sqlalchemy import Boolean, DateTime, ForeignKey, Integer, String, func
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, Session, mapped_column

from app.core.database import Base


class UserContext(Base):
    """Per-user state that feeds the manifest handed to Claude: explicit
    settings the user controls directly, plus a brand-voice/content-pillars
    profile that fills in silently over time (see `sample_count` — used to
    derive a confidence level rather than storing one, so it can't drift out
    of sync with how much signal actually backs it)."""

    __tablename__ = "user_context"

    id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), primary_key=True, default=uuid.uuid4
    )
    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE"),
        unique=True,
        index=True,
    )

    # Explicit, user-controlled settings.
    auto_publish_without_confirmation: Mapped[bool] = mapped_column(
        Boolean, default=False, server_default="false"
    )
    preferred_caption_length: Mapped[str | None] = mapped_column(String(20), nullable=True)
    prefers_emoji: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    avoid_topics: Mapped[list[str]] = mapped_column(JSONB, default=list, server_default="[]")

    # Learned profile — starts empty, filled in by `update_learned_preference`
    # tool calls and the post-publish reinforcement pass, never a form.
    brand_voice: Mapped[str | None] = mapped_column(String(500), nullable=True)
    brand_voice_sample_count: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    content_pillars: Mapped[list[str]] = mapped_column(JSONB, default=list, server_default="[]")
    content_pillars_sample_count: Mapped[int] = mapped_column(
        Integer, default=0, server_default="0"
    )

    # Assistant's TTS voice — null means "use the app default"
    # (see app/ai_services/tts.py's AVAILABLE_VOICES).
    voice_id: Mapped[str | None] = mapped_column(String(50), nullable=True)
    # IANA timezone (e.g. "America/New_York") — posting-time suggestions and
    # scheduled times are expressed in it (see app/post_timing/). Null = UTC.
    timezone: Mapped[str | None] = mapped_column(String(64), nullable=True)

    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )


def get_or_create_user_context(db: Session, user_id: uuid.UUID) -> UserContext:
    context = db.query(UserContext).filter(UserContext.user_id == user_id).first()
    if context is None:
        context = UserContext(user_id=user_id)
        db.add(context)
        db.flush()
    return context
