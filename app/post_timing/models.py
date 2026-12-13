"""Per-account posting-time policy and its decision log (docs/rl_spec.md §10).

PostingPolicy  — one LinUCB state per connected account; updated each time
                 one of the account's posts reaches 48h.
PostDecision   — one row per published (or suggested) post: what the policy
                 suggested, what was actually chosen and by whom, the
                 propensity, and the 48h outcome. This is the logged data
                 that makes offline evaluation possible later.
"""

import uuid
from datetime import datetime

from sqlalchemy import DateTime, Float, ForeignKey, Integer, String, func
from sqlalchemy.dialects.postgresql import JSONB, UUID
from sqlalchemy.orm import Mapped, mapped_column

from app.core.database import Base


class PostingPolicy(Base):
    __tablename__ = "posting_policies"

    social_account_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("social_accounts.id", ondelete="CASCADE"), primary_key=True
    )
    state: Mapped[dict] = mapped_column(JSONB)  # LinearUCB.state_dict()
    # Running mean of the account's raw rewards (engagement / follower) —
    # rewards are divided by it so the model works in "× your usual post".
    reward_sum: Mapped[float] = mapped_column(Float, default=0.0, server_default="0")
    n_rewards: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
    prior_source: Mapped[str | None] = mapped_column(String(100), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )


class PostDecision(Base):
    __tablename__ = "post_decisions"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), index=True
    )
    social_account_id: Mapped[uuid.UUID] = mapped_column(
        UUID(as_uuid=True), ForeignKey("social_accounts.id", ondelete="CASCADE"), index=True
    )
    task_id: Mapped[uuid.UUID | None] = mapped_column(
        UUID(as_uuid=True), ForeignKey("tasks.id", ondelete="SET NULL"), nullable=True, index=True
    )
    content_type: Mapped[str] = mapped_column(String(20))
    format_index: Mapped[int] = mapped_column(Integer)  # 0 = standard post, 1 = short video (Reel/Short)
    timezone: Mapped[str] = mapped_column(String(64))
    # What the policy proposed: [{rank, action, slot_label, start, score, mean, vs_usual}]
    options: Mapped[list | None] = mapped_column(JSONB, nullable=True)
    # What actually happened
    chosen_action: Mapped[int | None] = mapped_column(Integer, nullable=True)
    chosen_rank: Mapped[int | None] = mapped_column(Integer, nullable=True)  # 1..n if a suggested option, else NULL
    source: Mapped[str | None] = mapped_column(String(10), nullable=True)  # "policy" | "user"
    propensity: Mapped[float | None] = mapped_column(Float, nullable=True)
    scheduled_for: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    published_external_id: Mapped[str | None] = mapped_column(String(255), nullable=True)
    published_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    # 48h outcome
    likes: Mapped[int | None] = mapped_column(Integer, nullable=True)
    comments: Mapped[int | None] = mapped_column(Integer, nullable=True)
    followers: Mapped[int | None] = mapped_column(Integer, nullable=True)
    reward: Mapped[float | None] = mapped_column(Float, nullable=True)  # (likes + comments) / followers
    rewarded_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    # suggested → chosen → published → rewarded  (or reward_failed)
    status: Mapped[str] = mapped_column(String(20), default="suggested", server_default="suggested", index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
