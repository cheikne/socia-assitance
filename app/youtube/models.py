"""Public YouTube data collected for the RL scheduling study (see
docs/rl_spec.md §6). Nothing here belongs to an app user — these are public
channels we observe to calibrate the simulator. Kept separate from
`social_accounts` on purpose: a future "connect your YouTube channel" OAuth
flow would live alongside, not inside, these tables."""

from datetime import date, datetime

from sqlalchemy import (
    BigInteger,
    Boolean,
    Date,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    UniqueConstraint,
    func,
)
from sqlalchemy.orm import Mapped, mapped_column

from app.core.database import Base


class YtChannel(Base):
    __tablename__ = "yt_channels"

    channel_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    title: Mapped[str | None] = mapped_column(String(255), nullable=True)
    country: Mapped[str | None] = mapped_column(String(8), nullable=True)
    subscriber_count: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    video_count: Mapped[int | None] = mapped_column(Integer, nullable=True)
    view_count: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    uploads_playlist_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    discovered_via: Mapped[str | None] = mapped_column(String(100), nullable=True)
    # "candidate" (seen in search, not yet checked) | "tracked" | "rejected"
    status: Mapped[str] = mapped_column(String(20), default="candidate", server_default="candidate")
    reject_reason: Mapped[str | None] = mapped_column(String(100), nullable=True)
    backfilled_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_rss_check_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), server_default=func.now(), onupdate=func.now()
    )


class YtVideo(Base):
    __tablename__ = "yt_videos"

    video_id: Mapped[str] = mapped_column(String(32), primary_key=True)
    channel_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("yt_channels.channel_id", ondelete="CASCADE"), index=True
    )
    published_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    # "backfill" (historic, lifetime counts) | "live" (seen fresh, snapshotted)
    source: Mapped[str] = mapped_column(String(10))
    title: Mapped[str | None] = mapped_column(String(255), nullable=True)
    title_length: Mapped[int | None] = mapped_column(Integer, nullable=True)
    description_length: Mapped[int | None] = mapped_column(Integer, nullable=True)
    n_hashtags: Mapped[int | None] = mapped_column(Integer, nullable=True)
    n_tags: Mapped[int | None] = mapped_column(Integer, nullable=True)
    category_id: Mapped[str | None] = mapped_column(String(8), nullable=True)
    language: Mapped[str | None] = mapped_column(String(16), nullable=True)
    duration_seconds: Mapped[int | None] = mapped_column(Integer, nullable=True)
    was_live: Mapped[bool] = mapped_column(Boolean, default=False, server_default="false")
    # "long" | "short" | NULL (not classified yet)
    format: Mapped[str | None] = mapped_column(String(10), nullable=True)
    # "shorts_url" (checked youtube.com/shorts/{id}) | "duration" (fallback)
    format_method: Mapped[str | None] = mapped_column(String(20), nullable=True)
    # Latest counts seen (lifetime counts for backfill videos). likes/comments
    # are NULL when hidden/disabled by the creator — not the same as 0.
    view_count: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    like_count: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    comment_count: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    channel_subscribers_at_fetch: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    stats_fetched_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class YtSnapshot(Base):
    """Stats of a live-collected video around a target age (1h/24h/48h).
    `age_hours` is the *actual* age when taken — the collector polls, so it
    is never exactly the target."""

    __tablename__ = "yt_snapshots"
    __table_args__ = (UniqueConstraint("video_id", "target_hours", name="uq_yt_snapshots_video_target"),)

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    video_id: Mapped[str] = mapped_column(
        String(32), ForeignKey("yt_videos.video_id", ondelete="CASCADE"), index=True
    )
    target_hours: Mapped[int] = mapped_column(Integer)
    age_hours: Mapped[float] = mapped_column(Float)
    taken_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    view_count: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    like_count: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    comment_count: Mapped[int | None] = mapped_column(BigInteger, nullable=True)
    channel_subscribers: Mapped[int | None] = mapped_column(BigInteger, nullable=True)


class YtQuotaUsage(Base):
    """Units spent per quota day (Google resets at midnight Pacific). Shared
    by every collector process so parallel commands can't overrun it."""

    __tablename__ = "yt_quota_usage"

    day: Mapped[date] = mapped_column(Date, primary_key=True)
    units: Mapped[int] = mapped_column(Integer, default=0, server_default="0")
