"""add youtube collector tables

Revision ID: b7e3c1a2d4f5
Revises: 9a32efca146e
Create Date: 2026-11-22 10:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'b7e3c1a2d4f5'
down_revision: Union[str, Sequence[str], None] = '9a32efca146e'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.create_table('yt_channels',
    sa.Column('channel_id', sa.String(length=64), nullable=False),
    sa.Column('title', sa.String(length=255), nullable=True),
    sa.Column('country', sa.String(length=8), nullable=True),
    sa.Column('subscriber_count', sa.BigInteger(), nullable=True),
    sa.Column('video_count', sa.Integer(), nullable=True),
    sa.Column('view_count', sa.BigInteger(), nullable=True),
    sa.Column('uploads_playlist_id', sa.String(length=64), nullable=True),
    sa.Column('discovered_via', sa.String(length=100), nullable=True),
    sa.Column('status', sa.String(length=20), server_default='candidate', nullable=False),
    sa.Column('reject_reason', sa.String(length=100), nullable=True),
    sa.Column('backfilled_at', sa.DateTime(timezone=True), nullable=True),
    sa.Column('last_rss_check_at', sa.DateTime(timezone=True), nullable=True),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.PrimaryKeyConstraint('channel_id')
    )
    op.create_table('yt_videos',
    sa.Column('video_id', sa.String(length=32), nullable=False),
    sa.Column('channel_id', sa.String(length=64), nullable=False),
    sa.Column('published_at', sa.DateTime(timezone=True), nullable=False),
    sa.Column('source', sa.String(length=10), nullable=False),
    sa.Column('title', sa.String(length=255), nullable=True),
    sa.Column('title_length', sa.Integer(), nullable=True),
    sa.Column('description_length', sa.Integer(), nullable=True),
    sa.Column('n_hashtags', sa.Integer(), nullable=True),
    sa.Column('n_tags', sa.Integer(), nullable=True),
    sa.Column('category_id', sa.String(length=8), nullable=True),
    sa.Column('language', sa.String(length=16), nullable=True),
    sa.Column('duration_seconds', sa.Integer(), nullable=True),
    sa.Column('was_live', sa.Boolean(), server_default='false', nullable=False),
    sa.Column('format', sa.String(length=10), nullable=True),
    sa.Column('format_method', sa.String(length=20), nullable=True),
    sa.Column('view_count', sa.BigInteger(), nullable=True),
    sa.Column('like_count', sa.BigInteger(), nullable=True),
    sa.Column('comment_count', sa.BigInteger(), nullable=True),
    sa.Column('channel_subscribers_at_fetch', sa.BigInteger(), nullable=True),
    sa.Column('stats_fetched_at', sa.DateTime(timezone=True), nullable=True),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.ForeignKeyConstraint(['channel_id'], ['yt_channels.channel_id'], ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('video_id')
    )
    op.create_index(op.f('ix_yt_videos_channel_id'), 'yt_videos', ['channel_id'], unique=False)
    op.create_index(op.f('ix_yt_videos_published_at'), 'yt_videos', ['published_at'], unique=False)
    op.create_table('yt_snapshots',
    sa.Column('id', sa.Integer(), autoincrement=True, nullable=False),
    sa.Column('video_id', sa.String(length=32), nullable=False),
    sa.Column('target_hours', sa.Integer(), nullable=False),
    sa.Column('age_hours', sa.Float(), nullable=False),
    sa.Column('taken_at', sa.DateTime(timezone=True), nullable=False),
    sa.Column('view_count', sa.BigInteger(), nullable=True),
    sa.Column('like_count', sa.BigInteger(), nullable=True),
    sa.Column('comment_count', sa.BigInteger(), nullable=True),
    sa.Column('channel_subscribers', sa.BigInteger(), nullable=True),
    sa.ForeignKeyConstraint(['video_id'], ['yt_videos.video_id'], ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id'),
    sa.UniqueConstraint('video_id', 'target_hours', name='uq_yt_snapshots_video_target')
    )
    op.create_index(op.f('ix_yt_snapshots_video_id'), 'yt_snapshots', ['video_id'], unique=False)
    op.create_table('yt_quota_usage',
    sa.Column('day', sa.Date(), nullable=False),
    sa.Column('units', sa.Integer(), server_default='0', nullable=False),
    sa.PrimaryKeyConstraint('day')
    )


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_table('yt_quota_usage')
    op.drop_index(op.f('ix_yt_snapshots_video_id'), table_name='yt_snapshots')
    op.drop_table('yt_snapshots')
    op.drop_index(op.f('ix_yt_videos_published_at'), table_name='yt_videos')
    op.drop_index(op.f('ix_yt_videos_channel_id'), table_name='yt_videos')
    op.drop_table('yt_videos')
    op.drop_table('yt_channels')
