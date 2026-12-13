"""add post timing policy, decision log, task scheduling and user timezone

Revision ID: c4d8e2f1a9b3
Revises: b7e3c1a2d4f5
Create Date: 2026-11-23 18:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql


# revision identifiers, used by Alembic.
revision: str = 'c4d8e2f1a9b3'
down_revision: Union[str, Sequence[str], None] = 'b7e3c1a2d4f5'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Upgrade schema."""
    op.add_column('tasks', sa.Column('scheduled_for', sa.DateTime(timezone=True), nullable=True))
    op.create_index(op.f('ix_tasks_scheduled_for'), 'tasks', ['scheduled_for'], unique=False)
    op.add_column('user_context', sa.Column('timezone', sa.String(length=64), nullable=True))

    op.create_table('posting_policies',
    sa.Column('social_account_id', sa.UUID(), nullable=False),
    sa.Column('state', postgresql.JSONB(astext_type=sa.Text()), nullable=False),
    sa.Column('reward_sum', sa.Float(), server_default='0', nullable=False),
    sa.Column('n_rewards', sa.Integer(), server_default='0', nullable=False),
    sa.Column('prior_source', sa.String(length=100), nullable=True),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.Column('updated_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.ForeignKeyConstraint(['social_account_id'], ['social_accounts.id'], ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('social_account_id')
    )
    op.create_table('post_decisions',
    sa.Column('id', sa.UUID(), nullable=False),
    sa.Column('user_id', sa.UUID(), nullable=False),
    sa.Column('social_account_id', sa.UUID(), nullable=False),
    sa.Column('task_id', sa.UUID(), nullable=True),
    sa.Column('content_type', sa.String(length=20), nullable=False),
    sa.Column('format_index', sa.Integer(), nullable=False),
    sa.Column('timezone', sa.String(length=64), nullable=False),
    sa.Column('options', postgresql.JSONB(astext_type=sa.Text()), nullable=True),
    sa.Column('chosen_action', sa.Integer(), nullable=True),
    sa.Column('chosen_rank', sa.Integer(), nullable=True),
    sa.Column('source', sa.String(length=10), nullable=True),
    sa.Column('propensity', sa.Float(), nullable=True),
    sa.Column('scheduled_for', sa.DateTime(timezone=True), nullable=True),
    sa.Column('published_external_id', sa.String(length=255), nullable=True),
    sa.Column('published_at', sa.DateTime(timezone=True), nullable=True),
    sa.Column('likes', sa.Integer(), nullable=True),
    sa.Column('comments', sa.Integer(), nullable=True),
    sa.Column('followers', sa.Integer(), nullable=True),
    sa.Column('reward', sa.Float(), nullable=True),
    sa.Column('rewarded_at', sa.DateTime(timezone=True), nullable=True),
    sa.Column('status', sa.String(length=20), server_default='suggested', nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.ForeignKeyConstraint(['social_account_id'], ['social_accounts.id'], ondelete='CASCADE'),
    sa.ForeignKeyConstraint(['task_id'], ['tasks.id'], ondelete='SET NULL'),
    sa.ForeignKeyConstraint(['user_id'], ['users.id'], ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id')
    )
    op.create_index(op.f('ix_post_decisions_social_account_id'), 'post_decisions', ['social_account_id'], unique=False)
    op.create_index(op.f('ix_post_decisions_status'), 'post_decisions', ['status'], unique=False)
    op.create_index(op.f('ix_post_decisions_task_id'), 'post_decisions', ['task_id'], unique=False)
    op.create_index(op.f('ix_post_decisions_user_id'), 'post_decisions', ['user_id'], unique=False)


def downgrade() -> None:
    """Downgrade schema."""
    op.drop_index(op.f('ix_post_decisions_user_id'), table_name='post_decisions')
    op.drop_index(op.f('ix_post_decisions_task_id'), table_name='post_decisions')
    op.drop_index(op.f('ix_post_decisions_status'), table_name='post_decisions')
    op.drop_index(op.f('ix_post_decisions_social_account_id'), table_name='post_decisions')
    op.drop_table('post_decisions')
    op.drop_table('posting_policies')
    op.drop_column('user_context', 'timezone')
    op.drop_index(op.f('ix_tasks_scheduled_for'), table_name='tasks')
    op.drop_column('tasks', 'scheduled_for')
