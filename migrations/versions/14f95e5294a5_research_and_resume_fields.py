from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision: str = '14f95e5294a5'
down_revision: Union[str, Sequence[str], None] = '3d1664ab4b8a'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column('evidence', sa.Column('evidence_key', sa.String(length=10), nullable=True))
    op.add_column('sources', sa.Column('source_key', sa.String(length=10), nullable=True))
    op.add_column('sources', sa.Column('normalized_url', sa.Text(), nullable=True))
    op.add_column('sources', sa.Column('final_url', sa.Text(), nullable=True))
    op.add_column('sources', sa.Column('origin', sa.String(length=10), nullable=False, server_default='search'))
    op.add_column('sources', sa.Column('search_snippet', sa.Text(), nullable=True))
    op.add_column('sources', sa.Column('found_by_step', sa.String(length=20), nullable=True))
    op.add_column('sources', sa.Column('char_count', sa.Integer(), nullable=False, server_default='0'))
    op.add_column('sources', sa.Column('suspicious_passages', postgresql.JSONB(astext_type=sa.Text()), nullable=False, server_default='[]'))
    op.execute("UPDATE evidence SET evidence_key = 'E' || id WHERE evidence_key IS NULL")
    op.execute("UPDATE sources SET source_key = 'S' || id WHERE source_key IS NULL")
    op.execute("UPDATE sources SET normalized_url = url WHERE normalized_url IS NULL")
    op.alter_column('evidence', 'evidence_key', nullable=False)
    op.alter_column('sources', 'source_key', nullable=False)
    op.alter_column('sources', 'normalized_url', nullable=False)
    op.create_unique_constraint('uq_evidence_task_key', 'evidence', ['task_id', 'evidence_key'])
    op.drop_constraint(op.f('uq_sources_task_url'), 'sources', type_='unique')
    op.create_unique_constraint('uq_sources_task_key', 'sources', ['task_id', 'source_key'])
    op.create_unique_constraint('uq_sources_task_normalized_url', 'sources', ['task_id', 'normalized_url'])
    op.add_column('steps', sa.Column('error', sa.Text(), nullable=True))
    op.add_column('tasks', sa.Column('tool_calls', sa.Integer(), nullable=False, server_default='0'))
    op.add_column('tasks', sa.Column('usage', postgresql.JSONB(astext_type=sa.Text()), nullable=False, server_default='{}'))
    op.add_column('tasks', sa.Column('cost_usd', sa.Float(), nullable=True))
    op.add_column('tasks', sa.Column('elapsed_seconds', sa.Float(), nullable=False, server_default='0'))
    op.add_column('tasks', sa.Column('search_queries', postgresql.JSONB(astext_type=sa.Text()), nullable=False, server_default='{}'))
    op.add_column('tasks', sa.Column('final_answer', sa.Text(), nullable=True))


def downgrade() -> None:
    op.drop_column('tasks', 'final_answer')
    op.drop_column('tasks', 'search_queries')
    op.drop_column('tasks', 'elapsed_seconds')
    op.drop_column('tasks', 'cost_usd')
    op.drop_column('tasks', 'usage')
    op.drop_column('tasks', 'tool_calls')
    op.drop_column('steps', 'error')
    op.drop_constraint('uq_sources_task_normalized_url', 'sources', type_='unique')
    op.drop_constraint('uq_sources_task_key', 'sources', type_='unique')
    op.create_unique_constraint(op.f('uq_sources_task_url'), 'sources', ['task_id', 'url'], postgresql_nulls_not_distinct=False)
    op.drop_column('sources', 'suspicious_passages')
    op.drop_column('sources', 'char_count')
    op.drop_column('sources', 'found_by_step')
    op.drop_column('sources', 'search_snippet')
    op.drop_column('sources', 'origin')
    op.drop_column('sources', 'final_url')
    op.drop_column('sources', 'normalized_url')
    op.drop_column('sources', 'source_key')
    op.drop_constraint('uq_evidence_task_key', 'evidence', type_='unique')
    op.drop_column('evidence', 'evidence_key')
