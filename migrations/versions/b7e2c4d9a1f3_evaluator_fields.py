from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision: str = 'b7e2c4d9a1f3'
down_revision: Union[str, Sequence[str], None] = '14f95e5294a5'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column('tasks', sa.Column('evaluations_done', sa.Integer(), nullable=False, server_default='0'))
    op.add_column('tasks', sa.Column('evaluation_gaps', postgresql.JSONB(astext_type=sa.Text()),
                                     nullable=False, server_default='[]'))
    op.add_column('steps', sa.Column('added_by_evaluation', sa.Boolean(), nullable=False,
                                     server_default=sa.false()))


def downgrade() -> None:
    op.drop_column('steps', 'added_by_evaluation')
    op.drop_column('tasks', 'evaluation_gaps')
    op.drop_column('tasks', 'evaluations_done')
