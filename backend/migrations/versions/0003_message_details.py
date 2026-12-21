"""Persist structured responses, including exam and source references."""

from alembic import op
import sqlalchemy as sa

revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("messages", sa.Column("details", sa.JSON(), nullable=False, server_default=sa.text("'{}'")))
    op.alter_column("messages", "details", server_default=None)


def downgrade() -> None:
    op.drop_column("messages", "details")
