"""Add exam reports, account deactivation and a complete admin journal."""

from alembic import op
import sqlalchemy as sa

revision = "0005"
down_revision = "0004"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("accounts", sa.Column("active", sa.Boolean(), server_default=sa.true(), nullable=False))
    op.alter_column("admin_access", "folder_id", existing_type=sa.Uuid(), nullable=True)
    op.add_column("admin_access", sa.Column("doctor_id", sa.Uuid(), nullable=True))
    op.add_column("admin_access", sa.Column("action", sa.String(40), server_default="conversations", nullable=False))
    op.create_foreign_key("fk_admin_access_doctor_id", "admin_access", "accounts", ["doctor_id"], ["id"])
    op.create_index("ix_admin_access_doctor_id", "admin_access", ["doctor_id"])
    op.create_index("ix_admin_access_accessed_at", "admin_access", ["accessed_at"])
    op.execute("UPDATE admin_access SET doctor_id = patient_folders.owner_id "
               "FROM patient_folders WHERE patient_folders.id = admin_access.folder_id")
    op.create_table(
        "reports",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("exam_id", sa.Uuid(), sa.ForeignKey("exams.id"), nullable=False, unique=True),
        sa.Column("status", sa.String(10), nullable=False),
        sa.Column("opinion", sa.String(10), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("comment", sa.Text(), nullable=False),
        sa.Column("results", sa.JSON(), nullable=False),
        sa.Column("author_id", sa.Uuid(), sa.ForeignKey("accounts.id"), nullable=False),
        sa.Column("validated_by", sa.Uuid(), sa.ForeignKey("accounts.id"), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
        sa.Column("validated_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint("status IN ('draft', 'validated')", name="ck_reports_status"),
        sa.CheckConstraint("opinion IN ('pending', 'agree', 'disagree', 'uncertain')", name="ck_reports_opinion"),
    )


def downgrade() -> None:
    op.drop_table("reports")
    op.drop_index("ix_admin_access_accessed_at", table_name="admin_access")
    op.drop_index("ix_admin_access_doctor_id", table_name="admin_access")
    op.drop_constraint("fk_admin_access_doctor_id", "admin_access", type_="foreignkey")
    op.drop_column("admin_access", "action")
    op.drop_column("admin_access", "doctor_id")
    op.execute("DELETE FROM admin_access WHERE folder_id IS NULL")
    op.alter_column("admin_access", "folder_id", existing_type=sa.Uuid(), nullable=False)
    op.drop_column("accounts", "active")
