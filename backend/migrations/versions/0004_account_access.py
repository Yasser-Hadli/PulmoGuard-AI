"""Add accounts, expiring sessions and ownership of patient folders."""

from alembic import op
import sqlalchemy as sa

revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "accounts",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("username", sa.String(80), nullable=False, unique=True),
        sa.Column("display_name", sa.String(100), nullable=False),
        sa.Column("password_hash", sa.String(160), nullable=False),
        sa.Column("role", sa.String(10), nullable=False),
        sa.CheckConstraint("role IN ('admin', 'doctor')", name="ck_accounts_role"),
    )
    op.create_index("uq_single_admin", "accounts", ["role"], unique=True,
                    postgresql_where=sa.text("role = 'admin'"))
    op.create_table(
        "login_sessions",
        sa.Column("token_hash", sa.String(64), primary_key=True),
        sa.Column("account_id", sa.Uuid(), sa.ForeignKey("accounts.id", ondelete="CASCADE"), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
    )
    op.create_index("ix_login_sessions_account_id", "login_sessions", ["account_id"])
    op.create_index("ix_login_sessions_expires_at", "login_sessions", ["expires_at"])
    op.add_column("patient_folders", sa.Column("owner_id", sa.Uuid(), nullable=True))
    op.create_foreign_key("fk_patient_folders_owner_id", "patient_folders", "accounts", ["owner_id"], ["id"])
    op.create_index("ix_patient_folders_owner_id", "patient_folders", ["owner_id"])
    op.create_table(
        "admin_access",
        sa.Column("id", sa.Uuid(), primary_key=True),
        sa.Column("admin_id", sa.Uuid(), sa.ForeignKey("accounts.id"), nullable=False),
        sa.Column("folder_id", sa.Uuid(), nullable=False),
        sa.Column("accessed_at", sa.DateTime(timezone=True), server_default=sa.func.now(), nullable=False),
    )
    op.create_index("ix_admin_access_folder_id", "admin_access", ["folder_id"])


def downgrade() -> None:
    op.drop_table("admin_access")
    op.drop_index("ix_patient_folders_owner_id", table_name="patient_folders")
    op.drop_constraint("fk_patient_folders_owner_id", "patient_folders", type_="foreignkey")
    op.drop_column("patient_folders", "owner_id")
    op.drop_table("login_sessions")
    op.drop_table("accounts")
