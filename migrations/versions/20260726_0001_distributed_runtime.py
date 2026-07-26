"""建立任务、制品索引和 transactional outbox。"""

import sqlalchemy as sa
from alembic import op

revision = "20260726_0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "verification_tasks",
        sa.Column("task_id", sa.String(length=80), primary_key=True),
        sa.Column("trace_id", sa.String(length=80), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("version", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("retry_count", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("payload", sa.JSON(), nullable=False),
        sa.Column("lease_owner", sa.String(length=160)),
        sa.Column("lease_expires_at", sa.DateTime(timezone=True)),
        sa.Column("available_at", sa.DateTime(timezone=True)),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
    )
    op.create_index("ix_verification_tasks_trace_id", "verification_tasks", ["trace_id"])
    op.create_index("ix_verification_tasks_status", "verification_tasks", ["status"])
    op.create_index("ix_verification_tasks_lease_expires_at", "verification_tasks", ["lease_expires_at"])
    op.create_index("ix_verification_tasks_available_at", "verification_tasks", ["available_at"])

    op.create_table(
        "artifact_index",
        sa.Column("artifact_id", sa.String(length=160), primary_key=True),
        sa.Column(
            "task_id",
            sa.String(length=80),
            sa.ForeignKey("verification_tasks.task_id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("stage_name", sa.String(length=120), nullable=False),
        sa.Column("provider_name", sa.String(length=160), nullable=False),
        sa.Column("content_type", sa.String(length=160), nullable=False),
        sa.Column("storage_uri", sa.Text(), nullable=False),
        sa.Column("sha256", sa.String(length=64)),
        sa.Column("etag", sa.String(length=160)),
        sa.Column("content_length", sa.BigInteger()),
        sa.Column("summary", sa.JSON(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.UniqueConstraint("task_id", "artifact_id", name="uq_artifact_task_id"),
    )
    op.create_index("ix_artifact_task_created", "artifact_index", ["task_id", "created_at"])

    op.create_table(
        "task_outbox",
        sa.Column("id", sa.BigInteger(), primary_key=True, autoincrement=True),
        sa.Column(
            "task_id",
            sa.String(length=80),
            sa.ForeignKey("verification_tasks.task_id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("trace_id", sa.String(length=80), nullable=False),
        sa.Column("traceparent", sa.String(length=128)),
        sa.Column("event_type", sa.String(length=64), nullable=False),
        sa.Column("sequence", sa.Integer(), nullable=False),
        sa.Column("payload", sa.JSON(), nullable=False),
        sa.Column("available_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False, server_default=sa.func.now()),
        sa.Column("published_at", sa.DateTime(timezone=True)),
        sa.UniqueConstraint("task_id", "event_type", "sequence", name="uq_outbox_task_event_sequence"),
    )
    op.create_index("ix_task_outbox_available_at", "task_outbox", ["available_at"])
    op.create_index("ix_outbox_unpublished", "task_outbox", ["published_at", "created_at"])


def downgrade() -> None:
    op.drop_table("task_outbox")
    op.drop_table("artifact_index")
    op.drop_table("verification_tasks")
