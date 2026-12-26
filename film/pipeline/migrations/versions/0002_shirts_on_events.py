"""the shirts Astra read, on events

Revision ID: 0002
Revises: 0001
"""

import sqlalchemy as sa
from alembic import op

revision: str = "0002"
down_revision: str | None = "0001"


def upgrade() -> None:
    op.add_column("events", sa.Column("number", sa.String(), nullable=True))
    op.add_column("events", sa.Column("to_number", sa.String(), nullable=True))
