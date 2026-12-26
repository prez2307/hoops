"""the shirt number each track wears, for the stats

Revision ID: 0003
Revises: 0002
"""

import sqlalchemy as sa
from alembic import op

revision: str = "0003"
down_revision: str | None = "0002"


def upgrade() -> None:
    op.add_column("tracks", sa.Column("number", sa.String(), nullable=True))
