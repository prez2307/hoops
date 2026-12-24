"""Run by db.open_db, which hands over the connection. There is no alembic.ini."""

from alembic import context

from film.pipeline.db import Base

context.configure(
    connection=context.config.attributes["connection"],
    target_metadata=Base.metadata,
    render_as_batch=True,  # SQLite can only change a table by rebuilding it
)
with context.begin_transaction():
    context.run_migrations()
