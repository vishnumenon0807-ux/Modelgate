"""Alembic environment. The app passes its own connection in, see modelgate.db.migrate.

To write a new migration after changing the tables in db.py:

    MODELGATE_DATABASE_URL=sqlite:///./modelgate.db alembic -c alembic.ini revision --autogenerate -m "what changed"
"""

from alembic import context

from modelgate.db import Base, make_engine

target_metadata = Base.metadata


def run(connection) -> None:
    context.configure(connection=connection, target_metadata=target_metadata, render_as_batch=True)
    with context.begin_transaction():
        context.run_migrations()


connection = context.config.attributes.get("connection")
if connection is not None:
    run(connection)
else:  # invoked from the alembic command line
    import os

    engine = make_engine(os.environ.get("MODELGATE_DATABASE_URL", "sqlite:///./modelgate.db"))
    with engine.begin() as cli_connection:
        run(cli_connection)
