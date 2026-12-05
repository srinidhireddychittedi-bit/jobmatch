"""Alembic environment: how migrations connect to the database.

Alembic runs this file for every command (upgrade, downgrade, revision, check).
Docs: https://alembic.sqlalchemy.org/en/latest/tutorial.html#the-migration-environment
"""

from alembic import context
from sqlalchemy import create_engine

from jobmatch.config import get_settings
from jobmatch.db.models import Base

config = context.config

# Autogenerate compares the database against these models.
target_metadata = Base.metadata


def database_url() -> str:
    # Tests pass a URL explicitly (config.set_main_option); otherwise use the app settings.
    return config.get_main_option("sqlalchemy.url") or get_settings().database_url


def run_migrations_offline() -> None:
    """`alembic upgrade head --sql`: print the SQL instead of running it."""
    context.configure(url=database_url(), target_metadata=target_metadata, literal_binds=True)
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    engine = create_engine(database_url())
    with engine.connect() as connection:
        context.configure(connection=connection, target_metadata=target_metadata)
        # Postgres has transactional DDL: if any step fails, the whole
        # migration rolls back and the schema is left untouched.
        with context.begin_transaction():
            context.run_migrations()
    engine.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()
