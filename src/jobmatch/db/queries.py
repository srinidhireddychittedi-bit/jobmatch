"""Hand-written SQL queries, loaded from the .sql files in jobmatch/db/sql/.

Why plain .sql files instead of building these with the ORM?
  - They are reporting/maintenance queries where the SQL itself is the point:
    FILTER clauses, percentile_cont, anti-joins, UPDATE ... RETURNING.
  - The same file is shown in docs/queries.md and run by the tests, so the
    docs can't drift from what actually runs (a test checks this).

Parameters use SQLAlchemy's `:name` style and are always bound, never
formatted into the string, so user input can't inject SQL.
"""

from importlib.resources import files
from typing import Any

from sqlalchemy import Row, TextClause, text
from sqlalchemy.orm import Session

QUERY_NAMES = (
    "top_skills_this_week",
    "apply_rate_by_remote_type",
    "expire_stale_jobs",
    "salary_percentiles_by_seniority",
    "user_skill_gap",
    "cross_source_duplicates",
)


def load_sql(name: str) -> str:
    """Return the text of jobmatch/db/sql/<name>.sql."""
    if name not in QUERY_NAMES:
        raise ValueError(f"unknown query: {name!r}")
    return files("jobmatch.db").joinpath("sql", f"{name}.sql").read_text(encoding="utf-8")


def query(name: str) -> TextClause:
    return text(load_sql(name))


def run_query(session: Session, name: str, **params: Any) -> list[Row[Any]]:
    """Run a named query and return all rows.

    Example: run_query(session, "user_skill_gap", user_id=1, limit=5)
    """
    return list(session.execute(query(name), params).all())
