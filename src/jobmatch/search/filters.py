"""Hard search filters and the SQL WHERE conditions they become.

"Hard" means a job that fails a filter is never shown, however relevant
its text is. (Soft preferences, which only nudge the ranking, come in
Phase 4.)

The conditions are SQLAlchemy expressions on `Job`, not SQL strings, so
every value is sent as a bound parameter (no SQL injection) and each
retriever (full-text, vector) can add the same list to its own query.
"""

from datetime import datetime, timedelta
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import Boolean, ColumnElement, func, not_, or_

from jobmatch.db.models import Job
from jobmatch.search.locations import location_regex

RemoteType = Literal["onsite", "hybrid", "remote"]
Seniority = Literal["intern", "junior", "mid", "senior", "lead", "principal"]
EmploymentType = Literal["full_time", "part_time", "contract", "internship", "temporary"]


class SearchFilters(BaseModel):
    """Every field is optional: empty list / None means "don't filter on this"."""

    model_config = ConfigDict(extra="forbid")

    locations: list[str] = Field(default_factory=list, max_length=10)
    remote_types: list[RemoteType] = Field(default_factory=list)
    seniorities: list[Seniority] = Field(default_factory=list)
    employment_types: list[EmploymentType] = Field(default_factory=list)
    # Minimum annual salary. Compared to the top of the posted range: a job
    # paying 50-70k can pay 60k. Currency is NOT converted (see docs/search.md).
    salary_floor: int | None = Field(default=None, ge=0)
    # Most postings don't state a salary (about 1 in 9 in the real index).
    # Excluding them all would hide most jobs, so by default they stay in.
    include_unknown_salary: bool = True
    posted_within_days: int | None = Field(default=None, ge=1, le=365)
    # Jobs whose title or description mentions any of these are dropped
    # ("fintech", "crypto"). Matched with full-text search, so "Fintech"
    # also matches "fintechs".
    exclude_keywords: list[str] = Field(default_factory=list, max_length=20)

    def merged_over(self, base: "SearchFilters") -> "SearchFilters":
        """Fields set explicitly on `self` win; everything else comes from `base`.

        Used to combine filters the user picked in the UI (self) with filters
        read out of their typed query (base).
        """
        return base.model_copy(update=self.model_dump(exclude_unset=True))


def base_conditions() -> list[ColumnElement[bool]]:
    """Conditions every search applies: only live jobs, one row per real job."""
    return [Job.status == "active", Job.duplicate_of_id.is_(None)]


def filter_conditions(filters: SearchFilters, now: datetime) -> list[ColumnElement[bool]]:
    conditions = base_conditions()

    if filters.locations:
        # Whole-word, case-insensitive regex match (see search/locations.py).
        conditions.append(Job.location.regexp_match(location_regex(filters.locations), flags="i"))
    if filters.remote_types:
        conditions.append(Job.remote_type.in_(filters.remote_types))
    if filters.seniorities:
        conditions.append(Job.seniority.in_(filters.seniorities))
    if filters.employment_types:
        conditions.append(Job.employment_type.in_(filters.employment_types))

    if filters.salary_floor is not None:
        # coalesce: a posting may give only one end of the range.
        top_of_range = func.coalesce(Job.salary_max, Job.salary_min)
        pays_enough = top_of_range >= filters.salary_floor
        if filters.include_unknown_salary:
            conditions.append(or_(pays_enough, top_of_range.is_(None)))
        else:
            conditions.append(pays_enough)

    if filters.posted_within_days is not None:
        conditions.append(Job.posted_at >= now - timedelta(days=filters.posted_within_days))

    for keyword in filters.exclude_keywords:
        # plainto_tsquery: the keyword as plain words (no operators), stemmed
        # with the same 'english' config as jobs.search_vector.
        query = func.plainto_tsquery("english", keyword)
        conditions.append(not_(Job.search_vector.op("@@", return_type=Boolean)(query)))

    return conditions
