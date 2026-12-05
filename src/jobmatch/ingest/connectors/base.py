"""What every job source connector provides.

A connector only knows how to *fetch* and *translate* one source's format
into `RawJob`. It never touches the database: the sync job does that. This
keeps connectors small and testable with a recorded response and no DB.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime, timedelta

import httpx


@dataclass
class RawJob:
    """One posting in our common shape, before cleaning and storage.

    Fields a source doesn't provide stay None. LLM extraction may fill them later.
    """

    external_id: str  # the source's own ID, our upsert key with source_id
    title: str
    company_name: str
    description_html: str
    url: str  # the original posting: every "Apply" link must go here
    location: str | None = None
    posted_at: datetime | None = None
    expires_at: datetime | None = None
    remote_type: str | None = None  # onsite | hybrid | remote
    employment_type: str | None = None  # full_time | part_time | contract | internship | temporary
    seniority: str | None = None
    # Structured salary, already annual. Only when the source gives numbers.
    salary_min: int | None = None
    salary_max: int | None = None
    currency: str | None = None
    # Free-text salary ("$85k - $155k", "$14/hour"), parsed by the LLM.
    salary_text: str | None = None
    tags: list[str] = field(default_factory=list)


@dataclass
class FetchResult:
    jobs: list[RawJob]
    # True only if `jobs` is the source's *entire* current listing. The sync
    # expires jobs missing from a fetch only when this is True: with a page
    # cap, a missing job may simply be on a page we didn't load.
    complete: bool


class Connector(ABC):
    # Registry name, stored as sources.name.
    name: str
    base_url: str
    terms_url: str
    # Credit line shown next to this source's jobs (required by every source we use).
    attribution: str
    # Don't sync more often than this, whatever the scheduler says (source terms).
    min_sync_interval: timedelta

    @abstractmethod
    def fetch(self, client: httpx.Client) -> FetchResult:
        """Fetch the source's current listings. Raise SourceFetchError on failure."""


# Shared mapping for the many ways sources spell employment types.
_EMPLOYMENT_KEYWORDS = [
    ("internship", ("intern", "praktikum", "ausbildung", "apprentice", "stage")),
    ("part_time", ("part", "teilzeit", "werkstudent", "student", "mini")),
    ("contract", ("contract", "freelance", "freelancer", "contractor")),
    ("temporary", ("temporary", "befristet", "fixed-term", "fixed term")),
    ("full_time", ("full", "vollzeit", "permanent", "unbefristet", "cdi")),
]


def map_employment_type(values: list[str]) -> str | None:
    """['Full-Time (English)'] -> 'full_time'. First matching rule wins, so a
    posting listing both 'Internship' and 'Full time' counts as an internship."""
    lowered = " | ".join(values).lower()
    for employment_type, keywords in _EMPLOYMENT_KEYWORDS:
        if any(k in lowered for k in keywords):
            return employment_type
    return None


# How many of each pay period make a year (assuming 40-hour weeks, 52 weeks).
_PERIODS_PER_YEAR = {
    "year": 1, "yearly": 1, "annual": 1, "annually": 1,
    "month": 12, "monthly": 12,
    "week": 52, "weekly": 52,
    "day": 260, "daily": 260,
    "hour": 2080, "hourly": 2080,
}  # fmt: skip


def annualize(amount: float | None, period: str | None) -> int | None:
    """Convert a salary amount to a yearly figure. Unknown period -> None."""
    if amount is None:
        return None
    factor = _PERIODS_PER_YEAR.get((period or "year").strip().lower())
    return round(amount * factor) if factor else None
