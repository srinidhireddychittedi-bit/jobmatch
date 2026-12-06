"""Job cards by id: what the UI needs to draw a job it only has the id of
(chat replies cite job ids; the saved list is a list of ids)."""

from datetime import datetime
from typing import Annotated

from fastapi import APIRouter, Query
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from jobmatch.api.deps import DbSession
from jobmatch.db.models import Company, Job, Source

router = APIRouter(prefix="/jobs", tags=["jobs"])

MAX_IDS = 30


class JobCard(BaseModel):
    id: int
    title: str
    company: str | None
    location: str | None
    remote_type: str | None
    seniority: str | None
    employment_type: str | None
    salary_min: int | None
    salary_max: int | None
    currency: str | None
    posted_at: datetime | None
    url: str
    source: str
    attribution: str | None  # shown next to the job, as each source's terms ask
    status: str  # "active" or "expired": a saved job may have been taken down since


def load_cards(db: Session, ids: list[int]) -> list[JobCard]:
    """Cards for these ids, in the order given. Unknown ids are skipped."""
    if not ids:
        return []
    rows = db.execute(
        select(Job, Company.name, Source.name, Source.attribution)
        .join(Source, Source.id == Job.source_id)
        .outerjoin(Company, Company.id == Job.company_id)
        .where(Job.id.in_(ids))
    )
    cards = {
        job.id: JobCard(
            id=job.id,
            title=job.title,
            company=company,
            location=job.location,
            remote_type=job.remote_type,
            seniority=job.seniority,
            employment_type=job.employment_type,
            salary_min=job.salary_min,
            salary_max=job.salary_max,
            currency=job.currency,
            posted_at=job.posted_at,
            url=job.url,
            source=source,
            attribution=attribution,
            status=job.status,
        )
        for job, company, source, attribution in rows
    }
    return [cards[i] for i in ids if i in cards]


@router.get("", response_model=list[JobCard])
def get_jobs(db: DbSession, ids: Annotated[list[int], Query(max_length=MAX_IDS)]) -> list[JobCard]:
    """Cards for `?ids=1&ids=2`. Public, like search: no personal data in it."""
    return load_cards(db, ids)
