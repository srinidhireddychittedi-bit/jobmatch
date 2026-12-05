"""Turn a source record (+ optional LLM extraction) into final job column values.

Precedence for each field, highest first:
  1. What the source states explicitly (structured API fields).
  2. What the LLM extracted from the text.
  3. Cheap rules (e.g. "Senior" in the title).
A source's structured data is more trustworthy than a model's reading of
free text, and a model's reading is better than a keyword rule.

`build_job_values` is a pure function of (RawJob, extraction): the same
inputs always give the same row. Re-running it is always safe.
"""

from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Any

from jobmatch.ingest.connectors.base import RawJob, annualize
from jobmatch.ingest.extraction import JobExtraction
from jobmatch.ingest.text import content_hash, html_to_text, seniority_from_title

# Text used for embeddings. bge-small reads at most 512 tokens (~2,000 chars),
# so the start of the posting (title, company, location, intro) is what counts.
EMBEDDING_TEXT_CHARS = 2000


@dataclass
class JobValues:
    columns: dict[str, Any]
    required_skills: list[str] = field(default_factory=list)
    optional_skills: list[str] = field(default_factory=list)


# --- RawJob <-> JSON (stored in jobs.source_payload) ------------------------------


def raw_to_payload(raw: RawJob) -> dict[str, Any]:
    payload = asdict(raw)
    for key in ("posted_at", "expires_at"):
        if payload[key] is not None:
            payload[key] = payload[key].isoformat()
    return payload


def payload_to_raw(payload: dict[str, Any]) -> RawJob:
    data = dict(payload)
    for key in ("posted_at", "expires_at"):
        if data.get(key):
            data[key] = datetime.fromisoformat(data[key])
    return RawJob(**data)


def raw_content_hash(raw: RawJob) -> str:
    """Hash of everything the source told us. Any change -> row update,
    re-embedding and re-extraction (extraction is cached by this hash too)."""
    return content_hash(raw_to_payload(raw))


# --- Building the final values ------------------------------------------------------


def build_job_values(raw: RawJob, extraction: JobExtraction | None) -> JobValues:
    ex = extraction
    salary_min, salary_max, currency = raw.salary_min, raw.salary_max, raw.currency
    if salary_min is None and salary_max is None and ex is not None:
        salary_min = annualize(ex.salary_min, ex.salary_period)
        salary_max = annualize(ex.salary_max, ex.salary_period)
        currency = ex.salary_currency if (salary_min or salary_max) else None
    if salary_min is not None and salary_max is not None and salary_min > salary_max:
        # A swapped range in the posting shouldn't break the CHECK constraint.
        salary_min, salary_max = salary_max, salary_min

    columns = {
        "title": raw.title,
        "description": html_to_text(raw.description_html),
        "location": raw.location,
        "url": raw.url,
        "posted_at": raw.posted_at,
        "expires_at": raw.expires_at,
        "remote_type": raw.remote_type or (ex.remote_type if ex else None),
        "employment_type": raw.employment_type or (ex.employment_type if ex else None),
        "seniority": (
            raw.seniority or (ex.seniority if ex else None) or seniority_from_title(raw.title)
        ),
        "salary_min": salary_min,
        "salary_max": salary_max,
        "currency": currency,
        "salary_text": raw.salary_text,
        "source_payload": raw_to_payload(raw),
        "content_hash": raw_content_hash(raw),
    }
    required = list(ex.required_skills) if ex else []
    # Source tags are unlabelled, so they count as nice-to-have, never required.
    optional = (list(ex.nice_to_have_skills) if ex else []) + list(raw.tags)
    return JobValues(columns, required, optional)


def embedding_text(title: str, company: str, location: str | None, description: str) -> str:
    header = " | ".join(part for part in (title, company, location) if part)
    return f"{header}\n\n{description}"[:EMBEDDING_TEXT_CHARS]
