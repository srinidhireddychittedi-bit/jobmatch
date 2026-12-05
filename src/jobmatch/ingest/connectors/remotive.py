"""Remotive: remote jobs worldwide.

API docs: https://github.com/remotive-com/remote-jobs-api
Terms (from the API's own legal notice, checked 2026-12-05):
  - fetch at most ~4 times a day,
  - link back to the Remotive URL AND mention Remotive as the source,
  - don't pass the jobs on to other job sites,
  - don't require a sign-up to see the listings.
"""

from datetime import UTC, datetime, timedelta
from typing import Any

import httpx

from jobmatch.ingest.connectors.base import Connector, FetchResult, RawJob
from jobmatch.ingest.http import get_json

# Remotive's job_type values -> ours. "freelance" is closest to "contract".
_JOB_TYPES = {
    "full_time": "full_time",
    "part_time": "part_time",
    "contract": "contract",
    "freelance": "contract",
    "internship": "internship",
}


class RemotiveConnector(Connector):
    name = "remotive"
    base_url = "https://remotive.com"
    terms_url = "https://github.com/remotive-com/remote-jobs-api"
    attribution = "Job listing from Remotive (remotive.com)"
    min_sync_interval = timedelta(hours=6)  # = 4 times a day at most

    api_url = "https://remotive.com/api/remote-jobs"

    def fetch(self, client: httpx.Client) -> FetchResult:
        # One request returns every current job, so the listing is complete.
        data = get_json(client, self.api_url)
        return FetchResult([self.parse(item) for item in data["jobs"]], complete=True)

    @staticmethod
    def parse(item: dict[str, Any]) -> RawJob:
        return RawJob(
            external_id=str(item["id"]),
            title=item["title"].strip(),
            company_name=item["company_name"].strip(),
            description_html=item.get("description") or "",
            url=item["url"],
            # e.g. "USA, Canada" or "Worldwide": where the candidate must live.
            location=item.get("candidate_required_location") or None,
            # Given without a timezone, e.g. "2026-12-02T20:02:27"; we treat it as UTC.
            posted_at=datetime.fromisoformat(item["publication_date"]).replace(tzinfo=UTC),
            remote_type="remote",  # every Remotive job is remote
            employment_type=_JOB_TYPES.get(item.get("job_type") or ""),
            salary_text=(item.get("salary") or "").strip() or None,
            tags=list(item.get("tags") or []),
        )
