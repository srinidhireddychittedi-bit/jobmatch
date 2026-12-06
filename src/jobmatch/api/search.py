"""POST /search: hybrid job search. The logic lives in jobmatch/search/service.py.

POST with a JSON body rather than GET with query parameters, because the
request has nested filters and lists. (Elasticsearch and OpenSearch make
the same choice for their search APIs.)
"""

from fastapi import APIRouter

from jobmatch.api.deps import DbSession, SearchServicesDep
from jobmatch.search.service import SearchRequest, SearchResponse, search

router = APIRouter(tags=["search"])


@router.post("/search", response_model=SearchResponse)
def search_jobs(
    request: SearchRequest, db: DbSession, services: SearchServicesDep
) -> SearchResponse:
    """Search active jobs by text and filters.

    - `query`: free text, e.g. "remote python backend jobs in Europe paying over 60k".
      With `understand` on (default), filters are read out of it.
    - `filters`: explicit filters; each one set here overrides the parsed one.
    - `mode`: `hybrid` (default), `fulltext` or `vector`.
    - `rerank`: rescore the top 50 with a cross-encoder (slower, first call loads the model).

    Each result says how it was found (`scores`) and credits its source (`attribution`).
    """
    response = search(db, request, services)
    db.commit()  # keep the query_log row
    return response
