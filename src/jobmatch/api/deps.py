"""Reusable FastAPI dependencies.

`Annotated[Type, Depends(...)]` is FastAPI's recommended style:
https://fastapi.tiangolo.com/tutorial/dependencies/#share-annotated-dependencies
An endpoint just declares `db: DbSession` and FastAPI opens a session for the
request and closes it afterwards. Tests swap it with app.dependency_overrides.
"""

from functools import lru_cache
from typing import Annotated

from fastapi import Depends
from sqlalchemy.orm import Session

from jobmatch.config import get_settings
from jobmatch.db.session import get_session
from jobmatch.llm.base import LLMClient
from jobmatch.llm.embeddings import Embedder
from jobmatch.llm.factory import make_embedder, make_llm, make_reranker
from jobmatch.search.service import SearchServices

DbSession = Annotated[Session, Depends(get_session)]


@lru_cache
def get_search_services() -> SearchServices:
    """The embedder, LLM and reranker, built once per process.

    Building them is cheap: the models load lazily on first use. Caching
    matters because a loaded model is ~100 MB of memory and seconds of
    start-up, which must not happen per request.
    """
    settings = get_settings()
    return SearchServices(
        embedder=make_embedder(settings),
        llm=make_llm(settings, model=settings.query_model or None),
        reranker=make_reranker(settings),
    )


SearchServicesDep = Annotated[SearchServices, Depends(get_search_services)]


@lru_cache
def get_llm() -> LLMClient | None:
    """The general-purpose LLM (resume parsing, explanation summaries). None if not configured."""
    return make_llm(get_settings())


def get_embedder(services: SearchServicesDep) -> Embedder:
    """The same embedder instance search uses, so the model is loaded once per process."""
    return services.embedder


LLMDep = Annotated[LLMClient | None, Depends(get_llm)]
EmbedderDep = Annotated[Embedder, Depends(get_embedder)]
