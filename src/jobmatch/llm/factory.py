"""Build the configured LLM client and embedder from settings."""

import logging

from jobmatch.config import Settings
from jobmatch.llm.base import LLMClient
from jobmatch.llm.embeddings import Embedder, FastEmbedEmbedder
from jobmatch.llm.groq_client import GroqClient
from jobmatch.llm.ollama_client import OllamaClient
from jobmatch.search.rerank import FastEmbedReranker, Reranker

logger = logging.getLogger(__name__)


def make_llm(settings: Settings, model: str | None = None) -> LLMClient | None:
    """Return an LLM client, or None if no LLM is configured.

    Returning None (instead of raising) lets callers degrade gracefully:
    ingestion still stores jobs without LLM extraction.
    """
    if settings.llm_provider == "groq":
        if settings.groq_api_key is None:
            logger.warning("JOBMATCH_GROQ_API_KEY is not set; LLM features are disabled")
            return None
        return GroqClient(
            api_key=settings.groq_api_key.get_secret_value(),
            model=model or settings.extraction_model,
            timeout=settings.llm_timeout_seconds,
            max_retries=settings.llm_max_retries,
            reasoning_effort=settings.llm_reasoning_effort,
        )
    if settings.llm_provider == "ollama":
        return OllamaClient(
            settings.ollama_base_url, model or settings.ollama_model, settings.llm_timeout_seconds
        )
    return None


def make_embedder(settings: Settings) -> Embedder:
    return FastEmbedEmbedder(settings.embedding_model)


def make_reranker(settings: Settings) -> Reranker | None:
    return FastEmbedReranker(settings.rerank_model) if settings.rerank_model else None
