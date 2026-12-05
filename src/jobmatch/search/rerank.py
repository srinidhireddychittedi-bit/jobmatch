"""Optional second stage: rerank the top results with a cross-encoder.

Retrieval embeds the query and each job SEPARATELY (a "bi-encoder"), which
is what makes it fast enough to search every job. A cross-encoder reads the
query and one job TOGETHER and outputs a relevance score, so it can see
how the words relate ("python" required vs "python nice to have"). It is
far more accurate and far slower, so it only rescores the top ~50.

Model: Xenova/ms-marco-MiniLM-L-6-v2 via FastEmbed's TextCrossEncoder
(ONNX, CPU, ~80 MB, trained on MS MARCO passage ranking). FastEmbed is
already a dependency for embeddings, so no new library is needed.
Docs: https://github.com/qdrant/fastembed. API checked in the installed 0.9.1 source,
fastembed/rerank/cross_encoder/text_cross_encoder.py (`rerank`, `list_supported_models`).

Whether reranking actually helps on job search is measured in the
Phase 7 relevance eval, not assumed.
"""

from collections.abc import Sequence
from typing import TYPE_CHECKING, Protocol

from jobmatch.db.models import Job
from jobmatch.search.retrieval import Candidate

if TYPE_CHECKING:
    from fastembed.rerank.cross_encoder import TextCrossEncoder

RERANK_TOP_N = 50
# The model reads at most 512 tokens anyway; FastEmbed truncates longer input.
DOCUMENT_CHARS = 1500


class Reranker(Protocol):
    model_name: str

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        """One relevance score per document; higher is more relevant."""
        ...


class FastEmbedReranker:
    def __init__(self, model_name: str = "Xenova/ms-marco-MiniLM-L-6-v2") -> None:
        self.model_name = model_name
        self._model: TextCrossEncoder | None = None

    def _load(self) -> "TextCrossEncoder":
        if self._model is None:  # loaded on first use, like the embedder
            from fastembed.rerank.cross_encoder import TextCrossEncoder

            self._model = TextCrossEncoder(model_name=self.model_name)
        return self._model

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        return [float(s) for s in self._load().rerank(query, list(documents))]


def rerank_document(job: Job) -> str:
    """What the cross-encoder reads for a job: title first, it matters most."""
    return f"{job.title}\n{job.location or ''}\n{job.description[:DOCUMENT_CHARS]}"


def rerank(
    query: str,
    candidates: list[Candidate],
    jobs: dict[int, Job],
    reranker: Reranker,
    top_n: int = RERANK_TOP_N,
) -> list[Candidate]:
    """Reorder the first `top_n` candidates by cross-encoder score.

    Candidates below `top_n` keep their order and stay after the reranked
    ones: the reranker only decides the order within the head of the list.
    """
    head, tail = candidates[:top_n], candidates[top_n:]
    if not head:
        return candidates
    scores = reranker.score(query, [rerank_document(jobs[c.job_id]) for c in head])
    for candidate, score in zip(head, scores, strict=True):
        candidate.rerank_score = score
    # Sort by score; the earlier (fused) position breaks ties, keeping it deterministic.
    order = sorted(range(len(head)), key=lambda i: (-scores[i], i))
    return [head[i] for i in order] + tail
