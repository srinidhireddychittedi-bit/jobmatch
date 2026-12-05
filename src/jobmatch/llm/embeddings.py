"""Text embeddings behind a small interface.

Default: BAAI/bge-small-en-v1.5 run locally with FastEmbed (ONNX, CPU-only,
~67 MB model, 384 dimensions). No API key, no per-call cost.
Docs: https://github.com/qdrant/fastembed

A hosted embedding API can replace it by implementing `Embedder`. If its
dimension isn't 384, the vector column needs a migration (docs/schema.md).
"""

from collections.abc import Sequence
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from fastembed import TextEmbedding

# BGE models embed short search queries better with this instruction in
# front (documents get no prefix). From the BAAI/bge-small-en-v1.5 model card.
# FastEmbed doesn't add it for us, so we do.
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder(Protocol):
    model_name: str
    dim: int

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class FastEmbedEmbedder:
    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", dim: int = 384) -> None:
        self.model_name = model_name
        self.dim = dim
        self._model: TextEmbedding | None = None

    def _load(self) -> "TextEmbedding":
        # Imported and loaded on first use: the model download/load takes a
        # few seconds, and the API process shouldn't pay that at import time.
        if self._model is None:
            from fastembed import TextEmbedding

            self._model = TextEmbedding(model_name=self.model_name)
        return self._model

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        # .embed() yields one numpy array per text; batching happens inside.
        return [vector.tolist() for vector in self._load().embed(list(texts))]

    def embed_query(self, text: str) -> list[float]:
        prefix = BGE_QUERY_PREFIX if "bge" in self.model_name.lower() else ""
        return self.embed_documents([prefix + text])[0]
