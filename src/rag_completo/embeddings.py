"""Generación de embeddings 100% locales con SentenceTransformers."""

from __future__ import annotations

from sentence_transformers import SentenceTransformer


class LocalEmbedder:
    """Wrapper ligero sobre SentenceTransformer con normalización L2."""

    def __init__(self, model_name: str) -> None:
        self.model_name = model_name
        self._model = SentenceTransformer(model_name)

    @property
    def dimension(self) -> int:
        if hasattr(self._model, "get_embedding_dimension"):
            dim = self._model.get_embedding_dimension()
        else:
            dim = self._model.get_sentence_embedding_dimension()
        if dim is None:
            raise RuntimeError(f"No se pudo determinar la dimensión del modelo {self.model_name}")
        return int(dim)

    def embed_texts(self, texts: list[str], batch_size: int = 32) -> list[list[float]]:
        if not texts:
            return []
        vectors = self._model.encode(
            texts,
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [vec.tolist() for vec in vectors]

    def embed_query(self, query: str) -> list[float]:
        vec = self._model.encode(
            query,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vec.tolist()
