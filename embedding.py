"""OpenAI embeddings and exact cosine top-1 matching."""
import numpy as np
from openai import OpenAI

from .settings import MemorySettings


class EmbeddingClient:
    def __init__(self, settings: MemorySettings):
        self.model = settings.embedding_model
        self.client = OpenAI(api_key=settings.openai_api_key, base_url=settings.openai_base_url,
                             timeout=30.0, max_retries=2)

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        response = self.client.embeddings.create(
            model=self.model, input=[text.replace("\n", " ") for text in texts], encoding_format="float"
        )
        items = sorted(response.data, key=lambda item: item.index)
        if len(items) != len(texts) or [item.index for item in items] != list(range(len(texts))):
            raise ValueError("Embedding response does not match input order and count")
        return [item.embedding for item in items]

    def find_top1(self, query_vector: list[float], candidates: list[dict], threshold: float = 0.6) -> dict | None:
        matches = self.find_topk(query_vector, candidates, threshold=threshold, limit=1)
        return matches[0] if matches else None

    def find_topk(self, query_vector: list[float], candidates: list[dict],
                  threshold: float = 0.75, limit: int = 3) -> list[dict]:
        """Return up to limit candidates whose cosine similarity strictly exceeds threshold."""
        if isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0:
            raise ValueError("limit must be a positive integer")
        if not candidates:
            return []
        if any(candidate.get("embedding_model") != self.model for candidate in candidates):
            raise ValueError("Stored embedding model differs from configured model")
        query = np.asarray(query_vector, dtype=np.float64)
        vectors = np.asarray([candidate["embedding"] for candidate in candidates], dtype=np.float64)
        if query.ndim != 1 or vectors.ndim != 2 or vectors.shape[1] != len(query):
            raise ValueError("Embedding dimensions do not match")
        lengths = np.linalg.norm(vectors, axis=1) * np.linalg.norm(query)
        if not np.isfinite(query).all() or not np.isfinite(vectors).all() or np.any(lengths == 0):
            raise ValueError("Embeddings must contain finite nonzero vectors")
        scores = np.clip((vectors @ query) / lengths, -1.0, 1.0)
        ranked = np.argsort(-scores, kind="stable")
        return [{**candidates[int(index)], "score": float(scores[index])}
                for index in ranked if float(scores[index]) > threshold][:limit]

    def close(self):
        self.client.close()
