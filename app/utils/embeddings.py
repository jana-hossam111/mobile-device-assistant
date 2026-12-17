"""Dense retrieval: SentenceTransformer (BAAI/bge-small-en-v1.5), normalized, dot-product."""
from typing import List

import numpy as np

MODEL_NAME = "BAAI/bge-small-en-v1.5"


class DenseIndex:
    def __init__(self, documents: List[str], model=None):
        if model is None:
            from sentence_transformers import SentenceTransformer  # lazy: heavy import

            model = SentenceTransformer(MODEL_NAME)
        self._model = model
        self._doc_vecs = self._encode(documents)  # encoded once

    def _encode(self, texts: List[str]) -> np.ndarray:
        vecs = np.asarray(self._model.encode(texts), dtype=np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        return vecs / np.clip(norms, 1e-12, None)  # normalize -> dot product == cosine

    def rank(self, query: str) -> List[int]:
        """Document indices ordered by cosine similarity, best first."""
        sims = self._doc_vecs @ self._encode([query])[0]
        return [int(i) for i in np.argsort(-sims)]
