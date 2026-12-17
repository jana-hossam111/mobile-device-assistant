"""Sparse retrieval: reusable BM25Okapi index (lowercase + whitespace tokenization)."""
from typing import List

from rank_bm25 import BM25Okapi


def tokenize(text: str) -> List[str]:
    return text.lower().split()


class BM25Index:
    def __init__(self, documents: List[str]):
        self._bm25 = BM25Okapi([tokenize(d) for d in documents])  # built once

    def rank(self, query: str) -> List[int]:
        """Document indices ordered most -> least relevant."""
        scores = self._bm25.get_scores(tokenize(query))
        return sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
