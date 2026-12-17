"""Hybrid search: BM25 + dense, fused with Reciprocal Rank Fusion (k=60)."""
from typing import Dict, List, Tuple

from app.data.devices import DEVICE_DOCUMENTS
from app.utils.bm25_index import BM25Index
from app.utils.embeddings import DenseIndex

RRF_K = 60
_indexes = None  # (BM25Index, DenseIndex) built once and reused across requests


def get_indexes():
    global _indexes
    if _indexes is None:
        _indexes = (BM25Index(DEVICE_DOCUMENTS), DenseIndex(DEVICE_DOCUMENTS))
    return _indexes


def reciprocal_rank_fusion(
    sparse_ranking: List[int], dense_ranking: List[int], k: int = RRF_K
) -> Dict[int, float]:
    """score(d) = 1/(k + rank_sparse(d)) + 1/(k + rank_dense(d)), ranks start at 1."""
    scores: Dict[int, float] = {}
    for ranking in (sparse_ranking, dense_ranking):
        for rank, doc_id in enumerate(ranking, start=1):
            scores[doc_id] = scores.get(doc_id, 0.0) + 1.0 / (k + rank)
    return scores


def hybrid_search(query: str, k: int = 3) -> List[Tuple[str, float]]:
    bm25, dense = get_indexes()
    fused = reciprocal_rank_fusion(bm25.rank(query), dense.rank(query))
    top = sorted(fused.items(), key=lambda item: item[1], reverse=True)[:k]
    return [(DEVICE_DOCUMENTS[doc_id], score) for doc_id, score in top]
