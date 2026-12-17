"""Cross-encoder reranker. If unavailable, keep the fused order."""
import logging
from functools import lru_cache


@lru_cache(maxsize=1)
def _ranker():
    from flashrank import Ranker
    return Ranker()


def rerank(query: str, chunks: list, top_k: int) -> list:
    try:
        from flashrank import RerankRequest
        passages = [{"id": i, "text": c.page_content} for i, c in enumerate(chunks)]
        ranked = _ranker().rerank(RerankRequest(query=query, passages=passages))
        return [chunks[r["id"]] for r in ranked[:top_k]]
    except Exception:
        logging.warning("Reranker unavailable, using fused order", exc_info=True)
        return chunks[:top_k]


def warm_up():
    """Load the model at startup so the first question is not slow."""
    try:
        _ranker()
    except Exception:
        logging.warning("Reranker could not be loaded", exc_info=True)