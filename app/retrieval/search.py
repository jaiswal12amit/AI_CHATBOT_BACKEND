from app.retrieval.bm25 import bm25_rank
from app.retrieval.fusion import rrf


def search(query, store, mode="hybrid", top_k=5, sources=None, reranker=None):
    """mode: hybrid | vector | keyword (the last two exist for evaluation)."""
    chunks = {d.metadata["id"]: d for d in store.get(sources)}
    if not chunks:
        return []
    rankings = []
    if mode in ("hybrid", "vector"):
        rankings.append([d.metadata["id"] for d in store.similar(query, 20, sources)])
    if mode in ("hybrid", "keyword"):
        ids = list(chunks)
        texts = [f'{d.metadata["source"]} {d.metadata["location"]} {d.page_content}'
                 for d in chunks.values()]
        rankings.append([ids[i] for i in bm25_rank(query, texts)[:20]])
    found = [chunks[i] for i in rrf(rankings)[:20] if i in chunks]
    return reranker(query, found, top_k) if reranker else found[:top_k]
