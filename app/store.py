"""Chroma vector store. Level 3 swaps this file for PostgreSQL + pgvector."""
import uuid

from langchain_core.documents import Document

from app.llm import with_retry


class VectorStore:
    def __init__(self, folder, embedding):
        from langchain_chroma import Chroma
        self.db = Chroma(collection_name="documind", persist_directory=folder,
                         embedding_function=embedding,
                         collection_metadata={"hnsw:space": "cosine"})

    def add(self, chunks):
        """Add in small batches; remove the old copy only after all batches succeed."""
        source = chunks[0].metadata["source"]
        old = self.db.get(where={"source": source})["ids"]
        ids = [str(uuid.uuid4()) for _ in chunks]
        for chunk, chunk_id in zip(chunks, ids):
            chunk.metadata["id"] = chunk_id
        try:
            for i in range(0, len(chunks), 20):
                with_retry(lambda: self.db.add_documents(chunks[i:i + 20], ids=ids[i:i + 20]))
        except Exception:
            self.db.delete(ids=ids)
            raise
        if old:
            self.db.delete(ids=old)

    @staticmethod
    def _filter(sources):
        return {"source": {"$in": list(sources)}} if sources else None

    def get(self, sources=None):
        data = self.db.get(where=self._filter(sources))
        return [Document(page_content=t, metadata=m)
                for t, m in zip(data["documents"], data["metadatas"])]

    def similar(self, query, k, sources=None):
        return with_retry(lambda: self.db.similarity_search(
            query, k=k, filter=self._filter(sources)))

    def documents(self):
        names = [m["source"] for m in self.db.get(include=["metadatas"])["metadatas"]]
        return [{"source": n, "chunks": names.count(n)} for n in sorted(set(names))]

    def delete(self, source) -> bool:
        ids = self.db.get(where={"source": source})["ids"]
        if ids:
            self.db.delete(ids=ids)
        return bool(ids)
