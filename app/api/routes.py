# Plain "def" routes: synchronous code, which FastAPI runs in a thread pool.
from fastapi import APIRouter, HTTPException, UploadFile

from app import config, rag
from app.ingest import loaders
from app.llm import chat_model, embeddings
from app.retrieval.reranker import rerank
from app.retrieval.search import search
from app.schemas import ChatRequest, ChatResponse, SearchRequest, UrlRequest
from app.store import VectorStore

router = APIRouter(prefix="/api")
store = VectorStore(config.CHROMA_DIR, embeddings())
llm = chat_model()


def save(chunks):
    store.add(chunks)
    return {"source": chunks[0].metadata["source"], "chunks": len(chunks)}


@router.post("/documents/file", status_code=201)
def upload_file(file: UploadFile):
    data = file.file.read(config.MAX_BYTES + 1)
    return save(loaders.load_file(data, file.filename or ""))


@router.post("/documents/url", status_code=201)
def upload_url(body: UrlRequest):
    return save(loaders.load_url(body.url))


@router.get("/documents")
def list_documents():
    return store.documents()


@router.delete("/documents", status_code=204)
def delete_document(source: str):
    if not store.delete(source):
        raise HTTPException(404, "Document not found.")


@router.post("/chat", response_model=ChatResponse)
def chat(body: ChatRequest):
    history = [m.model_dump() for m in body.history]
    return rag.answer(body.question, history, store, llm, body.sources,
                      rerank if config.USE_RERANKER else None)


@router.post("/search")
def search_only(body: SearchRequest):
    """Shows retrieved chunks. Used for evaluation and debugging."""
    found = search(body.question, store, body.mode,
                   reranker=rerank if body.rerank else None)
    return [{"text": d.page_content, **d.metadata} for d in found]
