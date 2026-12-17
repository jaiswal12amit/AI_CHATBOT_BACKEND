import logging

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app import config
from app.api.routes import router
from app.ingest.loaders import IngestError
from app.llm import LLMError
from app.retrieval.reranker import warm_up

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
app = FastAPI(title="DocuMind API")
app.include_router(router)
if config.USE_RERANKER:
    warm_up()


@app.exception_handler(IngestError)
def bad_input(_: Request, exc: IngestError):
    return JSONResponse({"detail": str(exc)}, status_code=400)


@app.exception_handler(LLMError)
def model_down(_: Request, exc: LLMError):
    return JSONResponse({"detail": str(exc)}, status_code=503)


@app.get("/health")
def health():
    return {"status": "ok"}