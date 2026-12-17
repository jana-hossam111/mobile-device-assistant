"""FastAPI app + routes (HTTP concerns only; logic lives in services/)."""
import logging
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException

from app.schema.device import (
    ExtractRequest,
    ExtractResponse,
    SearchRequest,
    SearchResponse,
    SearchResult,
)
from app.services.extraction import ExtractionError, extract_device
from app.services.search import get_indexes, hybrid_search
from app.utils.security import is_suspicious

load_dotenv()
logging.basicConfig(level=logging.INFO)


@asynccontextmanager
async def lifespan(app: FastAPI):
    get_indexes()  # build BM25 + embeddings once at startup
    yield


app = FastAPI(title="Mobile Device Assistant API", version="1.0.0", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/extract", response_model=ExtractResponse)
def extract(body: ExtractRequest):
    if is_suspicious(body.text):  # injection check BEFORE any LLM call
        raise HTTPException(status_code=400, detail="Suspicious input rejected.")
    try:
        device = extract_device(body.text)
    except ExtractionError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        logging.exception("LLM call failed")
        raise HTTPException(status_code=502, detail=f"LLM provider error: {exc}")
    return ExtractResponse(**device.model_dump())


@app.post("/search", response_model=SearchResponse)
def search(body: SearchRequest):
    hits = hybrid_search(body.q, k=3)
    return SearchResponse(results=[SearchResult(document=d, score=s) for d, s in hits])
