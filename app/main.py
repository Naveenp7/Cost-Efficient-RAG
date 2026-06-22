"""
FastAPI application entry point for the RAG service.

Endpoints:
  POST /ingest   — Trigger document ingestion pipeline
  POST /query    — Ask a question against the indexed documents
  GET  /health   — Health check with vector count and model info
  GET  /chunks   — Inspect stored chunks by source file

Includes CORS middleware (all origins) and request-logging middleware.
"""

import logging
import time
from typing import Optional

from fastapi import FastAPI, Query, Request, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from app.config import get_settings, setup_logging
from app.ingest import ingest_path
from app.chain import query as rag_query
from app.retriever import get_collection_count, get_vector_store

# ---------------------------------------------------------------------------
# Bootstrap logging on import so it is active before the first request
# ---------------------------------------------------------------------------
setup_logging()
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------
app = FastAPI(
    title="Cost-Efficient RAG API",
    description="Retrieval-Augmented Generation service powered by ChromaDB, "
                "HuggingFace embeddings, and Groq LLaMA3.",
    version="1.0.0",
)

# ---------------------------------------------------------------------------
# CORS — allow all origins for local development
# ---------------------------------------------------------------------------
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Request-logging middleware
# ---------------------------------------------------------------------------
@app.middleware("http")
async def log_requests(request: Request, call_next):
    """Log method, path, status code, and latency for every request."""
    start = time.time()
    response = await call_next(request)
    elapsed_ms = (time.time() - start) * 1000
    logger.info(
        "HTTP %s %s — status=%d, latency=%.1fms",
        request.method,
        request.url.path,
        response.status_code,
        elapsed_ms,
    )
    return response


# ---------------------------------------------------------------------------
# Request / Response models
# ---------------------------------------------------------------------------
class IngestRequest(BaseModel):
    path: str


class IngestResponse(BaseModel):
    status: str
    inserted: int
    skipped: int
    time_seconds: float


class QueryRequest(BaseModel):
    question: str
    top_k: int = 5
    filter: Optional[dict] = None


class HealthResponse(BaseModel):
    status: str
    vector_count: int
    embed_model: str
    llm_model: str


class ChunkItem(BaseModel):
    id: str
    source: str
    chunk_index: int
    file_type: str
    content_preview: str


# ---------------------------------------------------------------------------
# POST /ingest
# ---------------------------------------------------------------------------
@app.post("/ingest", response_model=IngestResponse)
async def ingest_endpoint(req: IngestRequest):
    """
    Trigger the document ingestion pipeline on the given path.

    Accepts a directory or a single file.  Returns counts of inserted
    and skipped (duplicate) chunks plus wall-clock time.
    """
    logger.info("Ingest request for path: %s", req.path)
    summary = ingest_path(req.path)
    return IngestResponse(
        status="ok",
        inserted=summary["inserted"],
        skipped=summary["skipped"],
        time_seconds=summary["time_seconds"],
    )


# ---------------------------------------------------------------------------
# POST /query
# ---------------------------------------------------------------------------
@app.post("/query")
async def query_endpoint(req: QueryRequest):
    """
    Answer a question using the RAG pipeline.

    Retrieves top-k chunks from ChromaDB, generates an answer via Groq,
    and returns the full structured response with latency and token metrics.
    """
    result = rag_query(
        question=req.question,
        top_k=req.top_k,
        filter_dict=req.filter,
    )
    
    if result.get("error") is not None:
        logger.error("Query failed: %s", result["error"])
        raise HTTPException(
            status_code=502,
            detail=f"LLM generation failed: {result['error']}"
        )

    logger.info(
        "Query — question='%.80s', latency=%.1fms, chunks=%d, tokens=%d",
        req.question,
        result["latency_ms"],
        result["chunk_count"],
        result["total_tokens"],
    )
    return result


# ---------------------------------------------------------------------------
# GET /health
# ---------------------------------------------------------------------------
@app.get("/health", response_model=HealthResponse)
async def health_endpoint():
    """
    Health check that reports the current vector count and model info.

    The vector_count reflects the actual number of vectors in ChromaDB,
    not a cached value.
    """
    settings = get_settings()
    count = get_collection_count()
    return HealthResponse(
        status="ok",
        vector_count=count,
        embed_model=settings.EMBED_MODEL,
        llm_model=settings.LLM_MODEL,
    )


# ---------------------------------------------------------------------------
# GET /chunks
# ---------------------------------------------------------------------------
@app.get("/chunks")
async def chunks_endpoint(
    source: Optional[str] = Query(None, description="Filter by source filename"),
    limit: int = Query(10, description="Max chunks to return"),
):
    """
    Return stored chunks with metadata for debugging / inspection.

    Optionally filter by source filename and cap the result count.
    """
    vs = get_vector_store()
    collection = vs._collection

    # Build a where-filter if source is specified
    where = {"source": source} if source else None

    results = collection.get(
        where=where,
        limit=limit,
        include=["metadatas", "documents"],
    )

    items = []
    ids = results.get("ids", [])
    metadatas = results.get("metadatas", [])
    documents = results.get("documents", [])

    for i in range(len(ids)):
        meta = metadatas[i] if i < len(metadatas) else {}
        doc = documents[i] if i < len(documents) else ""
        items.append(
            {
                "id": ids[i],
                "source": meta.get("source", "unknown"),
                "chunk_index": meta.get("chunk_index", 0),
                "file_type": meta.get("file_type", "unknown"),
                "content_preview": (doc[:100] if doc else ""),
            }
        )

    return items
