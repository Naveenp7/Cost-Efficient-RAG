"""
Document ingestion pipeline for the RAG application.

Supports PDF, HTML, and Markdown files.  Chunks documents using
LangChain's RecursiveCharacterTextSplitter and stores them in ChromaDB
with full metadata (source, chunk_index, file_type, doc_id).

The pipeline is **idempotent**: re-ingesting the same file will not create
duplicate vectors because each chunk is assigned a deterministic `doc_id`
(hash of source path + chunk index) and checked against the store before
insertion.

Can be run as a CLI:
    python -m app.ingest --path ./docs
"""

import argparse
import hashlib
import logging
import os
import time
from pathlib import Path
from typing import List, Tuple

from bs4 import BeautifulSoup
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader

from app.config import get_settings, setup_logging
from app.retriever import get_vector_store

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Supported file extensions
# ---------------------------------------------------------------------------
SUPPORTED_EXTENSIONS = {".pdf", ".html", ".htm", ".md"}


# ---------------------------------------------------------------------------
# Deterministic document ID
# ---------------------------------------------------------------------------
def _make_doc_id(source_path: str, chunk_index: int) -> str:
    """
    Create a deterministic hash from the source file path and chunk index.

    This is used for deduplication: if a chunk with the same doc_id already
    exists in ChromaDB, we skip it during re-ingest.
    """
    # Use relative path from CWD and normalize directory separators to / for cross-host portability
    rel_path = os.path.relpath(source_path)
    normalized_path = rel_path.replace(os.path.sep, "/")
    raw = f"{normalized_path}::{chunk_index}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Document loaders by file type
# ---------------------------------------------------------------------------
def _load_pdf(file_path: str) -> str:
    """Load a PDF file and return its full text content."""
    loader = PyPDFLoader(file_path)
    pages = loader.load()
    return "\n".join(page.page_content for page in pages)


def _load_html(file_path: str) -> str:
    """Load an HTML file, strip tags with BeautifulSoup, return plain text."""
    with open(file_path, "r", encoding="utf-8") as f:
        html = f.read()
    soup = BeautifulSoup(html, "html.parser")
    return soup.get_text(separator="\n", strip=True)


def _load_markdown(file_path: str) -> str:
    """Load a Markdown file as plain text."""
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()


def _detect_file_type(file_path: str) -> str:
    """
    Return a canonical file type string based on extension.

    Returns one of: 'pdf', 'html', 'markdown'
    Raises ValueError for unsupported extensions.
    """
    ext = Path(file_path).suffix.lower()
    if ext == ".pdf":
        return "pdf"
    elif ext in (".html", ".htm"):
        return "html"
    elif ext == ".md":
        return "markdown"
    else:
        raise ValueError(f"Unsupported file extension: {ext}")


def load_document(file_path: str) -> Tuple[str, str]:
    """
    Load a document from disk and return (text_content, file_type).

    Dispatches to the correct loader based on file extension.
    """
    file_type = _detect_file_type(file_path)
    loaders = {
        "pdf": _load_pdf,
        "html": _load_html,
        "markdown": _load_markdown,
    }
    text = loaders[file_type](file_path)
    logger.info("Loaded %s file: %s (%d chars)", file_type, file_path, len(text))
    return text, file_type


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------
def chunk_text(
    text: str,
    source: str,
    file_type: str,
    chunk_size: int = None,
    chunk_overlap: int = None,
) -> List[dict]:
    """
    Split text into chunks and attach metadata to each.

    Each chunk dict contains:
      - content: the chunk text
      - metadata: {source, chunk_index, file_type, doc_id}
    """
    settings = get_settings()
    chunk_size = chunk_size or settings.CHUNK_SIZE
    chunk_overlap = chunk_overlap or settings.CHUNK_OVERLAP

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
    )
    texts = splitter.split_text(text)

    chunks = []
    for i, t in enumerate(texts):
        doc_id = _make_doc_id(source, i)
        chunks.append(
            {
                "content": t,
                "metadata": {
                    "source": os.path.basename(source),
                    "chunk_index": i,
                    "file_type": file_type,
                    "doc_id": doc_id,
                },
            }
        )
    logger.info("Chunked %s into %d chunks (size=%d, overlap=%d)",
                source, len(chunks), chunk_size, chunk_overlap)
    return chunks


# ---------------------------------------------------------------------------
# Idempotent insertion
# ---------------------------------------------------------------------------
def _get_existing_doc_ids(vector_store) -> set:
    """
    Retrieve all doc_ids currently stored in ChromaDB.

    Uses the underlying collection's `get()` method to fetch metadata.
    """
    collection = vector_store._collection
    count = collection.count()
    if count == 0:
        return set()
    # Fetch all existing metadata
    results = collection.get(include=["metadatas"])
    existing_ids = set()
    for meta in results["metadatas"]:
        if "doc_id" in meta:
            existing_ids.add(meta["doc_id"])
    return existing_ids


def ingest_chunks(chunks: List[dict]) -> Tuple[int, int]:
    """
    Insert chunks into ChromaDB, skipping any that already exist.

    Parameters
    ----------
    chunks : list of dict
        Each dict has 'content' and 'metadata' keys.

    Returns
    -------
    (inserted, skipped) : tuple of int
        Count of newly inserted and skipped (duplicate) chunks.
    """
    vs = get_vector_store()
    existing_ids = _get_existing_doc_ids(vs)

    new_texts = []
    new_metadatas = []
    new_ids = []
    skipped = 0

    for chunk in chunks:
        doc_id = chunk["metadata"]["doc_id"]
        if doc_id in existing_ids:
            skipped += 1
            logger.debug("Skipping duplicate chunk: %s", doc_id[:16])
            continue
        new_texts.append(chunk["content"])
        new_metadatas.append(chunk["metadata"])
        new_ids.append(doc_id)

    inserted = len(new_texts)
    if inserted > 0:
        vs.add_texts(texts=new_texts, metadatas=new_metadatas, ids=new_ids)
        logger.info("Inserted %d new chunks into ChromaDB", inserted)
    else:
        logger.info("No new chunks to insert (all %d skipped)", skipped)

    return inserted, skipped


# ---------------------------------------------------------------------------
# Top-level ingestion pipeline
# ---------------------------------------------------------------------------
def ingest_path(path: str) -> dict:
    """
    Ingest a single file or all supported files in a directory.

    Returns a summary dict with total_chunks, inserted, skipped, time_seconds.
    """
    start = time.time()
    path = os.path.abspath(path)
    files_to_process = []

    if os.path.isfile(path):
        files_to_process.append(path)
    elif os.path.isdir(path):
        for root, _dirs, filenames in os.walk(path):
            for fname in sorted(filenames):
                fpath = os.path.join(root, fname)
                ext = Path(fpath).suffix.lower()
                if ext in SUPPORTED_EXTENSIONS:
                    files_to_process.append(fpath)
    else:
        raise FileNotFoundError(f"Path not found: {path}")

    if not files_to_process:
        logger.warning("No supported documents found at: %s", path)
        return {"total_chunks": 0, "inserted": 0, "skipped": 0, "time_seconds": 0.0}

    total_inserted = 0
    total_skipped = 0
    total_chunks = 0

    for fpath in files_to_process:
        logger.info("Processing file: %s", fpath)
        text, file_type = load_document(fpath)
        chunks = chunk_text(text, fpath, file_type)
        total_chunks += len(chunks)
        inserted, skipped = ingest_chunks(chunks)
        total_inserted += inserted
        total_skipped += skipped
        logger.info(
            "  File result — chunks: %d, inserted: %d, skipped: %d",
            len(chunks), inserted, skipped,
        )

    elapsed = time.time() - start
    summary = {
        "total_chunks": total_chunks,
        "inserted": total_inserted,
        "skipped": total_skipped,
        "time_seconds": round(elapsed, 3),
    }
    logger.info(
        "Ingest complete — total: %d, inserted: %d, skipped: %d, time: %.3fs",
        total_chunks, total_inserted, total_skipped, elapsed,
    )
    return summary


# ---------------------------------------------------------------------------
# CLI entry point: python -m app.ingest --path ./docs
# ---------------------------------------------------------------------------
def main():
    """CLI entry point for the ingestion pipeline."""
    setup_logging()

    parser = argparse.ArgumentParser(
        description="Ingest documents into the RAG vector store."
    )
    parser.add_argument(
        "--path",
        type=str,
        required=True,
        help="Path to a single document or a directory of documents.",
    )
    args = parser.parse_args()

    summary = ingest_path(args.path)

    print("\n" + "=" * 60)
    print("INGESTION SUMMARY")
    print("=" * 60)
    print(f"  Total chunks processed : {summary['total_chunks']}")
    print(f"  Newly inserted         : {summary['inserted']}")
    print(f"  Skipped (duplicates)   : {summary['skipped']}")
    print(f"  Time taken             : {summary['time_seconds']:.3f}s")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    main()
