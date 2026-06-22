"""
Retriever module for the RAG application.

Manages the ChromaDB persistent vector store and HuggingFace embeddings.
Provides a `get_retriever()` function that returns a LangChain retriever
with optional metadata filtering (e.g., filter by file_type).
"""

import logging
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from app.config import get_settings

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------
COLLECTION_NAME = "rag_collection"
EMBEDDING_DIMENSIONALITY = 384  # all-MiniLM-L6-v2 produces 384-dim vectors


def _build_embeddings() -> HuggingFaceEmbeddings:
    """
    Instantiate the HuggingFace embedding model specified in config.

    Logs the model name and dimensionality on creation so operators can
    verify the right model is loaded.
    """
    settings = get_settings()
    logger.info(
        "Loading embedding model: %s (dimensionality=%d)",
        settings.EMBED_MODEL,
        EMBEDDING_DIMENSIONALITY,
    )
    return HuggingFaceEmbeddings(
        model_name=settings.EMBED_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def get_vector_store() -> Chroma:
    """
    Return a persistent Chroma vector store backed by disk.

    The collection is created on first call and reused afterwards.
    Data survives server restarts because ChromaDB persists to
    `CHROMA_PERSIST_DIR`.
    """
    settings = get_settings()
    embeddings = _build_embeddings()
    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=settings.CHROMA_PERSIST_DIR,
    )
    return vector_store


def get_retriever(k: int = None, filter_dict: dict = None):
    """
    Build and return a LangChain retriever from the ChromaDB store.

    Parameters
    ----------
    k : int, optional
        Number of top results to retrieve.  Falls back to TOP_K from config.
    filter_dict : dict, optional
        ChromaDB metadata filter, e.g. {"file_type": "pdf"}.
        Passed as the `where` clause to the underlying collection query.

    Returns
    -------
    langchain.schema.BaseRetriever
        A retriever instance ready for use in the RAG chain.
    """
    settings = get_settings()
    k = k or settings.TOP_K
    vs = get_vector_store()

    search_kwargs = {"k": k}
    if filter_dict:
        search_kwargs["filter"] = filter_dict
        logger.info("Retriever created with k=%d, filter=%s", k, filter_dict)
    else:
        logger.info("Retriever created with k=%d (no filter)", k)

    return vs.as_retriever(search_kwargs=search_kwargs)


def get_collection_count() -> int:
    """Return the current number of vectors stored in ChromaDB."""
    vs = get_vector_store()
    # Access the underlying chromadb Collection object
    collection = vs._collection
    return collection.count()
