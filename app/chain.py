"""
RAG chain module — the core query pipeline.

Combines the ChromaDB retriever with the Groq LLM to answer questions
using **only** the retrieved context.  Implements:

  • Citation-aware prompt template
  • No-hallucination guard (detects the fallback phrase)
  • Full structured response with latency and token metrics
"""

import logging
import time

from app.config import get_settings
from app.retriever import get_retriever
from app.llm import generate

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# The exact prompt template specified in the assignment
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = (
    "You are a precise document QA assistant. Answer the user's question "
    "using ONLY the context chunks provided below.\n"
    "For each claim in your answer, cite the source using "
    "[source: <filename>, chunk: <chunk_index>].\n"
    "If the context does not contain sufficient information to answer, "
    "respond exactly with:\n"
    '"I don\'t have enough information to answer this question based on the '
    'provided documents."\n'
    "Do not use any knowledge outside the provided context."
)

NO_INFO_PHRASE = (
    "I don't have enough information to answer this question "
    "based on the provided documents."
)


def _format_context(docs) -> str:
    """
    Format retrieved LangChain Document objects into a numbered context
    string that the LLM can reference by chunk index.
    """
    parts = []
    for i, doc in enumerate(docs):
        source = doc.metadata.get("source", "unknown")
        chunk_idx = doc.metadata.get("chunk_index", i)
        parts.append(
            f"[Chunk {chunk_idx} | Source: {source}]\n{doc.page_content}"
        )
    return "\n\n".join(parts)


def query(
    question: str,
    top_k: int = None,
    filter_dict: dict = None,
) -> dict:
    """
    Run the full RAG pipeline: retrieve → prompt → generate → structure.

    Parameters
    ----------
    question : str
        The user's question.
    top_k : int, optional
        How many chunks to retrieve (default from config).
    filter_dict : dict, optional
        Metadata filter for retrieval, e.g. {"file_type": "pdf"}.

    Returns
    -------
    dict
        The structured response object as specified in Part 5.4.
    """
    settings = get_settings()
    top_k = top_k or settings.TOP_K

    total_start = time.time()

    # ----- 1. Retrieval -----
    retrieval_start = time.time()
    retriever = get_retriever(k=top_k, filter_dict=filter_dict)
    docs = retriever.invoke(question)
    retrieval_ms = (time.time() - retrieval_start) * 1000

    # Build context string
    context = _format_context(docs)

    # Build chunks_used metadata for the response
    chunks_used = []
    for doc in docs:
        chunks_used.append(
            {
                "source": doc.metadata.get("source", "unknown"),
                "chunk_index": doc.metadata.get("chunk_index", 0),
                "content_preview": doc.page_content,
            }
        )

    # ----- 2. Generation -----
    user_prompt = f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"

    generation_start = time.time()
    llm_result = generate(prompt=user_prompt, system_prompt=SYSTEM_PROMPT)
    generation_ms = (time.time() - generation_start) * 1000

    total_ms = (time.time() - total_start) * 1000

    answer = llm_result["text"]

    # ----- 3. No-hallucination guard -----
    grounded = NO_INFO_PHRASE.lower() not in answer.lower()

    # ----- 4. Build structured response -----
    response = {
        "question": question,
        "answer": answer,
        "grounded": grounded,
        "chunks_used": chunks_used,
        "latency_ms": round(total_ms, 2),
        "retrieval_latency_ms": round(retrieval_ms, 2),
        "generation_latency_ms": round(generation_ms, 2),
        "chunk_count": len(docs),
        "prompt_tokens": llm_result["prompt_tokens"],
        "completion_tokens": llm_result["completion_tokens"],
        "total_tokens": llm_result["total_tokens"],
        "error": llm_result["error"],
    }

    # ----- 5. Log the query details -----
    logger.info(
        "QUERY — question='%.80s' | retrieval=%.1fms | generation=%.1fms | "
        "total=%.1fms | chunks=%d | prompt_tok=%d | completion_tok=%d | total_tok=%d",
        question,
        retrieval_ms,
        generation_ms,
        total_ms,
        len(docs),
        llm_result["prompt_tokens"],
        llm_result["completion_tokens"],
        llm_result["total_tokens"],
    )

    return response
