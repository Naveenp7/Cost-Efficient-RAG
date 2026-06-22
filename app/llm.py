"""
LLM wrapper module for the RAG application.

Wraps the Groq API via langchain_groq.ChatGroq.  Every call tracks
and logs token usage (prompt tokens + completion tokens).  API errors
are caught gracefully and returned as structured error responses.
"""

import logging
from typing import Tuple, Optional

from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage

from app.config import get_settings

logger = logging.getLogger(__name__)


def _build_llm() -> ChatGroq:
    """
    Instantiate the Groq-backed LLM with deterministic temperature.

    Temperature is set to 0.0 for evaluation reproducibility.
    """
    settings = get_settings()
    return ChatGroq(
        groq_api_key=settings.GROQ_API_KEY,
        model_name=settings.LLM_MODEL,
        temperature=0.0,
    )


def generate(
    prompt: str,
    system_prompt: str = None,
) -> dict:
    """
    Send a prompt to the Groq LLM and return the response with token usage.

    Parameters
    ----------
    prompt : str
        The user/human prompt to send.
    system_prompt : str, optional
        An optional system-level instruction prepended to the conversation.

    Returns
    -------
    dict
        {
            "text": str,            # generated response text
            "prompt_tokens": int,
            "completion_tokens": int,
            "total_tokens": int,
            "error": str or None,   # non-None only on failure
        }
    """
    settings = get_settings()
    try:
        llm = _build_llm()

        # Build message list
        messages = []
        if system_prompt:
            messages.append(SystemMessage(content=system_prompt))
        messages.append(HumanMessage(content=prompt))

        # Invoke the LLM
        response = llm.invoke(messages)

        # Extract token usage from response metadata
        # LangChain Groq may store usage in different locations depending on version
        usage_metadata = getattr(response, "usage_metadata", None) or {}
        prompt_tokens = usage_metadata.get("input_tokens", 0)
        completion_tokens = usage_metadata.get("output_tokens", 0)

        # Fallback: check response_metadata.token_usage (Groq-specific)
        if prompt_tokens == 0 and completion_tokens == 0:
            resp_meta = getattr(response, "response_metadata", None) or {}
            token_usage = resp_meta.get("token_usage", {})
            prompt_tokens = token_usage.get("prompt_tokens", 0)
            completion_tokens = token_usage.get("completion_tokens", 0)

        total_tokens = prompt_tokens + completion_tokens

        logger.info(
            "LLM call — model=%s, prompt_tokens=%d, completion_tokens=%d, total_tokens=%d",
            settings.LLM_MODEL,
            prompt_tokens,
            completion_tokens,
            total_tokens,
        )

        return {
            "text": response.content,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": total_tokens,
            "error": None,
        }

    except Exception as e:
        logger.error("Groq API error: %s", str(e))
        return {
            "text": "",
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
            "error": str(e),
        }
