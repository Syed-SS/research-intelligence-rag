
import os
from pathlib import Path

from dotenv import load_dotenv
from contextvars import ContextVar
from contextlib import contextmanager
from lightrag import LightRAG
from lightrag.llm.openai import openai_complete_if_cache, openai_embed
from lightrag.utils import EmbeddingFunc


# ---------------------------------------------------------
# Project configuration
# ---------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_WORKING_DIR = BASE_DIR / "rag_storage_test"

LLM_MODEL = "gpt-4o-mini"
EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIMENSION = 1536
EMBEDDING_MAX_TOKEN_SIZE = 8192

# Preserve environment variables supplied by deployment platforms.
load_dotenv(dotenv_path=BASE_DIR / ".env", override=False)


_VISITOR_API_KEY = ContextVar("visitor_openai_api_key", default=None)


@contextmanager
def visitor_api_key(api_key: str):
    """Bind a visitor key to the current request context."""

    if not isinstance(api_key, str) or not api_key.strip():
        raise ValueError("A non-empty visitor API key is required.")
    token = _VISITOR_API_KEY.set(api_key.strip())
    try:
        yield
    finally:
        _VISITOR_API_KEY.reset(token)


# ---------------------------------------------------------
# Environment validation
# ---------------------------------------------------------

def get_api_key() -> str:
    visitor_key = _VISITOR_API_KEY.get()
    if not visitor_key:
        raise RuntimeError(
            "No request-scoped OpenAI API key is active. "
            "Live RAG requires the visitor's own session key."
        )
    return visitor_key


# ---------------------------------------------------------
# OpenAI LLM
# ---------------------------------------------------------

async def llm_model_func(
    prompt,
    system_prompt=None,
    history_messages=None,
    **kwargs,
):
    return await openai_complete_if_cache(
        model=LLM_MODEL,
        prompt=prompt,
        system_prompt=system_prompt,
        history_messages=history_messages,
        api_key=get_api_key(),
        **kwargs,
    )


# ---------------------------------------------------------
# Create LightRAG instance
# ---------------------------------------------------------

def create_rag(working_dir=None) -> LightRAG:
    storage_path = (
        Path(working_dir)
        if working_dir is not None
        else DEFAULT_WORKING_DIR
    )

    rag = LightRAG(
        working_dir=str(storage_path),
        llm_model_func=llm_model_func,
        embedding_func=EmbeddingFunc(
            embedding_dim=EMBEDDING_DIMENSION,
            max_token_size=EMBEDDING_MAX_TOKEN_SIZE,
            func=lambda texts: openai_embed(
                texts,
                model=EMBEDDING_MODEL,
                api_key=get_api_key(),
            ),
        ),
        llm_model_name=LLM_MODEL,
        enable_llm_cache=False,
    )

    return rag
