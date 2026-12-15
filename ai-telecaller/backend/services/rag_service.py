import os
from pathlib import Path
from typing import Any

import psycopg
from dotenv import load_dotenv
from fastembed import TextEmbedding
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings
from langchain_postgres import PGVector
from langchain_text_splitters import RecursiveCharacterTextSplitter

COLLECTION_NAME = os.getenv("RAG_COLLECTION_NAME", "telecaller_kb").strip() or "telecaller_kb"

_vector_store: PGVector | None = None


def _int_env(name: str, default: int, minimum: int = 0) -> int:
    raw = os.getenv(name, str(default)).strip()
    try:
        return max(minimum, int(raw))
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got '{raw}'.") from exc


class _LocalFastEmbedEmbeddings(Embeddings):
    """Direct fastembed TextEmbedding wrapper avoiding langchain_community version-string bug."""

    def __init__(self, model_name: str):
        self._model = TextEmbedding(model_name=model_name)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [vec.tolist() for vec in self._model.embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self._model.embed([text]))).tolist()


def get_embeddings() -> Embeddings:
    """Return the configured embedding model (OpenAI, Ollama, or local FastEmbed)."""
    provider = os.getenv("EMBEDDING_PROVIDER", "auto").strip().lower()
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()

    if provider == "openai" or (provider == "auto" and openai_key):
        if not openai_key:
            raise RuntimeError("OPENAI_API_KEY is required when EMBEDDING_PROVIDER=openai.")
        return OpenAIEmbeddings(model=os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small"))

    if provider == "ollama":
        return OpenAIEmbeddings(
            model=os.getenv("OLLAMA_EMBEDDING_MODEL", "nomic-embed-text"),
            base_url=os.getenv("OLLAMA_BASE_URL", "http://host.docker.internal:11434/v1"),
            api_key="ollama",
        )

    if provider in {"local", "fastembed", "auto"}:
        return _LocalFastEmbedEmbeddings(
            model_name=os.getenv("LOCAL_EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
        )

    raise ValueError(
        f"Unsupported EMBEDDING_PROVIDER '{provider}'. Choose from: auto, local, openai, ollama."
    )


def load_documents(file_path: Path):
    """Load a .txt or .pdf file using the appropriate LangChain loader."""
    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        return PyPDFLoader(str(file_path)).load()
    if suffix == ".txt":
        return TextLoader(str(file_path), encoding="utf-8").load()
    raise ValueError(f"Unsupported file type '{suffix}'. Only .txt and .pdf are supported.")


def ingest_file(file_path: Path) -> int:
    """Split a document and store embeddings in PostgreSQL pgvector."""
    load_dotenv()

    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        raise RuntimeError("DATABASE_URL is not set in the environment or .env file.")
    if not file_path.exists():
        raise FileNotFoundError(f"Input file not found: {file_path}")

    documents = load_documents(file_path)
    chunk_size = _int_env("RAG_CHUNK_SIZE", 800, minimum=100)
    chunk_overlap = min(_int_env("RAG_CHUNK_OVERLAP", 120, minimum=0), chunk_size - 1)
    chunks = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    ).split_documents(documents)

    if not chunks:
        raise ValueError(f"No text chunks were extracted from {file_path.name}.")

    PGVector.from_documents(
        documents=chunks,
        embedding=get_embeddings(),
        collection_name=COLLECTION_NAME,
        connection=database_url,
        pre_delete_collection=True,
    )
    reset_vector_store()
    return len(chunks)


def get_vector_store() -> PGVector:
    """Lazily initialize the async PGVector store."""
    global _vector_store
    if _vector_store is None:
        database_url = os.getenv("DATABASE_URL")
        if not database_url:
            raise RuntimeError("DATABASE_URL is not set in the environment or .env file.")
        _vector_store = PGVector(
            embeddings=get_embeddings(),
            collection_name=COLLECTION_NAME,
            connection=database_url,
            async_mode=True,
        )
    return _vector_store


def reset_vector_store() -> None:
    """Clear the cached PGVector store after re-ingestion."""
    global _vector_store
    _vector_store = None


def get_rag_top_k() -> int:
    """Return the configured number of RAG chunks to retrieve from pgvector."""
    return _int_env("RAG_TOP_K", 8, minimum=1)


async def lookup_knowledge_base(query: str, k: int | None = None) -> list[str]:
    """Search the company knowledge base for the top matching chunks."""
    top_k = k if k is not None else get_rag_top_k()
    docs = await get_vector_store().asimilarity_search(query, k=top_k)
    return [doc.page_content for doc in docs]


def _pg_conninfo() -> str:
    url = os.getenv("DATABASE_URL", "").strip()
    if not url:
        raise RuntimeError("DATABASE_URL is not set in the environment or .env file.")
    return url.replace("postgresql+psycopg://", "postgresql://", 1)


async def get_knowledge_stats() -> dict[str, Any]:
    """Return current chunk count and distinct source filenames in pgvector."""
    try:
        async with await psycopg.AsyncConnection.connect(_pg_conninfo()) as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    SELECT COUNT(*),
                           COALESCE(array_agg(DISTINCT e.cmetadata->>'source') FILTER (WHERE e.cmetadata->>'source' IS NOT NULL), '{}')
                    FROM langchain_pg_embedding e
                    JOIN langchain_pg_collection c ON c.uuid = e.collection_id
                    WHERE c.name = %s;
                    """,
                    (COLLECTION_NAME,),
                )
                row = await cur.fetchone()
        chunks = int(row[0]) if row else 0
        raw_sources = list(row[1]) if row and row[1] else []
        sources = sorted({Path(s).name for s in raw_sources if s})
        return {"collection": COLLECTION_NAME, "chunks": chunks, "sources": sources}
    except psycopg.errors.UndefinedTable:
        return {"collection": COLLECTION_NAME, "chunks": 0, "sources": []}


async def clear_knowledge_base() -> int:
    """Delete all stored RAG chunks for the active collection."""
    try:
        async with await psycopg.AsyncConnection.connect(_pg_conninfo()) as conn:
            async with conn.cursor() as cur:
                await cur.execute(
                    """
                    DELETE FROM langchain_pg_embedding e
                    USING langchain_pg_collection c
                    WHERE c.uuid = e.collection_id AND c.name = %s;
                    """,
                    (COLLECTION_NAME,),
                )
                deleted = cur.rowcount or 0
            await conn.commit()
    except psycopg.errors.UndefinedTable:
        deleted = 0
    reset_vector_store()
    return deleted
