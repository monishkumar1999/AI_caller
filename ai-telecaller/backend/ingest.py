import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_community.embeddings.fastembed import FastEmbedEmbeddings
from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings
from langchain_postgres import PGVector
from langchain_text_splitters import RecursiveCharacterTextSplitter

COLLECTION_NAME = os.getenv("RAG_COLLECTION_NAME", "telecaller_kb").strip() or "telecaller_kb"


def _int_env(name: str, default: int, minimum: int = 0) -> int:
    raw = os.getenv(name, str(default)).strip()
    try:
        return max(minimum, int(raw))
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got '{raw}'.") from exc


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
        return FastEmbedEmbeddings(
            model_name=os.getenv("LOCAL_EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
        )

    raise ValueError(
        f"Unsupported EMBEDDING_PROVIDER '{provider}'. Choose from: auto, local, openai, ollama."
    )


def load_documents(file_path: Path):
    """Load a .txt or .pdf file using the appropriate LangChain loader."""
    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        loader = PyPDFLoader(str(file_path))
    elif suffix == ".txt":
        loader = TextLoader(str(file_path), encoding="utf-8")
    else:
        raise ValueError(f"Unsupported file type '{suffix}'. Only .txt and .pdf are supported.")
    return loader.load()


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
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = splitter.split_documents(documents)

    if not chunks:
        raise ValueError(f"No text chunks were extracted from {file_path.name}.")

    embeddings = get_embeddings()
    PGVector.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        connection=database_url,
        pre_delete_collection=True,
    )
    return len(chunks)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Usage: uv run ingest.py <path-to-txt-or-pdf>")
    target = Path(sys.argv[1])
    count = ingest_file(target)
    print(f"Ingested {count} chunks from '{target}' into collection '{COLLECTION_NAME}'.")
