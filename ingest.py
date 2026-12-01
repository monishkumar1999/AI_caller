import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_openai import OpenAIEmbeddings
from langchain_postgres import PGVector
from langchain_text_splitters import RecursiveCharacterTextSplitter

COLLECTION_NAME = "telecaller_kb"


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


def ingest(file_path: Path) -> None:
    """Split the document and store embeddings in PostgreSQL pgvector."""
    load_dotenv()

    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        raise RuntimeError("DATABASE_URL is not set in the environment or .env file.")
    if not os.getenv("OPENAI_API_KEY"):
        raise RuntimeError("OPENAI_API_KEY is not set in the environment or .env file.")

    if not file_path.exists():
        raise FileNotFoundError(f"Input file not found: {file_path}")

    documents = load_documents(file_path)
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(documents)

    if not chunks:
        raise ValueError(f"No text chunks were extracted from {file_path}.")

    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    PGVector.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        connection=database_url,
        pre_delete_collection=True,
    )
    print(f"Ingested {len(chunks)} chunks from '{file_path}' into collection '{COLLECTION_NAME}'.")


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("sample_data.txt")
    ingest(target)
