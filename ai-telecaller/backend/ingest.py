import sys
from pathlib import Path

from services.rag_service import COLLECTION_NAME, ingest_file

if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("Usage: uv run ingest.py <path-to-txt-or-pdf>")
    target = Path(sys.argv[1])
    count = ingest_file(target)
    print(f"Ingested {count} chunks from '{target}' into collection '{COLLECTION_NAME}'.")
