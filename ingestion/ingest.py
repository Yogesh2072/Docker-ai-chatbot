from dotenv import load_dotenv

import hashlib
import os
import sys
from pathlib import Path
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient, models

load_dotenv()
# this program is to demonstrate the RAG (Retrieval Augmented Generation) concept using Langchain and Qdrant vector database.
# The program will load a PDF file, split it into smaller chunks, create vector embeddings for each chunk, store them in a Qdrant vector database,
# and then allow the user to ask questions based on the content of the PDF file.
# The AI assistant will answer the user's query based on the context retrieved from the PDF file along with page contents and page number.
#
# The ingestion is idempotent: a SHA-256 hash of the PDF is stored in every chunk's metadata.
# If chunks with the same hash already exist in Qdrant, the PDF is skipped (no embedding cost).
# If the PDF content changed, its old chunks are deleted and it is re-embedded.

# Defaults to the local Qdrant; docker-compose sets QDRANT_URL=http://vector-db:6333
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
COLLECTION_NAME = "learning_rag"

# PDFs live in the data/ folder at the project root (one level above this ingestion/ folder).
# Pass a different PDF path as a command-line argument to ingest another file.
DATA_DIR = Path(__file__).resolve().parent.parent / "data"
pdf_path = DATA_DIR / "nodejs.pdf"


def file_sha256(path: Path) -> str:
    """Return the SHA-256 hash of a file's contents (reads in blocks to handle big PDFs)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def has_points(client: QdrantClient, key: str, value: str) -> bool:
    """True if the collection holds at least one point whose payload `key` equals `value`."""
    result = client.count(
        collection_name=COLLECTION_NAME,
        count_filter=models.Filter(
            must=[models.FieldCondition(key=key, match=models.MatchValue(value=value))]
        ),
        exact=True,
    )
    return result.count > 0


def ingest_pdf(path: Path) -> None:
    client = QdrantClient(url=QDRANT_URL)
    pdf_hash = file_sha256(path)
    source = str(path)

    if client.collection_exists(COLLECTION_NAME):
        # LangChain stores document metadata under the "metadata" payload key
        if has_points(client, "metadata.file_hash", pdf_hash):
            print(f"'{path.name}' is already embedded (hash {pdf_hash[:12]}...). Skipping.")
            return

        # Same file path but different/missing hash -> stale chunks; remove them before re-embedding
        if has_points(client, "metadata.source", source):
            print(f"'{path.name}' changed (or was ingested before hashing). Removing old chunks...")
            client.delete(
                collection_name=COLLECTION_NAME,
                points_selector=models.FilterSelector(
                    filter=models.Filter(
                        must=[models.FieldCondition(key="metadata.source", match=models.MatchValue(value=source))]
                    )
                ),
            )

    # Load this file in python program
    loader = PyPDFLoader(file_path=path)
    docs = loader.load()

    #Split the docs into smaller chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=400 #chunks will have 400 characters of overlap with the previous chunk
    )
    chunks = text_splitter.split_documents(documents=docs)

    # Tag every chunk with the file hash so the next run can detect it
    for chunk in chunks:
        chunk.metadata["file_hash"] = pdf_hash
        chunk.metadata["source"] = source

    # Vector Embeddings
    embedding_model = OpenAIEmbeddings(
        model="text-embedding-3-large"
    )

    QdrantVectorStore.from_documents(
        documents=chunks,
        embedding=embedding_model,
        url=QDRANT_URL,
        collection_name=COLLECTION_NAME
    )

    print(f"Indexed {len(chunks)} chunks from '{path.name}'.")


if __name__ == "__main__":
    # python -m ingestion.ingest [path/to/file.pdf]
    ingest_pdf(Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else pdf_path)
