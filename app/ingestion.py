import uuid
from pathlib import Path
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import models
from fastembed import TextEmbedding
from app.vector_store import upsert_chunks, init_collection

embedder = TextEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2")


def extract_text(pdf_path: Path) -> str:
    reader = PdfReader(pdf_path)
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size,
                                              chunk_overlap=overlap)
    return splitter.split_text(text)


def ingest_pdf(pdf_path: Path, doc_title: str):
    init_collection()
    text = extract_text(pdf_path)
    chunks = chunk_text(text)
    embeddings = list(embedder.embed(chunks))

    points = [
        models.PointStruct(
            id=str(uuid.uuid4()),
            vector=emb.tolist(),
            payload={"text": chunk, "source": doc_title, "chunk_index": i},
        )
        for i, (chunk, emb) in enumerate(zip(chunks, embeddings))
    ]
    upsert_chunks(points)
    return len(points)
