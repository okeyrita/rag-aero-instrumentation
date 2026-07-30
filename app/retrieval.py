from fastembed import TextEmbedding
from app.vector_store import search

embedder = TextEmbedding(model_name="sentence-transformers/all-MiniLM-L6-v2")


def retrieve_context(query: str, top_k: int = 5) -> str:
    query_vector = list(embedder.embed([query]))[0].tolist()
    results = search(query_vector, top_k=top_k)
    chunks = [r.payload["text"] for r in results]
    return "\n\n---\n\n".join(chunks)
