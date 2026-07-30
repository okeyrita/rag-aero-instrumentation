from pathlib import Path
from fastapi import FastAPI, UploadFile
from app.ingestion import ingest_pdf
from app.retrieval import retrieve_context
from app.llm import generate_answer

app = FastAPI(title="RAG PDF Assistant")


@app.post("/ingest")
async def ingest(file: UploadFile):
    save_path = Path("data/docs") / file.filename
    save_path.write_bytes(await file.read())
    n_chunks = ingest_pdf(save_path, doc_title=file.filename)
    return {"status": "ok", "chunks_ingested": n_chunks}


@app.post("/ask")
async def ask(query: str):
    context = retrieve_context(query)
    answer = generate_answer(query, context)
    return {"query": query, "context": context, "answer": answer}
