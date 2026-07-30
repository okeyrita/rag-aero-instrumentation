import os
from dotenv import load_dotenv

load_dotenv()

QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
QDRANT_PORT = int(os.getenv("QDRANT_PORT", 6333))
COLLECTION_NAME = "documents"
VECTOR_SIZE = 384  # for sentence-transformers/all-MiniLM-L6-v2
LLM_API_KEY = os.getenv("LLM_API_KEY")
