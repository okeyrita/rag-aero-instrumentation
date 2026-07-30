from qdrant_client import QdrantClient, models
from app.config import QDRANT_HOST, QDRANT_PORT, COLLECTION_NAME, VECTOR_SIZE

client = QdrantClient(host=QDRANT_HOST, port=QDRANT_PORT)


def init_collection():
    if not client.collection_exists(COLLECTION_NAME):
        client.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=models.VectorParams(
                size=VECTOR_SIZE,
                distance=models.Distance.COSINE,
            ),
        )


def upsert_chunks(points: list[models.PointStruct]):
    client.upsert(collection_name=COLLECTION_NAME, points=points)


def search(query_vector: list[float], top_k: int = 5, filters: dict | None = None):
    query_filter = None
    if filters:
        query_filter = models.Filter(
            must=[models.FieldCondition(key=k, match=models.MatchValue(value=v)) for k, v in filters.items()]
        )
    return client.query_points(
        collection_name=COLLECTION_NAME,
        query=query_vector,
        limit=top_k,
        query_filter=query_filter,
    ).points
