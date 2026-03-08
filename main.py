from fastapi import FastAPI
from pydantic import BaseModel

from dataset_loader import load_dataset
from embeddings import get_embedding
from vector_store import VectorStore
from cache import SemanticCache


app = FastAPI(title="Semantic Cache API")


# ----------------------------
# Initialize components
# ----------------------------

cache = SemanticCache()
vector_store = VectorStore(dimension=384)

print("Loading dataset...")

texts, labels = load_dataset()

# Build vector store from dataset
for text in texts[:2000]:   # limit for speed
    embedding = get_embedding(text)
    vector_store.add(text, embedding)

print("Dataset loaded into vector store")


# ----------------------------
# Request schema
# ----------------------------

class QueryRequest(BaseModel):
    query: str


# ----------------------------
# POST /query
# ----------------------------

@app.post("/query")
def query_api(request: QueryRequest):

    query_text = request.query

    # Convert query to embedding
    query_embedding = get_embedding(query_text)

    # Check semantic cache
    hit, matched_query, score, data = cache.lookup(query_embedding)

    if hit:
        return {
            "query": query_text,
            "cache_hit": True,
            "matched_query": matched_query,
            "similarity_score": float(score),
            "result": data["result"],
            "dominant_cluster": data["cluster"]
        }

    # Cache miss → search vector store
    result, score = vector_store.search(query_embedding)

    # Temporary cluster value (can connect clustering later)
    cluster = 0

    # Store in cache
    cache.store(query_text, query_embedding, result, cluster)

    return {
        "query": query_text,
        "cache_hit": False,
        "matched_query": None,
        "similarity_score": float(score),
        "result": result,
        "dominant_cluster": cluster
    }


# ----------------------------
# GET /cache/stats
# ----------------------------

@app.get("/cache/stats")
def cache_stats():
    return cache.stats()


# ----------------------------
# DELETE /cache
# ----------------------------

@app.delete("/cache")
def clear_cache():
    cache.clear()
    return {"message": "Cache cleared successfully"}