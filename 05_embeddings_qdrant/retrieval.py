"""Normalized text embeddings, Qdrant indexing and retrieval metrics."""
import numpy as np
from qdrant_client import QdrantClient, models

from catalog import PREPROCESS_VERSION, clean, digest, model_digest


def connect(url=None, path="artifacts/qdrant"):
    return QdrantClient(url=url) if url else QdrantClient(path=str(path))


def encode(model, texts, batch_size=32):
    vectors = np.asarray(model.encode(texts, batch_size=batch_size,
                                     normalize_embeddings=True, show_progress_bar=False), dtype=np.float32)
    if vectors.ndim != 2 or not np.isfinite(vectors).all() or (np.linalg.norm(vectors, axis=1) < 1e-8).any():
        raise ValueError("Invalid embeddings")
    return vectors


def index(client, collection, model, model_path, products, batch_size=32, recreate=False):
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    exists = client.collection_exists(collection)
    if exists and not recreate:
        raise ValueError("Collection exists. Use a new name or explicitly pass --recreate")
    fingerprint = model_digest(model_path)
    dimension = model.get_sentence_embedding_dimension()
    metadata = {"model_sha256": fingerprint, "preprocess": PREPROCESS_VERSION,
                "catalog_sha256": digest(products), "expected_points": len(products)}
    # Validate model and inputs before touching an existing collection.
    first_vectors = encode(model, [p["text"] for p in products[:batch_size]], batch_size)
    if first_vectors.shape[1] != dimension:
        raise ValueError("Unexpected embedding dimension")
    if exists:
        client.delete_collection(collection)
    client.create_collection(collection, vectors_config={
        "text": models.VectorParams(size=dimension, distance=models.Distance.COSINE)})
    for start in range(0, len(products), batch_size):
        batch = products[start:start + batch_size]
        vectors = first_vectors if start == 0 else encode(model, [p["text"] for p in batch], batch_size)
        client.upsert(collection, points=[models.PointStruct(
            id=p["point_id"], vector={"text": v.tolist()},
            payload={**p, "_index": metadata}) for p, v in zip(batch, vectors)], wait=True)
    return {**metadata, "collection": collection, "points": client.count(collection, exact=True).count,
            "dimension": dimension}


class Search:
    def __init__(self, client, collection, model, model_path):
        self.client, self.collection, self.model = client, collection, model
        points, _ = client.scroll(collection, limit=1, with_payload=True)
        if not points:
            raise ValueError("Collection is empty; run index first")
        meta = points[0].payload.get("_index", {})
        if meta.get("model_sha256") != model_digest(model_path) or meta.get("preprocess") != PREPROCESS_VERSION:
            raise ValueError("Index uses different model/preprocessing; reindex with the selected model")
        if client.count(collection, exact=True).count != meta.get("expected_points"):
            raise ValueError("Incomplete index; reindex before searching")

    def search(self, query, top_k=10):
        query = clean(query)
        if not query or len(query) > 4000:
            raise ValueError("Query must contain 1–4000 characters after preprocessing")
        if not 1 <= top_k <= 100:
            raise ValueError("top_k must be in [1, 100]")
        vector = encode(self.model, [query])[0].tolist()
        result = self.client.query_points(self.collection, query=vector, using="text",
                                          limit=top_k, with_payload=True).points
        return [{"id": p.payload["ID"], "score": p.score, "name": p.payload["name"],
                 "category_name": p.payload["category_name"],
                 "description": p.payload["description"]} for p in result]


def evaluate(model, products, queries, k=10):
    """Exact cosine ranking over the full corpus; no Qdrant/server required."""
    corpus = encode(model, [p["text"] for p in products])
    query_vectors = encode(model, [clean(q["query"]) for q in queries])
    scores = query_vectors @ corpus.T
    totals = {"hit_rate@1": [], f"hit_rate@{k}": [], f"recall@{k}": [], f"mrr@{k}": [],
              "positive_cosine": [], "negative_cosine": []}
    ids = [p["ID"] for p in products]
    for row, similarities in zip(queries, scores):
        relevant = set(row["relevant_ids"])
        ranking = np.argsort(-similarities, kind="stable")[:k]
        hits = [ids[i] in relevant for i in ranking]
        totals["hit_rate@1"].append(float(hits[0]))
        totals[f"hit_rate@{k}"].append(float(any(hits)))
        totals[f"recall@{k}"].append(sum(hits) / len(relevant))
        totals[f"mrr@{k}"].append(next((1 / (i + 1) for i, hit in enumerate(hits) if hit), 0.0))
        mask = np.array([pid in relevant for pid in ids])
        if not mask.any() or mask.all():
            raise ValueError("Evaluation needs relevant and nonrelevant products")
        totals["positive_cosine"].append(float(similarities[mask].mean()))
        totals["negative_cosine"].append(float(similarities[~mask].mean()))
    if not queries:
        raise ValueError("Empty query split")
    return {"queries": len(queries), **{key: float(np.mean(value)) for key, value in totals.items()}}
