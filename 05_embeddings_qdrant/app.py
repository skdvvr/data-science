"""Text search API. Qdrant server recommended for concurrent processes."""
from contextlib import asynccontextmanager
import os
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse

ROOT = Path(__file__).resolve().parent


@asynccontextmanager
async def lifespan(app):
    import torch
    from sentence_transformers import SentenceTransformer
    from retrieval import connect, Search
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "4")))
    path = Path(os.environ.get("MODEL_PATH", str(ROOT / "artifacts/model_finetuned")))
    client = connect(os.environ.get("QDRANT_URL"), os.environ.get("QDRANT_PATH", str(ROOT / "artifacts/qdrant")))
    try:
        model = SentenceTransformer(str(path), device="cpu")
        app.state.search = Search(client, os.environ.get("QDRANT_COLLECTION", "products_finetuned"), model, path)
        yield
    finally:
        client.close()


app = FastAPI(title="Семантический поиск товаров", lifespan=lifespan)


@app.get("/", response_class=HTMLResponse)
def home():
    return (ROOT / "frontend.html").read_text(encoding="utf-8")


@app.get("/search")
def search(q: str = Query(min_length=1, max_length=4000), top_k: int = Query(default=10, ge=1, le=100)):
    try:
        return app.state.search.search(q, top_k)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
