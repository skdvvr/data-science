"""Run from this directory: python pipeline.py --help."""
import argparse
import json
from pathlib import Path

from catalog import load_catalog, load_queries, save_json, digest, PREPROCESS_VERSION

ROOT = Path(__file__).resolve().parent


def parser():
    p = argparse.ArgumentParser(description="Product embeddings: preprocessing, fine-tune, Qdrant search")
    p.add_argument("command", choices=["prepare", "download", "train", "index", "search", "evaluate"])
    p.add_argument("--catalog", type=Path, default=ROOT / "data/products.csv")
    p.add_argument("--queries", type=Path, default=ROOT / "data/queries.json")
    p.add_argument("--model", type=Path, default=ROOT / "artifacts/model_finetuned")
    p.add_argument("--base-model", default="sentence-transformers/clip-ViT-B-32-multilingual-v1")
    p.add_argument("--output", type=Path)
    p.add_argument("--collection", default="products_finetuned")
    p.add_argument("--qdrant-url", help="Example: http://localhost:6333; otherwise use local persistent Qdrant")
    p.add_argument("--qdrant-path", type=Path, default=ROOT / "artifacts/qdrant")
    p.add_argument("--recreate", action="store_true", help="Explicitly delete and rebuild selected collection")
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--lr", type=float, default=2e-5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--query")
    p.add_argument("--top-k", type=int, default=10)
    return p


def main():
    p = parser()
    args = p.parse_args()
    if args.command == "prepare":
        products = load_catalog(args.catalog)
        queries = load_queries(args.queries, products)
        save_json(ROOT / "artifacts/products.json", products)
        result = {"products": len(products), "preprocess": PREPROCESS_VERSION,
                  "catalog_sha256": digest(products), "queries_sha256": digest(queries),
                  "splits": {s: sum(q["split"] == s for q in queries) for s in ("train", "validation", "test")}}
        save_json(ROOT / "results/preprocessing.json", result)
    else:
        import torch
        from sentence_transformers import SentenceTransformer
        if args.threads < 1:
            p.error("--threads must be positive")
        torch.set_num_threads(args.threads)
        if args.command == "download":
            target = args.output or ROOT / "artifacts/model_base"
            if target.exists():
                p.error("Output already exists; choose a fresh --output directory")
            SentenceTransformer(args.base_model, device="cpu").save(str(target))
            result = {"model": str(target)}
        elif args.command == "train":
            from train import finetune
            result = finetune(args.base_model, args.output or args.model, load_catalog(args.catalog),
                              load_queries(args.queries, load_catalog(args.catalog)),
                              args.epochs, args.batch_size, args.lr, args.seed)
            save_json(ROOT / "results/training.json", result)
        else:
            from retrieval import connect, index, Search, evaluate
            model = SentenceTransformer(str(args.model), device="cpu")
            if args.command == "evaluate":
                products = load_catalog(args.catalog)
                queries = [q for q in load_queries(args.queries, products) if q["split"] == "test"]
                result = evaluate(model, products, queries)
                save_json(args.output or ROOT / "results/evaluation.json", result)
            else:
                client = connect(args.qdrant_url, args.qdrant_path)
                try:
                    if args.command == "index":
                        result = index(client, args.collection, model, args.model,
                                       load_catalog(args.catalog), args.batch_size, args.recreate)
                        save_json(ROOT / "results" / (args.collection + "_index.json"), result)
                    else:
                        if not args.query:
                            p.error("search requires --query")
                        result = Search(client, args.collection, model, args.model).search(args.query, args.top_k)
                finally:
                    client.close()
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
