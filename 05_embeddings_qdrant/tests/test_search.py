"""Real local Qdrant integration with tiny deterministic embeddings, no network."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
from qdrant_client import QdrantClient, models
from fastapi.testclient import TestClient

from catalog import clean, load_catalog, load_queries, product_text
from retrieval import Search, index, evaluate


class TinyEncoder:
    def get_sentence_embedding_dimension(self):
        return 2

    def encode(self, texts, **kwargs):
        return np.array([[1., 0.] if "краска" in t.lower() else [0., 1.] for t in texts])


class SearchTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.weights = self.root / "model"
        self.weights.mkdir()
        (self.weights / "model.safetensors").write_bytes(b"test weights, never loaded")
        path = self.root / "catalog.csv"
        self.fields = ["ID", "name", "description", "category_name"]
        self.rows = [{"ID": "sku-paint", "name": "Краска", "description": "<b>Белая</b>", "category_name": "краска"},
                     {"ID": "sku-sink", "name": "Раковина", "description": "", "category_name": "мойка"}]
        self.write_rows(path, self.rows)
        self.products = load_catalog(path)
        self.client = QdrantClient(":memory:")
        self.addCleanup(self.client.close)
        self.model = TinyEncoder()

    def write_rows(self, path, rows):
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=self.fields)
            writer.writeheader()
            writer.writerows(rows)

    def build(self):
        return index(self.client, "products", self.model, self.weights, self.products, batch_size=1)

    def test_preprocessing_and_schema(self):
        self.assertEqual(clean(" <b>Кран</b>&nbsp;  для\nкухни "), "Кран для кухни")
        self.assertNotIn("nan", product_text({"name": "Товар", "description": None}))
        self.assertEqual(self.products[0]["description"], "Белая")
        path = self.root / "bad.csv"
        self.write_rows(path, [self.rows[0], self.rows[0]])
        with self.assertRaisesRegex(ValueError, "duplicate ID"):
            load_catalog(path)
        path.write_text("name\nitem\n")
        with self.assertRaisesRegex(ValueError, "CSV requires"):
            load_catalog(path)

    def test_real_qdrant_ranking_and_no_query_insertion(self):
        self.assertEqual(self.build()["points"], 2)
        search = Search(self.client, "products", self.model, self.weights)
        self.assertEqual(search.search("  краска  ", 1)[0]["id"], "sku-paint")
        self.assertEqual(search.search("раковина", 1)[0]["id"], "sku-sink")
        self.assertEqual(self.client.count("products", exact=True).count, 2)
        for query, k in [(" ", 1), ("краска", 0), ("краска", 101)]:
            with self.assertRaises(ValueError):
                search.search(query, k)
        with self.assertRaisesRegex(ValueError, "exists"):
            self.build()
        index(self.client, "products", self.model, self.weights, self.products, recreate=True)
        self.assertEqual(self.client.count("products", exact=True).count, 2)

    def test_model_mismatch_and_partial_index(self):
        self.build()
        (self.weights / "model.safetensors").write_bytes(b"different weights at the same path")
        with self.assertRaisesRegex(ValueError, "different model"):
            Search(self.client, "products", self.model, self.weights)
        (self.weights / "model.safetensors").write_bytes(b"test weights, never loaded")
        self.client.delete("products", models.PointIdsList(points=[self.products[1]["point_id"]]), wait=True)
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            Search(self.client, "products", self.model, self.weights)

    def test_retrieval_metrics_and_split_validation(self):
        qs = [{"query": q, "split": split, "relevant_ids": ["sku-paint"]}
              for q, split in [("краска", "train"), ("белая краска", "validation"), ("краска белая", "test")]]
        path = self.root / "queries.json"
        path.write_text(json.dumps(qs))
        load_queries(path, self.products)
        metrics = evaluate(self.model, self.products, qs)
        self.assertEqual(metrics["hit_rate@1"], 1.)
        self.assertEqual(metrics["mrr@10"], 1.)
        self.assertEqual(metrics["recall@10"], 1.)
        qs[-1]["query"] = " КРАСКА "
        path.write_text(json.dumps(qs))
        with self.assertRaisesRegex(ValueError, "unique across splits"):
            load_queries(path, self.products)

    def test_http_validation_and_results(self):
        from app import app
        self.build()
        app.state.search = Search(self.client, "products", self.model, self.weights)
        # Without a context manager TestClient does not run the production lifespan.
        client = TestClient(app)
        self.addCleanup(client.close)
        self.assertEqual(client.get("/search", params={"q": "краска", "top_k": 1}).json()[0]["id"], "sku-paint")
        for params in [{"q": " "}, {"q": "краска", "top_k": 0}, {}]:
            self.assertEqual(client.get("/search", params=params).status_code, 422)
        self.assertEqual(client.get("/").status_code, 200)


if __name__ == "__main__":
    unittest.main()
