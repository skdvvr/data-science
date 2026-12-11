"""Train the very model used by the loss; select weights on validation only."""
from pathlib import Path
import random
from importlib.metadata import version

import numpy as np
import torch
from sentence_transformers import SentenceTransformer, InputExample, losses
from torch.utils.data import DataLoader

from catalog import digest, save_json
from retrieval import encode, evaluate


def finetune(base_path, output, products, queries, epochs=3, batch_size=8, lr=2e-5, seed=42):
    if epochs < 1 or batch_size < 1 or lr <= 0:
        raise ValueError("epochs, batch_size and learning rate must be positive")
    if Path(output).exists():
        raise ValueError("Output exists; choose a fresh directory to preserve previous weights")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = SentenceTransformer(str(base_path), device="cpu")
    train = [q for q in queries if q["split"] == "train"]
    valid = [q for q in queries if q["split"] == "validation"]
    test = [q for q in queries if q["split"] == "test"]
    report = {"seed": seed, "epochs": epochs, "batch_size": batch_size, "learning_rate": lr,
              "loss": "TripletLoss(cosine, margin=0.2)", "catalog_sha256": digest(products),
              "queries_sha256": digest(queries), "validation_history": []}
    report["versions"] = {p: version(p) for p in ("torch", "sentence-transformers", "transformers", "numpy")}
    report["test_before"] = evaluate(model, products, test)
    baseline = evaluate(model, products, valid)
    best = baseline["mrr@10"]
    report["validation_before"] = baseline
    # The unmodified model is a candidate: training is not guaranteed to improve retrieval.
    model.save(str(output))
    report["selected_epoch"] = 0
    criterion = losses.TripletLoss(model=model,
        distance_metric=losses.TripletDistanceMetric.COSINE, triplet_margin=0.2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    for epoch in range(1, epochs + 1):
        # Hardest base/current-model negative outside the annotated relevant set.
        corpus_vectors = encode(model, [p["text"] for p in products])
        query_vectors = encode(model, [q["query"] for q in train])
        examples = []
        for q, vector in zip(train, query_vectors):
            relevant = set(q["relevant_ids"])
            positives = [p for p in products if p["ID"] in relevant]
            negative_indices = [i for i, p in enumerate(products) if p["ID"] not in relevant]
            if not negative_indices:
                raise ValueError("Training query has no negatives")
            negative = max(negative_indices, key=lambda i: float(corpus_vectors[i] @ vector))
            positive = random.choice(positives)
            examples.append(InputExample(texts=[q["query"], positive["text"], products[negative]["text"]]))
        loader = DataLoader(examples, batch_size=batch_size, shuffle=True,
                            collate_fn=model.smart_batching_collate)
        model.train()
        total_loss = 0.0
        for features, labels in loader:
            optimizer.zero_grad()
            loss = criterion(features, labels)
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()
        metrics = evaluate(model, products, valid)
        report["validation_history"].append({"epoch": epoch, "loss": total_loss / len(loader), **metrics})
        # Prefer the trained checkpoint in a tie, while refusing validation regressions.
        if metrics["mrr@10"] >= best:
            best = metrics["mrr@10"]
            model.save(str(output))
            report["selected_epoch"] = epoch
        print(f"Epoch {epoch}: loss={total_loss / len(loader):.4f}, validation MRR@10={metrics['mrr@10']:.4f}", flush=True)
    selected = SentenceTransformer(str(output), device="cpu")
    report["test_after"] = evaluate(selected, products, test)
    save_json(Path(output).parent / (Path(output).name + "_report.json"), report)
    return report
