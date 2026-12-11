"""Shared, versioned preprocessing and explicit query relevance annotations."""
import csv
import hashlib
import html
import json
from pathlib import Path
import re
import unicodedata
import uuid

PREPROCESS_VERSION = "nfkc-html-whitespace-v1"


def clean(value):
    value = html.unescape(str(value or ""))
    value = re.sub(r"<[^>]*>", " ", value)
    return " ".join(unicodedata.normalize("NFKC", value).split()).strip()


def product_text(row):
    # Preserve model numbers, units, punctuation and Russian words.
    return ". ".join(dict.fromkeys(clean(row.get(k)) for k in
                                  ("category_name", "name", "description") if clean(row.get(k))))


def load_catalog(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not {"ID", "name", "description", "category_name"} <= set(reader.fieldnames or []):
            raise ValueError("CSV requires ID, name, description, category_name")
        products, seen = [], set()
        for line, raw in enumerate(reader, 2):
            row = {k: clean(raw.get(k)) for k in
                   ("ID", "name", "description", "category_name", "picture")}
            if not row["ID"] or not row["name"] or not row["category_name"]:
                raise ValueError(f"Line {line}: ID, name and category_name must be nonempty")
            if row["ID"] in seen:
                raise ValueError(f"Line {line}: duplicate ID {row['ID']}")
            seen.add(row["ID"])
            row["text"] = product_text(row)
            row["point_id"] = str(uuid.uuid5(uuid.NAMESPACE_URL, "product:" + row["ID"]))
            products.append(row)
    if not products:
        raise ValueError("Empty catalog")
    return products


def load_queries(path, products):
    by_id = {p["ID"]: p for p in products}
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    seen = set()
    for row in rows:
        row["query"] = clean(row["query"])
        key = row["query"].casefold()
        if not key or key in seen:
            raise ValueError("Queries must be nonempty and unique across splits")
        seen.add(key)
        if row["split"] not in {"train", "validation", "test"}:
            raise ValueError("Unknown query split")
        relevant = row["relevant_ids"]
        if not relevant or set(relevant) - by_id.keys():
            raise ValueError("Query references missing products")
    if {r["split"] for r in rows} != {"train", "validation", "test"}:
        raise ValueError("Need train, validation and test queries")
    return rows


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def model_digest(path):
    """Detect different weights even when the path and vector dimension match."""
    path = Path(path)
    if not path.is_dir():
        raise ValueError("Model must be a local directory (run download or train first)")
    hasher = hashlib.sha256()
    files = sorted(p for p in path.rglob("*") if p.is_file() and
                   p.suffix in {".json", ".safetensors", ".bin", ".txt", ".model"})
    if not any(p.suffix in {".safetensors", ".bin"} for p in files):
        raise ValueError("Model directory contains no weights")
    for file in files:
        hasher.update(str(file.relative_to(path)).encode())
        with file.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                hasher.update(block)
    return hasher.hexdigest()
