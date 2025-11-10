#!/usr/bin/env python3
"""
query_and_sum.py

Query Chroma (persistent) and compute exact totals from returned metadata.
Usage:
    python query_and_sum.py --q "food expenses in october" --k 50
"""
import argparse
import os
from sentence_transformers import SentenceTransformer
import chromadb
from collections import defaultdict
from decimal import Decimal, InvalidOperation

PERSIST_DIRECTORY = "data/chroma_db"
COLLECTION_NAME = "expenses"
EMBED_MODEL = "all-MiniLM-L6-v2"

def get_client(persist_dir):
    if hasattr(chromadb, "PersistentClient"):
        return chromadb.PersistentClient(path=persist_dir)
    for kw in ("persist_directory", "path"):
        try:
            return chromadb.Client(**{kw: persist_dir})
        except Exception:
            pass
    return chromadb.Client()

def parse_amount(x):
    try:
        if x is None: 
            return Decimal("0")
        return Decimal(str(x))
    except (InvalidOperation, ValueError):
        # fallback: strip non-numeric
        import re
        s = re.sub(r"[^\d\-\.,]", "", str(x))
        s = s.replace(",", "")
        try:
            return Decimal(s)
        except Exception:
            return Decimal("0")

def query_and_aggregate(query, k=20):
    client = get_client(PERSIST_DIRECTORY)
    coll = client.get_collection(COLLECTION_NAME)
    embedder = SentenceTransformer(EMBED_MODEL)
    qv = embedder.encode([query])[0].tolist()
    results = coll.query(query_embeddings=[qv], n_results=k, include=["metadatas","documents","distances"])
    metas = results.get("metadatas", [[]])[0]
    docs = results.get("documents", [[]])[0]
    dists = results.get("distances", [[]])[0]

    total = Decimal("0")
    by_vendor = defaultdict(Decimal)
    by_category = defaultdict(Decimal)
    items = []

    for meta, doc, dist in zip(metas, docs, dists):
        amt = parse_amount(meta.get("amount") or meta.get("amt") or meta.get("debit") or meta.get("credit"))
        vendor = meta.get("vendor") or meta.get("description") or "unknown"
        category = meta.get("category") or meta.get("Category") or "uncategorized"
        total += amt
        by_vendor[vendor] += amt
        by_category[category] += amt
        items.append({"id": meta.get("source_id") or meta.get("id"), "date": meta.get("date"), "vendor": vendor, "amount": amt, "category": category, "dist": dist, "doc": doc})

    # sort items by distance (ascending) or date
    items_sorted = sorted(items, key=lambda x: x["dist"])

    return {
        "query": query,
        "total": total,
        "by_vendor": dict(by_vendor),
        "by_category": dict(by_category),
        "items": items_sorted
    }

def pretty_print(res):
    print(f"\nQuery: {res['query']}")
    print(f"TOTAL (sum of returned items): {res['total']}\n")
    print("Top items (by similarity):")
    for it in res["items"][:20]:
        print(f"- {it['date']} | {it['vendor']} | {it['amount']} | id:{it['id']} | dist:{it['dist']:.4f}")
    print("\nBreakdown by vendor (top 10):")
    for v, s in sorted(res["by_vendor"].items(), key=lambda x: -float(x[1]))[:10]:
        print(f"- {v}: {s}")
    print("\nBreakdown by category (top 10):")
    for c, s in sorted(res["by_category"].items(), key=lambda x: -float(x[1]))[:10]:
        print(f"- {c}: {s}")

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--q", required=True)
    p.add_argument("--k", type=int, default=50)
    args = p.parse_args()
    out = query_and_aggregate(args.q, k=args.k)
    pretty_print(out)
