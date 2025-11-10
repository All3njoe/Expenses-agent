#!/usr/bin/env python3
"""
retriever_test_chroma.py (fixed for Chroma include changes)

Queries the local Chroma persistent DB and prints top-k matching transactions.
This version avoids passing "ids" in include (not supported in some chroma versions)
and extracts ids robustly from the returned result or from metadata.
"""

import argparse
import os
import sys
from sentence_transformers import SentenceTransformer
import chromadb

EMBED_MODEL = "all-MiniLM-L6-v2"
PERSIST_DIRECTORY = "data/chroma_db"
COLLECTION_NAME = "expenses"


def get_persistent_client(persist_dir):
    try:
        if hasattr(chromadb, "PersistentClient"):
            return chromadb.PersistentClient(path=persist_dir)
    except Exception:
        pass
    for kw in ("persist_directory", "path"):
        try:
            return chromadb.Client(**{kw: persist_dir})
        except Exception:
            pass
    return chromadb.Client()  # last resort (ephemeral)


def query_chroma(query_text, top_k=5):
    print("Working directory:", os.path.abspath(os.getcwd()))
    print("Using persist directory:", os.path.abspath(PERSIST_DIRECTORY))

    client = get_persistent_client(PERSIST_DIRECTORY)

    # diagnostics: list collections
    try:
        cols = client.list_collections()
        try:
            col_names = [c.name for c in cols]
        except Exception:
            try:
                col_names = [c["name"] for c in cols]
            except Exception:
                col_names = cols
        print("Collections available:", col_names)
    except Exception as e:
        print("client.list_collections() raised:", repr(e))
        col_names = []

    if COLLECTION_NAME not in col_names:
        print(f"\nERROR: Collection '{COLLECTION_NAME}' not found.")
        print("Run 'python upsert_chroma.py' from this working dir to create it.")
        sys.exit(1)

    coll = client.get_collection(COLLECTION_NAME)
    embedder = SentenceTransformer(EMBED_MODEL)
    qv = embedder.encode([query_text])[0].tolist()

    # NOTE: do NOT include "ids" in include (not supported by some chroma versions)
    include = ["metadatas", "documents", "distances"]  # valid include items
    results = coll.query(query_embeddings=[qv], n_results=top_k, include=include)

    return results


def pretty_print(results):
    # results may include ids or not depending on chroma version
    # normalize shapes to lists
    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    dists = results.get("distances", [[]])[0]

    # Try to get ids from returned top-level key; otherwise, attempt to fetch from metadata.
    ids = None
    if "ids" in results:
        try:
            ids = results["ids"][0]
        except Exception:
            ids = results.get("ids")
    if not ids:
        # try to read from metadata (we stored 'source_id' during upsert)
        ids = [m.get("source_id") or m.get("id") or f"unknown_{i}" for i, m in enumerate(metas)]

    for i, (_id, doc, meta, dist) in enumerate(zip(ids, docs, metas, dists), start=1):
        print(f"\n[{i}] id: {_id}  distance: {dist:.4f}")
        print("   doc:", doc)
        print("   date:", meta.get("date"))
        print("   vendor:", meta.get("vendor"))
        print("   amount:", meta.get("amount"))
        print("   source_file:", meta.get("source_file"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--q", required=True, help="Query text, e.g. 'food expenses in October'")
    p.add_argument("--k", type=int, default=5, help="Number of results to show")
    args = p.parse_args()

    res = query_chroma(args.q, top_k=args.k)
    print(f"\nTop results for query: \"{args.q}\"")
    pretty_print(res)

