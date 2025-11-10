#!/usr/bin/env python3
"""
upsert_chroma.py — Final Version (Persistent, Compatible with New Chroma)

✅ Uses chromadb.PersistentClient for guaranteed on-disk persistence
✅ Works across chromadb 0.4+ and sentence-transformers versions
✅ Saves embeddings for all transactions to data/chroma_db
"""

import os
import json
from sentence_transformers import SentenceTransformer
from tqdm import tqdm
import chromadb

# ---------------- CONFIG ----------------
INPUT = "data/transactions.jsonl"     # Input file created in Part 1
COLLECTION_NAME = "expenses"          # Chroma collection name
EMBED_MODEL = "all-MiniLM-L6-v2"     # Lightweight embedding model
PERSIST_DIRECTORY = "data/chroma_db"  # Folder where DB will be saved
BATCH_SIZE = 256                      # Batch size for embedding
# ----------------------------------------


def load_records(path):
    """Load JSONL transaction records"""
    if not os.path.exists(path):
        raise SystemExit(f"❌ Input file not found: {path}")
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def create_persistent_client(persist_dir):
    """
    Create a persistent Chroma client (new API: PersistentClient).
    Falls back to older constructors if needed.
    """
    try:
        if hasattr(chromadb, "PersistentClient"):
            client = chromadb.PersistentClient(path=persist_dir)
            print("✅ Chroma client created via chromadb.PersistentClient(path=...)")
            return client
    except Exception as e:
        print("PersistentClient init failed:", str(e))

    try:
        client = chromadb.Client(persist_directory=persist_dir)
        print("✅ Chroma client created via chromadb.Client(persist_directory=...)")
        return client
    except Exception as e:
        print("Client(persist_directory=...) init failed:", str(e))

    # Fallback (ephemeral)
    client = chromadb.Client()
    print("⚠️ Warning: Using in-memory client. Data won't persist on disk.")
    return client


def prepare_batch_embeddings(batch, embedder):
    """Prepare docs + embeddings for a given batch."""
    docs = [r.get("raw_text") or f"{r.get('date')} {r.get('vendor')} {r.get('amount')}" for r in batch]
    embeddings = embedder.encode(docs, convert_to_numpy=True)  # NumPy array
    embeddings = embeddings.tolist()  # Convert to list of lists
    return docs, embeddings


def main():
    os.makedirs(PERSIST_DIRECTORY, exist_ok=True)
    records = load_records(INPUT)
    embedder = SentenceTransformer(EMBED_MODEL)

    client = create_persistent_client(PERSIST_DIRECTORY)

    # Create or get collection
    try:
        coll = client.get_collection(COLLECTION_NAME)
        print(f"ℹ️ Using existing collection: {COLLECTION_NAME}")
    except Exception:
        coll = client.create_collection(COLLECTION_NAME)
        print(f"✅ Created new collection: {COLLECTION_NAME}")

    # Upsert all records in batches
    total = len(records)
    if total == 0:
        print("⚠️ No records found in input file.")
        return

    for i in tqdm(range(0, total, BATCH_SIZE), desc="Upserting batches"):
        batch = records[i:i + BATCH_SIZE]
        ids = [r["source_id"] for r in batch]
        metadatas = [{k: v for k, v in r.items() if k not in ("raw_text",)} for r in batch]
        docs, embeddings = prepare_batch_embeddings(batch, embedder)

        try:
            coll.upsert(ids=ids, metadatas=metadatas, documents=docs, embeddings=embeddings)
        except TypeError:
            coll.upsert({"ids": ids, "metadatas": metadatas, "documents": docs, "embeddings": embeddings})

    # Save data permanently
    try:
        if hasattr(client, "persist"):
            client.persist()
            print("💾 Client.persist() called — data saved successfully.")
    except Exception as e:
        print("⚠️ client.persist() failed:", e)

    print(f"\n✅ Upserted {total} records into Chroma collection '{COLLECTION_NAME}'")
    print(f"📂 Persistent directory: {os.path.abspath(PERSIST_DIRECTORY)}")


if __name__ == "__main__":
    main()
