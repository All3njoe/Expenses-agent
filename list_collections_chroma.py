#!/usr/bin/env python3
"""
List Chroma collections and show persist directory used.
"""
import os
import chromadb
from chromadb.config import Settings
from chromadb.errors import NotFoundError

PERSIST_DIRECTORY = "data/chroma_db"

def try_client():
    # try several inits like our upsert script
    try:
        cfg = Settings(chroma_db_impl="duckdb+parquet", persist_directory=PERSIST_DIRECTORY)
        client = chromadb.Client(cfg)
        print("Client created via Settings(...)")
        return client
    except Exception:
        pass
    try:
        client = chromadb.Client(chroma_db_impl="duckdb+parquet", persist_directory=PERSIST_DIRECTORY)
        print("Client created via kwargs")
        return client
    except Exception:
        pass
    client = chromadb.Client()
    print("Client created via default Client()")
    return client

if __name__ == "__main__":
    print("Checking persist directory:", os.path.abspath(PERSIST_DIRECTORY))
    client = try_client()
    try:
        cols = client.list_collections()
        print("Collections:", cols)
    except Exception as e:
        print("Error listing collections:", repr(e))
