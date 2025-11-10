#!/usr/bin/env python3
"""
qa_chain_chroma.py — Updated with smart exclusion of incomes

Usage examples:
  # Auto-detect from query (recommended)
  python qa_chain_chroma.py --q "How much did I spend on food in October 2025?" --month 10 --year 2025 --k 200

  # Force exclude incomes (only sum negative amounts)
  python qa_chain_chroma.py --q "food" --month 10 --year 2025 --exclude-incomes --k 200

  # Include incomes (default behavior if not asking about spending)
  python qa_chain_chroma.py --q "income in 2025" --k 200
"""

import os
import argparse
from decimal import Decimal
from datetime import datetime
from sentence_transformers import SentenceTransformer
import chromadb

# Try LangChain community LLM imports (new integration packaging)
try:
    from langchain_community.llms import LlamaCpp, OpenAI    # requires langchain-community
    LANGCHAIN_AVAILABLE = True
except Exception:
    LANGCHAIN_AVAILABLE = False

# Config
PERSIST_DIRECTORY = "data/chroma_db"
COLLECTION_NAME = "expenses"
EMBED_MODEL = "all-MiniLM-L6-v2"
DEFAULT_K = 200

# -------------------- Helpers --------------------
def get_chroma_client(persist_dir=PERSIST_DIRECTORY):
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
    return chromadb.Client()

def parse_amount(x):
    if x is None:
        return Decimal("0")
    try:
        return Decimal(str(x))
    except Exception:
        import re
        s = re.sub(r"[^\d\-\.,]", "", str(x) or "0")
        s = s.replace(",", "")
        try:
            return Decimal(s)
        except Exception:
            return Decimal("0")

def parse_date(s):
    if not s:
        return None
    if isinstance(s, (datetime,)):
        return s.date()
    if isinstance(s, str):
        fmts = ("%Y-%m-%d", "%d-%m-%Y", "%d/%m/%Y", "%Y/%m/%d")
        for fmt in fmts:
            try:
                return datetime.strptime(s, fmt).date()
            except Exception:
                pass
        try:
            return datetime.fromisoformat(s).date()
        except Exception:
            return None
    return None

# -------------------- Retrieval & Aggregation --------------------
def retrieve_candidates(query, k=DEFAULT_K):
    client = get_chroma_client()
    coll = client.get_collection(COLLECTION_NAME)
    embedder = SentenceTransformer(EMBED_MODEL)
    qv = embedder.encode([query])[0].tolist()
    results = coll.query(query_embeddings=[qv], n_results=k, include=["metadatas", "documents", "distances"])
    metas = results.get("metadatas", [[]])[0]
    docs = results.get("documents", [[]])[0]
    dists = results.get("distances", [[]])[0]

    items = []
    for meta, doc, dist in zip(metas, docs, dists):
        amt = parse_amount(meta.get("amount") or meta.get("amt") or meta.get("debit") or meta.get("credit"))
        date = parse_date(meta.get("date"))
        vendor = meta.get("vendor") or meta.get("description") or ""
        category = meta.get("category") or meta.get("Category") or ""
        src_id = meta.get("source_id") or meta.get("id") or None
        items.append({"id": src_id, "date": date, "vendor": vendor, "category": category, "amount": amt, "doc": doc, "dist": dist})
    return items

def filter_items(items, month=None, year=None, vendor=None, category=None):
    out = []
    for it in items:
        if month and (it["date"] is None or it["date"].month != month):
            continue
        if year and (it["date"] is None or it["date"].year != year):
            continue
        if vendor and (not it["vendor"] or vendor.lower() not in it["vendor"].lower()):
            continue
        if category and (not it["category"] or category.lower() != it["category"].lower()):
            continue
        out.append(it)
    return out

# -------------------- LLM formatting --------------------
PROMPT_TEMPLATE = """You are a financial assistant. Use ONLY the provided factual results.
Do NOT invent or alter numbers. Be concise.

Summary:
{summary}

Top cited transactions:
{items}

Finish with a one-sentence suggestion (e.g., "Ask for breakdown by vendor or month.").
"""

def get_llm():
    if not LANGCHAIN_AVAILABLE:
        return None
    llama_path = os.environ.get("LLAMA_CPP_PATH")
    if llama_path:
        try:
            return LlamaCpp(model_path=llama_path, n_ctx=2048, temperature=0)
        except Exception:
            pass
    if os.environ.get("OPENAI_API_KEY"):
        try:
            return OpenAI(temperature=0)
        except Exception:
            pass
    return None

def format_with_llm(total, count, top_items):
    summary = f"Found {count} matching transactions. Exact sum = {total}."
    items_text = "\n".join([f"{i+1}. {it['date']} | {it['vendor']} | {it['amount']}" for i, it in enumerate(top_items[:10])])
    prompt = PROMPT_TEMPLATE.format(summary=summary, items=items_text)
    llm = get_llm()
    if llm:
        try:
            return llm(prompt)
        except Exception:
            return f"{summary}\n\nTop transactions:\n{items_text}\n\n(Note: LLM formatting failed.)"
    else:
        return f"{summary}\n\nTop transactions:\n{items_text}\n\n(Note: No LLM available. Set LLAMA_CPP_PATH or OPENAI_API_KEY.)"

# -------------------- Smart exclusion helper --------------------
def should_exclude_incomes(explicit_flag: bool, query: str) -> bool:
    """
    Decide whether to exclude positive amounts (incomes) from totals.
    - If explicit_flag is True, force exclusion.
    - Otherwise auto-detect keywords in query meaning "spend"/"expenses".
    """
    if explicit_flag:
        return True
    lower = (query or "").lower()
    trigger_words = ["spend", "spent", "expense", "expenses", "cost", "paid", "pay", "payment", "spent on"]
    return any(w in lower for w in trigger_words)

# -------------------- Public QA function --------------------
def qa(query, k=DEFAULT_K, month=None, year=None, vendor=None, category=None, exclude_incomes_flag=False):
    """
    Main QA routine: retrieve candidates, filter, aggregate, and format.
    - query: text query
    - exclude_incomes_flag: if True, only sum negative amounts (expenses).
    """
    candidates = retrieve_candidates(query, k=k)
    filtered = filter_items(candidates, month=month, year=year, vendor=vendor, category=category)

    # Decide whether to exclude incomes: explicit flag or auto-detect from query
    exclude_incomes = should_exclude_incomes(exclude_incomes_flag, query)

    if exclude_incomes:
        total = sum([it["amount"] for it in filtered if it["amount"] < 0], Decimal("0"))
    else:
        total = sum([it["amount"] for it in filtered], Decimal("0"))

    filtered_sorted = sorted(filtered, key=lambda x: x["dist"])
    answer_text = format_with_llm(total, len(filtered_sorted), filtered_sorted)
    return answer_text, filtered_sorted

# -------------------- CLI --------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--q", required=True, help="Query text (e.g., 'food expenses in october')")
    parser.add_argument("--k", type=int, default=DEFAULT_K, help="Number of candidates to retrieve")
    parser.add_argument("--month", type=int, help="Month filter (1-12)")
    parser.add_argument("--year", type=int, help="Year filter (e.g., 2025)")
    parser.add_argument("--vendor", type=str, help="Vendor substring filter")
    parser.add_argument("--category", type=str, help="Category exact match filter")
    parser.add_argument("--exclude-incomes", action="store_true", help="Force excluding positive amounts (treat only negative amounts as expenses)")
    args = parser.parse_args()

    ans, hits = qa(args.q, k=args.k, month=args.month, year=args.year, vendor=args.vendor, category=args.category, exclude_incomes_flag=args.exclude_incomes)
    print("\n=== ANSWER ===\n")
    print(ans)
    print("\n=== TOP HITS ===\n")
    for h in hits[:200]:
        print(f"- {h['date']} | {h['vendor']} | {h['amount']} (id: {h['id']})")
