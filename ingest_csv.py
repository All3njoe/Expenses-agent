#!/usr/bin/env python3
"""
ingest_csv.py
Reads a sample bank statement CSV (data/bank_statement.csv),
normalizes transactions, and saves them to data/transactions.jsonl
"""

import pandas as pd
import json
import re
from datetime import datetime
import os

# Default paths
INPUT_PATH = "data/bank_statement.csv"
OUTPUT_PATH = "data/transactions.jsonl"


def normalize_amount(x):
    if x is None or (isinstance(x, float) and pd.isna(x)):
        return None
    s = str(x).strip()
    s = s.replace("(", "-").replace(")", "")
    s = re.sub(r"[^\d\-\.,]", "", s)
    if s.count(",") > 0 and s.count(".") == 0:
        s = s.replace(".", "").replace(",", ".")
    else:
        s = s.replace(",", "")
    try:
        return float(s)
    except Exception:
        return None


def normalize_date(s):
    if s is None or (isinstance(s, float) and pd.isna(s)):
        return None
    if isinstance(s, (pd.Timestamp, datetime)):
        return s.date().isoformat()
    s = str(s).strip()
    for fmt in ("%d-%m-%Y", "%Y-%m-%d", "%d/%m/%Y", "%m/%d/%Y"):
        try:
            return datetime.strptime(s, fmt).date().isoformat()
        except Exception:
            pass
    try:
        dt = pd.to_datetime(s, dayfirst=True, errors="coerce")
        if not pd.isna(dt):
            return dt.date().isoformat()
    except Exception:
        pass
    return s


def build_raw_text(row):
    parts = []
    if row.get("date"):
        parts.append(str(row["date"]))
    desc = row.get("description")
    if desc:
        parts.append(str(desc))
    amt = row.get("amount")
    if amt is not None:
        parts.append(str(amt))
    return " | ".join(parts)


def main():
    # Ensure input file exists
    if not os.path.exists(INPUT_PATH):
        print(f"❌ Error: {INPUT_PATH} not found. Please generate it first.")
        return

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    df = pd.read_csv(INPUT_PATH)

    # Normalize column names
    df.columns = [c.strip().lower() for c in df.columns]

    # Try to identify column names
    date_col = next((c for c in df.columns if "date" in c), None)
    desc_col = next((c for c in df.columns if "desc" in c or "narration" in c), None)
    debit_col = next((c for c in df.columns if "debit" in c), None)
    credit_col = next((c for c in df.columns if "credit" in c), None)
    amount_col = next((c for c in df.columns if "amount" in c), None)

    records = []
    for i, row in df.iterrows():
        date = normalize_date(row.get(date_col))
        desc = str(row.get(desc_col) or "").strip()
        debit = normalize_amount(row.get(debit_col))
        credit = normalize_amount(row.get(credit_col))
        amount = credit if credit else -abs(debit) if debit else normalize_amount(row.get(amount_col))
        source_id = f"csv_bank_statement_{i}"

        record = {
            "source_id": source_id,
            "date": date,
            "amount": amount,
            "vendor": desc,
            "raw_text": build_raw_text({"date": date, "description": desc, "amount": amount}),
            "source_file": os.path.abspath(INPUT_PATH),
            "row_index": int(i),
        }
        records.append(record)

    # Write JSONL
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"✅ Processed {len(records)} transactions.")
    print(f"📥 Input file: {INPUT_PATH}")
    print(f"📤 Output file: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
