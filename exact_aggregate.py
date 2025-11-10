#!/usr/bin/env python3
"""
exact_aggregate.py

Compute exact totals by filtering the entire transactions.jsonl (Part 1 output).
Usage examples:
  python exact_aggregate.py --month 10 --year 2025 --category Food
  python exact_aggregate.py --vendor Dominos --month 7 --year 2025
  python exact_aggregate.py --from_date 2025-10-01 --to_date 2025-10-31
"""
import argparse
import json
from decimal import Decimal, InvalidOperation
from datetime import datetime
from collections import defaultdict
import os

INPUT = "data/transactions.jsonl"

def parse_amount(x):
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
    if s is None: return None
    for fmt in ("%Y-%m-%d","%d-%m-%Y","%d/%m/%Y","%Y/%m/%d"):
        try:
            return datetime.strptime(s, fmt).date()
        except Exception:
            pass
    try:
        return datetime.fromisoformat(s).date()
    except Exception:
        return None

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--month", type=int)
    p.add_argument("--year", type=int)
    p.add_argument("--category", type=str)
    p.add_argument("--vendor", type=str)
    p.add_argument("--from_date", type=str)
    p.add_argument("--to_date", type=str)
    args = p.parse_args()

    if not os.path.exists(INPUT):
        raise SystemExit(f"Input not found: {INPUT}")

    recs = []
    with open(INPUT, "r", encoding="utf-8") as f:
        for line in f:
            recs.append(json.loads(line))

    total = Decimal("0")
    by_vendor = defaultdict(Decimal)
    by_category = defaultdict(Decimal)
    matched = []

    from_d = parse_date(args.from_date) if args.from_date else None
    to_d = parse_date(args.to_date) if args.to_date else None

    for r in recs:
        amt = parse_amount(r.get("amount"))
        vendor = (r.get("vendor") or "").strip()
        cat = (r.get("category") or r.get("Category") or "").strip()
        date = parse_date(r.get("date"))

        if args.month and (not date or date.month != args.month):
            continue
        if args.year and (not date or date.year != args.year):
            continue
        if args.vendor and args.vendor.lower() not in vendor.lower():
            continue
        if args.category and args.category.lower() != cat.lower():
            continue
        if from_d and (not date or date < from_d):
            continue
        if to_d and (not date or date > to_d):
            continue

        total += amt
        by_vendor[vendor] += amt
        by_category[cat] += amt
        matched.append({"date": str(date), "vendor": vendor, "amount": str(amt), "category": cat})

    print(f"Matched {len(matched)} transactions")
    print("TOTAL:", total)
    print("\nTop vendors:")
    for v, s in sorted(by_vendor.items(), key=lambda x: -float(x[1]))[:10]:
        print(f"- {v}: {s}")
    print("\nTop categories:")
    for c, s in sorted(by_category.items(), key=lambda x: -float(x[1]))[:10]:
        print(f"- {c}: {s}")

    # Optionally print matched items
    for m in matched[:50]:
        print(f"- {m['date']} | {m['vendor']} | {m['amount']} | category: {m['category']}")

if __name__ == "__main__":
    main()
