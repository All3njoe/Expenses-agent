from flask import Flask, render_template, request, jsonify
from qa_chain_chroma import qa   # uses your existing QA function
import os
from decimal import Decimal

app = Flask(__name__, template_folder="templates", static_folder="static")


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/ask", methods=["POST"])
def api_ask():
    """
    Expects JSON:
    { "q": "...", "k": 200, "month": 10, "year": 2025, "vendor": "", "category": "", "exclude_incomes": true }
    """
    data = request.get_json(force=True)
    q = data.get("q", "")
    if not q:
        return jsonify({"error": "Missing 'q' parameter"}), 400

    k = int(data.get("k", 200))
    month = data.get("month") or None
    year = data.get("year") or None
    vendor = data.get("vendor") or None
    category = data.get("category") or None
    exclude_incomes = bool(data.get("exclude_incomes", False))

    # Convert month/year to ints if provided
    try:
        month = int(month) if month else None
    except Exception:
        month = None
    try:
        year = int(year) if year else None
    except Exception:
        year = None

    try:
        answer_text, hits = qa(q, k=k, month=month, year=year, vendor=vendor, category=category, exclude_incomes_flag=exclude_incomes)
        # hits contains Decimal amounts and date objects; format them
        hits_serializable = []
        total_expenses = Decimal("0")
        for h in hits:
            amt = Decimal(h.get("amount"))
            # If exclude_incomes is True, skip positive amounts in the displayed hits
            if exclude_incomes and amt > 0:
                continue
            hits_serializable.append({
                "id": str(h.get("id")),
                "date": str(h.get("date")),
                "vendor": h.get("vendor"),
                "category": h.get("category"),
                "amount": str(h.get("amount")),
                "doc": h.get("doc"),
                "dist": float(h.get("dist"))
            })
            total_expenses += (amt if amt < 0 else Decimal("0"))
        # total_expenses is negative; if you prefer positive display, use abs(total_expenses)
        return jsonify({"answer": str(answer_text), "hits": hits_serializable, "total_expenses": str(total_expenses)})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8501))
    app.run(host="0.0.0.0", port=port, debug=True)
