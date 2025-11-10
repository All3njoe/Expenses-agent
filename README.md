# Expenses-agent
Expense Assistant is an AI-powered personal finance tool that helps users analyze and query their spending data using natural language. It uses local embeddings with SentenceTransformers and a vector database (Chroma) to semantically search through transactions, then provides detailed summaries and expense insights via a simple Flask web interface.
# 💰 Expense Assistant (Flask + Chroma + LLM)

> An AI-powered personal finance assistant that helps you analyze your expenses using natural language.

Expense Assistant lets you **query your transaction data just like chatting with an AI.**  
It combines **Flask**, **Chroma (vector database)**, and **SentenceTransformers** to understand your questions and return contextual financial insights.  
Optionally, you can integrate an **LLM (like LLaMA or OpenAI)** for natural summaries.

---

## 🧠 Key Features

- 💬 **Natural Language Queries** — Ask things like:
  - “How much did I spend on food in October 2025?”
  - “Show all my Uber expenses in March.”
  - “Total income from Amazon this year.”

- 🧾 **Semantic Search with Chroma** — Uses embeddings to find related transactions beyond keyword matches.

- 💰 **Exact Expense Aggregation** — Sums up expenses accurately using `Decimal` math (no floating errors).

- 🖥️ **Simple Flask Interface** — Clean chat-style UI with filters for month, year, and income exclusion.

- 🔐 **Local & Private** — Runs entirely on your computer, no data leaves your machine.

- 🤖 **LLM Integration Ready** — Plug in `LLaMA` (via `llama-cpp-python`) or `OpenAI` for conversational answers.

---

## 🧩 Tech Stack

| Layer | Tools / Libraries |
|-------|-------------------|
| **Frontend** | Flask (HTML, CSS, JS) |
| **Backend** | Python, Flask |
| **NLP / AI** | SentenceTransformers, LangChain (Community) |
| **Database** | Chroma (Local Vector DB) |
| **Optional** | LLaMA (`llama-cpp-python`), OpenAI API |

---

## ⚙️ How It Works

1. **Data Ingestion** → Parses your bank statement CSV using `ingest_csv.py`.
2. **Embedding & Storage** → Creates vector embeddings and upserts into Chroma (`upsert_chroma.py`).
3. **Querying** → Type questions in the web UI (Flask) using plain English.
4. **Retrieval & Aggregation** → Fetches matching transactions and computes totals.
5. **Response** → Displays results and optionally explains them via LLM.

---

## 💡 Example Queries

| Query | Expected Output |
|-------|-----------------|
| “Food expenses in October 2025” | Total amount spent on Zomato, Swiggy, Dominos, etc. |
| “Uber expenses in March” | All transportation transactions from March. |
| “Salary from Infosys in June” | Shows all income transactions from Infosys. |
| “Total shopping expenses last year” | Summed expenses from Amazon, Flipkart, Big Bazaar, etc. |

---

## 🧾 UI Preview

> A minimal, responsive Flask interface:
> - Query box with month/year filters  
> - Option to “Exclude incomes”  
> - Instant expense total and detailed transaction list  


## 🚀 Getting Started

### 1️⃣ Clone the repository

git clone https://github.com/yourusername/expense-assistant.git
cd expense-assistant

2️⃣ Create a virtual environment
python -m venv venv

3️⃣ Install dependencies
pip install -r requirements.txt

4️⃣ Run the Flask app
python app.py

5️⃣ Open in browser

Visit 👉 http://localhost:8501
