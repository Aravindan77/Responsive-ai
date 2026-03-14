# ⚡ AutoSupport — AI-Powered Support Reply Generator

> A production-ready, RAG-based customer support automation platform built with Streamlit, LangChain, FAISS, and Groq LLMs.

![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-latest-red.svg)
![LangChain](https://img.shields.io/badge/LangChain-latest-green.svg)
![Groq](https://img.shields.io/badge/LLM-Groq-orange.svg)
![License](https://img.shields.io/badge/license-MIT-blue.svg)

---

## 🚀 What It Does

AutoSupport automatically reads incoming customer support tickets (typed or from screenshots), retrieves relevant knowledge from your knowledge base, and drafts professional, empathetic replies using a large language model — all within seconds.

---

## ✨ Key Features

| Feature | Description |
|---|---|
| 🧠 **3-Phase RAG Pipeline** | Ingest → Retrieve (MMR + FAISS) → Generate (Groq LLM) |
| 🖼️ **Screenshot OCR** | Upload a ticket image and extract text automatically |
| 📬 **SMTP Email Sender** | Send replies directly from the app (Gmail / Outlook / custom) |
| 🗂️ **Kanban Ticket Board** | SQLite-backed triage queue with Pending / Answered / Escalated / Closed |
| 👍 **Feedback Loop** | Rate replies (👍/👎); approved replies auto-inject as few-shot examples |
| 🎯 **Intent Detection** | Auto-classifies tickets into Billing, Account, Technical, Upgrade, or Data |
| 📈 **Auto-Escalation** | Low-confidence queries flagged and routed to human agents |
| 📊 **Analytics Dashboard** | Live stats — approval rate, avg latency, confidence scores by intent |

---

## 🏗️ Project Structure
```
autosupport/
├── streamlit_app.py          # Main Streamlit dashboard (all UI tabs)
├── requirements.txt          # Python dependencies
├── data/
│   ├── knowledge_base/
│   │   └── faqs.txt          # FAQ knowledge base (add .txt or .json files here)
│   └── vector_store/         # FAISS index (auto-generated)
└── utils/
    ├── rag_engine.py         # Core RAG pipeline (ingest / retrieve / generate)
    ├── email_sender.py       # SMTP email dispatch
    ├── ticket_store.py       # SQLite ticket persistence + Kanban helpers
    ├── feedback.py           # Feedback log + few-shot injection
    ├── evaluator.py          # Reply quality scoring
    ├── ocr.py                # Screenshot → text extraction
    └── __init__.py
```

---

## ⚙️ Setup & Installation

### Prerequisites
- Python **3.10+**
- A free **Groq API key** → [console.groq.com/keys](https://console.groq.com/keys)

### 1. Install Dependencies
```bash
cd autosupport
pip install -r requirements.txt
```

### 2. Run the App
```bash
streamlit run streamlit_app.py
```
App opens at **http://localhost:8501**

---

## 🔧 First-Time Usage

1. Enter your **Groq API key** in the sidebar
2. Click **"Ingest Knowledge Base"** to build the FAISS vector store
3. Type or paste a support ticket in the **Generate Reply** tab
4. Click **Generate Reply**
5. Rate with 👍 or 👎 — thumbs-up replies become few-shot examples

---

## 📬 Email Configuration

| Provider | Host | Port | Mode |
|---|---|---|---|
| Gmail | `smtp.gmail.com` | `465` | SSL |
| Outlook / Office 365 | `smtp.office365.com` | `587` | STARTTLS |
| Custom | Your host | Your port | SSL or STARTTLS |

> **Gmail users:** Use an [App Password](https://myaccount.google.com/apppasswords), not your regular password. Requires 2FA.

---

## 🤖 Supported LLM Models (via Groq)

| Model | Speed | Best For |
|---|---|---|
| Llama 3.3 70B | Standard | Best quality (recommended) |
| Llama 3.1 8B | Fast | High-volume / quick drafts |
| Llama 4 Scout 17B | Preview | Experimental |

---

## 📦 Adding to the Knowledge Base

Drop `.txt` or `.json` files into `data/knowledge_base/`, then click **"Ingest Knowledge Base"** again.

**JSON format:**
```json
[
  {
    "ticket_id": "TKT-001",
    "category": "billing",
    "query": "Why was I charged twice?",
    "resolution": "Duplicate charges are refunded within 5-7 business days..."
  }
]
```

---

## 📋 Ticket Lifecycle
```
[New Query] → pending → answered ──→ closed
                     ↘ escalated ──→ closed
```

> Escalation triggers automatically when RAG confidence score exceeds threshold (L2 distance > 1.2)

---

## 🗃️ Persistent Data

All runtime data stored in `~/.autosupport/`:

| File | Contents |
|---|---|
| `tickets.db` | SQLite database of all processed tickets |
| `feedback_log.json` | Thumbs-up / thumbs-down feedback records |
| `vector_store/` | FAISS vector index |

---

## 🛠️ Tech Stack

- **Frontend** — Streamlit (dark glassmorphism theme)
- **LLM** — Groq (Llama 3/4 models)
- **Embeddings** — `sentence-transformers/all-MiniLM-L6-v2` (HuggingFace)
- **Vector Store** — FAISS (CPU)
- **Orchestration** — LangChain
- **Database** — SQLite
- **Email** — smtplib (stdlib)

---

## 📄 License

This project is for demonstration and educational purposes.

---

**Built with ❤️ for faster, smarter customer support**
