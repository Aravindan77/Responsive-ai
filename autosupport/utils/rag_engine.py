"""
AutoSupport RAG Engine
======================
Core pipeline for the Automated Support Reply Generator.

Phases:
  Phase 1 — ingest_documents()  : Load → Chunk → Embed → Store (FAISS)
  Phase 2 — retrieve_context()  : Intent detect → MMR search → Confidence score
  Phase 3 — generate_reply()    : Prompt build → LLM (Groq) → Parse response

Orchestrator:
  process_ticket() — runs all phases, measures latency, returns combined result.

Vector Store: FAISS (faiss-cpu) — ships pre-built Windows wheels, no MSVC needed.

Few-Shot:
  _build_few_shot_block() — reads feedback_log.json, injects top-rated Q→A
  examples of the same intent category into the system prompt.
"""

import json
import os
import time
import uuid
from pathlib import Path
from typing import Any

# ─── LangChain ────────────────────────────────────────────────────────────────
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings

# ─── Constants ─────────────────────────────────────────────────────────────────
EMBEDDING_MODEL   = "sentence-transformers/all-MiniLM-L6-v2"
CHUNK_SIZE        = 512
CHUNK_OVERLAP     = 64
MMR_FETCH_K       = 12           # candidates fetched before MMR re-ranking
CONFIDENCE_THRESH = 1.2          # L2 distance; above this → escalate
FAISS_INDEX_FILE  = "faiss_index" # folder name inside vector_store_path

# Intent keyword map  (5 categories)
INTENT_KEYWORDS: dict[str, list[str]] = {
    "billing": [
        "charge", "charged", "refund", "invoice", "payment", "paid",
        "subscription", "cancel", "billing", "plan", "fee", "price",
        "discount", "receipt", "yearly", "monthly", "annual",
    ],
    "account": [
        "password", "login", "locked", "lock", "unlock", "sign in",
        "2fa", "two factor", "authenticator", "email", "team", "seat",
        "invite", "member", "profile", "username", "access",
    ],
    "technical": [
        "api", "error", "429", "401", "403", "500", "webhook",
        "endpoint", "request", "response", "integration", "sdk",
        "curl", "http", "token", "bug", "crash", "rate limit",
        "sandbox", "timeout", "latency",
    ],
    "upgrade": [
        "upgrade", "downgrade", "pro", "business", "enterprise",
        "starter", "trial", "feature", "limit", "storage", "seats",
        "more", "plan", "switch",
    ],
    "data": [
        "export", "delete", "gdpr", "privacy", "data", "download",
        "backup", "portability", "erasure", "compliance", "encrypt",
        "security",
    ],
}


# ─────────────────────────────────────────────────────────────────────────────
#  HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _get_embeddings() -> HuggingFaceEmbeddings:
    """Return a cached embedding function (downloads model on first call)."""
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def _load_json_tickets(json_path: str) -> list[Document]:
    """Parse past_tickets.json into LangChain Documents."""
    with open(json_path, encoding="utf-8") as f:
        tickets = json.load(f)

    docs: list[Document] = []
    for t in tickets:
        content = (
            f"Ticket ID: {t['ticket_id']}\n"
            f"Category: {t['category']}\n"
            f"Customer Query: {t['query']}\n"
            f"Resolution: {t['resolution']}"
        )
        docs.append(Document(
            page_content=content,
            metadata={
                "source": os.path.basename(json_path),
                "ticket_id": t["ticket_id"],
                "category": t["category"],
            },
        ))
    return docs


def _classify_intent(query: str) -> str:
    """Classify query intent via keyword matching. Returns category name."""
    lower = query.lower()
    scores: dict[str, int] = {k: 0 for k in INTENT_KEYWORDS}
    for category, keywords in INTENT_KEYWORDS.items():
        for kw in keywords:
            if kw in lower:
                scores[category] += 1
    best = max(scores, key=lambda k: scores[k])
    return best if scores[best] > 0 else "general"


def _faiss_index_path(vector_store_path: str) -> str:
    return os.path.join(vector_store_path, FAISS_INDEX_FILE)


# ─────────────────────────────────────────────────────────────────────────────
#  PHASE 1 — DATA INGESTION
# ─────────────────────────────────────────────────────────────────────────────

def ingest_documents(
    knowledge_base_path: str = "data/knowledge_base",
    vector_store_path: str   = "data/vector_store",
) -> dict[str, Any]:
    """
    Phase 1: Load, chunk, embed, and persist all knowledge base documents to FAISS.

    Returns:
        dict with keys: num_chunks, num_docs, sources, status
    """
    kb_path = Path(knowledge_base_path)
    raw_docs: list[Document] = []

    # ── Load TXT files ─────────────────────────────────────────────────────
    for txt_file in kb_path.glob("*.txt"):
        loader = TextLoader(str(txt_file), encoding="utf-8")
        loaded = loader.load()
        for doc in loaded:
            doc.metadata["source"] = txt_file.name
        raw_docs.extend(loaded)

    # ── Load JSON ticket files ──────────────────────────────────────────────
    for json_file in kb_path.glob("*.json"):
        raw_docs.extend(_load_json_tickets(str(json_file)))

    if not raw_docs:
        return {"status": "error", "message": "No documents found in knowledge base."}

    # ── Chunk ───────────────────────────────────────────────────────────────
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ".", " ", ""],
    )
    chunks = splitter.split_documents(raw_docs)

    # ── Embed + Store (FAISS) ───────────────────────────────────────────────
    embeddings = _get_embeddings()
    vectordb = FAISS.from_documents(chunks, embeddings)

    # Persist to disk.
    # NOTE: FAISS C++ cannot write to paths with non-ASCII characters on
    # Windows. The caller must ensure vector_store_path is ASCII-only.
    idx_path = _faiss_index_path(vector_store_path)
    os.makedirs(idx_path, exist_ok=True)
    vectordb.save_local(idx_path)

    sources = list({doc.metadata.get("source", "unknown") for doc in raw_docs})
    return {
        "status":     "success",
        "num_chunks": len(chunks),
        "num_docs":   len(raw_docs),
        "sources":    sources,
    }


# ─────────────────────────────────────────────────────────────────────────────
#  PHASE 2 — RAG RETRIEVAL
# ─────────────────────────────────────────────────────────────────────────────

def retrieve_context(
    query: str,
    vector_store_path: str = "data/vector_store",
    top_k: int = 4,
) -> dict[str, Any]:
    """
    Phase 2: Classify intent, run MMR search on FAISS, compute confidence score.

    Returns:
        dict with keys: intent, chunks, confidence_score, escalate
    """
    intent     = _classify_intent(query)
    embeddings = _get_embeddings()
    idx_path   = _faiss_index_path(vector_store_path)

    vectordb = FAISS.load_local(
        idx_path,
        embeddings,
        allow_dangerous_deserialization=True,
    )

    # MMR search — diverse + relevant
    chunks = vectordb.max_marginal_relevance_search(
        query,
        k=top_k,
        fetch_k=MMR_FETCH_K,
    )

    # Confidence: get L2 distance of the single closest chunk
    raw_results = vectordb.similarity_search_with_score(query, k=1)
    confidence_score: float = float(raw_results[0][1]) if raw_results else 9.9
    escalate = confidence_score > CONFIDENCE_THRESH

    return {
        "intent":           intent,
        "chunks":           chunks,
        "confidence_score": round(confidence_score, 4),
        "escalate":         escalate,
    }


# ─────────────────────────────────────────────────────────────────────────────
#  PHASE 3 — LLM REPLY GENERATION
# ─────────────────────────────────────────────────────────────────────────────

_SYSTEM_TEMPLATE = """\
You are a professional, empathetic customer support agent for TechFlow, a SaaS platform.

Your job:
- Answer the customer's question accurately and helpfully.
- Base your answer ONLY on the context provided below.
- If the context doesn't contain enough information, say you're escalating to a specialist.
- Be warm, professional, and concise (3–5 sentences max).
- Do NOT make up information not present in the context.
{few_shot_block}
=== KNOWLEDGE BASE CONTEXT ===
{context}
=== END CONTEXT ===
"""


# ─────────────────────────────────────────────────────────────────────────────
#  FEW-SHOT HELPERS
# ─────────────────────────────────────────────────────────────────────────────

def _build_few_shot_block(
    intent: str,
    max_examples: int = 3,
) -> tuple[str, int]:
    """
    Read ~/.autosupport/feedback_log.json, filter thumbs-up entries that match
    the given intent, and return a formatted Q→A examples block.

    Args:
        intent       : Intent category of the current ticket.
        max_examples : Maximum number of examples to inject.

    Returns:
        (block_str, count) where block_str is empty string if no examples exist.
    """
    from pathlib import Path
    feedback_file = Path.home() / ".autosupport" / "feedback_log.json"
    if not feedback_file.exists():
        return "", 0

    try:
        with open(feedback_file, encoding="utf-8") as f:
            records = json.load(f)
    except Exception:
        return "", 0

    # Filter: thumbs_up + matching intent + non-empty reply
    good = [
        r for r in records
        if r.get("rating") == "thumbs_up"
        and r.get("intent", "") == intent
        and r.get("query", "").strip()
        and r.get("reply", "").strip()
    ]

    if not good:
        return "", 0

    # Most recent first (records are stored oldest→newest by default)
    good = list(reversed(good))[:max_examples]

    lines = ["\n=== FEW-SHOT EXAMPLES (successful past replies, same category) ==="]
    for i, r in enumerate(good, 1):
        q = r["query"].replace("\n", " ").strip()
        a = r["reply"].replace("\n", " ").strip()
        lines.append(f"Example {i}:\n  Q: {q}\n  A: {a}")
    lines.append("=== END EXAMPLES ===\n")

    return "\n".join(lines), len(good)

_HUMAN_TEMPLATE = """\
Customer support ticket:
"{query}"

Please write a complete, professional reply to the customer:"""


def generate_reply(
    query: str,
    context_chunks: list[Document],
    model: str               = "llama3-70b-8192",
    groq_api_key: str | None = None,
    temperature: float       = 0.3,
    max_tokens: int          = 600,
    few_shot_block: str      = "",
) -> dict[str, Any]:
    """
    Phase 3: Build prompt from retrieved context, call Groq LLM, return reply.

    Args:
        few_shot_block : Optional Q→A examples block to inject into system prompt.

    Returns:
        dict with keys: reply, model, context_used, error (if any)
    """
    api_key = groq_api_key or os.environ.get("GROQ_API_KEY", "")
    if not api_key:
        return {"reply": None, "error": "No Groq API key provided."}

    # Build context string
    context_parts: list[str] = []
    for i, chunk in enumerate(context_chunks, 1):
        source = chunk.metadata.get("source", "knowledge_base")
        context_parts.append(f"[Source {i} — {source}]\n{chunk.page_content}")
    context_str = "\n\n".join(context_parts)

    # LCEL chain: prompt | llm | parser
    prompt = ChatPromptTemplate.from_messages([
        ("system", _SYSTEM_TEMPLATE),
        ("human",  _HUMAN_TEMPLATE),
    ])

    llm = ChatGroq(
        model=model,
        api_key=api_key,
        temperature=temperature,
        max_tokens=max_tokens,
    )

    chain = prompt | llm | StrOutputParser()
    reply = chain.invoke({
        "context":        context_str,
        "query":          query,
        "few_shot_block": few_shot_block,
    })

    return {
        "reply":        reply.strip(),
        "model":        model,
        "context_used": len(context_chunks),
    }


# ─────────────────────────────────────────────────────────────────────────────
#  ORCHESTRATOR — process_ticket()
# ─────────────────────────────────────────────────────────────────────────────

_ESCALATION_TEMPLATE = """\
Thank you for reaching out to TechFlow Support! 🙏

Your ticket has been received and reviewed by our automated system. \
We want to make sure you get the most accurate and helpful response possible, \
so your case has been flagged for review by one of our specialist agents.

**Ticket Reference:** {ticket_id}
**Category Detected:** {intent}

A human support specialist will review your ticket within **4–8 business hours** \
and follow up via email. If your issue is urgent, please reply to this message \
marking it as URGENT.

Thank you for your patience — we're here to help! 💙

— TechFlow Support Team
"""


def process_ticket(
    query: str,
    vector_store_path: str   = "data/vector_store",
    groq_api_key: str | None = None,
    model: str               = "llama3-70b-8192",
    top_k: int               = 4,
    ticket_id: str | None    = None,
    use_few_shot: bool       = True,
) -> dict[str, Any]:
    """
    Full pipeline: runs Phase 2 (retrieve) + Phase 3 (generate).
    Phase 1 (ingest) is run separately at startup via the Streamlit sidebar.

    Args:
        use_few_shot : If True, inject thumbs-up feedback examples into the
                       system prompt for the matching intent category.

    Returns:
        dict with: intent, confidence_score, escalate, status,
                   reply, chunks, latency_ms, model, ticket_id, few_shot_count
    """
    t_start   = time.perf_counter()
    ticket_id = ticket_id or f"TKT-{uuid.uuid4().hex[:8].upper()}"

    # ── Phase 2: Retrieve ───────────────────────────────────────────────────
    retrieval  = retrieve_context(query, vector_store_path, top_k)
    intent     = retrieval["intent"]
    chunks     = retrieval["chunks"]
    confidence = retrieval["confidence_score"]
    escalate   = retrieval["escalate"]

    # ── Few-Shot block ──────────────────────────────────────────────────────
    few_shot_block = ""
    few_shot_count = 0
    if use_few_shot and not escalate:
        few_shot_block, few_shot_count = _build_few_shot_block(intent)

    if escalate:
        reply  = _ESCALATION_TEMPLATE.format(
            ticket_id=ticket_id,
            intent=intent.title(),
        )
        status     = "escalated"
        gen_result: dict[str, Any] = {}
    else:
        # ── Phase 3: Generate ───────────────────────────────────────────────
        gen_result = generate_reply(
            query=query,
            context_chunks=chunks,
            model=model,
            groq_api_key=groq_api_key,
            few_shot_block=few_shot_block,
        )
        if gen_result.get("error"):
            reply  = f"⚠️ LLM error: {gen_result['error']}"
            status = "error"
        else:
            reply  = gen_result["reply"]
            status = "answered"

    latency_ms = round((time.perf_counter() - t_start) * 1000, 1)

    return {
        "ticket_id":        ticket_id,
        "intent":           intent,
        "confidence_score": confidence,
        "escalate":         escalate,
        "status":           status,
        "reply":            reply,
        "chunks":           chunks,
        "latency_ms":       latency_ms,
        "model":            model if not escalate else "escalated",
        "few_shot_count":   few_shot_count,
    }
