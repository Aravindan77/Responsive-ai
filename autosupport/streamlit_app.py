"""
AutoSupport — Streamlit Dashboard
==================================
Full web UI wrapping the 3-phase RAG pipeline.

Tabs:
  1. Generate Reply  — run the pipeline, view reply + context chunks
  2. Ticket Log      — history of all processed tickets, export as JSON

Sidebar:
  - Groq API key (password field)
  - Model selector
  - Top-K slider
  - Phase status indicators
  - Ingest Knowledge Base button
"""

import json
import os
import time
import uuid
from datetime import datetime
from pathlib import Path

import streamlit as st
from utils.feedback    import get_stats, load_feedback, save_feedback
from utils.evaluator   import evaluate_reply, score_label
from utils.ocr         import extract_ticket_from_image
from utils.email_sender import send_reply_email, is_smtp_configured
from utils.ticket_store import TicketStore, KANBAN_ORDER

# ─── Page config (MUST be first Streamlit call) ──────────────────────────────
st.set_page_config(
    page_title="AutoSupport — AI Support Reply Generator",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─── Paths ────────────────────────────────────────────────────────────────────
BASE_DIR         = Path(__file__).parent
KB_PATH          = str(BASE_DIR / "data" / "knowledge_base")
# FAISS C++ cannot write to paths with non-ASCII characters on Windows.
# Store the vector index in an ASCII-only path under the user home directory.
VS_PATH          = str(Path.home() / ".autosupport" / "vector_store")

# ─── Global CSS — Premium SaaS Design System ──────────────────────────────────
st.markdown("""
<style>
/* ══════════════════════════════════════════════════════════════════
   FONTS
══════════════════════════════════════════════════════════════════ */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

html, body, [class*="css"], .stMarkdown, .stText {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

/* ══════════════════════════════════════════════════════════════════
   DESIGN TOKENS
══════════════════════════════════════════════════════════════════ */
:root {
    /* Backgrounds */
    --bg-base:      #07090f;
    --bg-surface:   #0e1117;
    --bg-elevated:  rgba(255,255,255,0.04);
    --bg-hover:     rgba(255,255,255,0.06);

    /* Brand */
    --brand-1:      #6366f1;   /* indigo */
    --brand-2:      #8b5cf6;   /* violet */
    --brand-3:      #06b6d4;   /* cyan */
    --brand-glow:   rgba(99,102,241,0.18);

    /* Semantic */
    --success:      #10b981;
    --warning:      #f59e0b;
    --danger:       #ef4444;
    --info:         #06b6d4;

    /* Text */
    --text-primary:   #f1f5f9;
    --text-secondary: #94a3b8;
    --text-muted:     #475569;

    /* Borders */
    --border:       rgba(255,255,255,0.08);
    --border-hover: rgba(99,102,241,0.5);

    /* Shadows */
    --shadow-sm:  0 1px 3px rgba(0,0,0,0.4);
    --shadow-md:  0 4px 20px rgba(0,0,0,0.5);
    --shadow-lg:  0 8px 40px rgba(0,0,0,0.6);
    --glow-brand: 0 0 24px rgba(99,102,241,0.25);
}

/* ══════════════════════════════════════════════════════════════════
   APP SHELL
══════════════════════════════════════════════════════════════════ */
.stApp {
    background: var(--bg-base);
    background-image:
        radial-gradient(ellipse 80% 50% at 50% -10%, rgba(99,102,241,0.12) 0%, transparent 70%),
        radial-gradient(ellipse 40% 30% at 90% 10%, rgba(139,92,246,0.08) 0%, transparent 60%);
}

/* Hide Streamlit default header/footer */
header[data-testid="stHeader"] { display: none !important; }
#MainMenu, footer { visibility: hidden; }

/* ══════════════════════════════════════════════════════════════════
   SIDEBAR — Frosted glass
══════════════════════════════════════════════════════════════════ */
[data-testid="stSidebar"] {
    background: rgba(14,17,23,0.92) !important;
    backdrop-filter: blur(20px);
    -webkit-backdrop-filter: blur(20px);
    border-right: 1px solid var(--border) !important;
    box-shadow: 4px 0 24px rgba(0,0,0,0.4);
}
[data-testid="stSidebar"] > div:first-child { padding-top: 1.5rem; }

/* Sidebar text inputs */
[data-testid="stSidebar"] input {
    background: rgba(255,255,255,0.05) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    color: var(--text-primary) !important;
    font-size: 0.85rem !important;
}
[data-testid="stSidebar"] input:focus {
    border-color: var(--brand-1) !important;
    box-shadow: 0 0 0 3px var(--brand-glow) !important;
}

/* Sidebar select / slider */
[data-testid="stSidebar"] .stSelectbox > div > div {
    background: rgba(255,255,255,0.05) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
}

/* ══════════════════════════════════════════════════════════════════
   TABS
══════════════════════════════════════════════════════════════════ */
.stTabs [data-baseweb="tab-list"] {
    background: transparent !important;
    gap: 4px;
    border-bottom: 1px solid var(--border) !important;
    padding-bottom: 0;
}
.stTabs [data-baseweb="tab"] {
    background: transparent !important;
    color: var(--text-secondary) !important;
    border-radius: 8px 8px 0 0 !important;
    font-weight: 500 !important;
    font-size: 0.875rem !important;
    padding: 0.5rem 1.2rem !important;
    border: none !important;
    transition: all 0.2s ease !important;
}
.stTabs [aria-selected="true"] {
    background: rgba(99,102,241,0.12) !important;
    color: var(--brand-1) !important;
    border-bottom: 2px solid var(--brand-1) !important;
}
.stTabs [data-baseweb="tab"]:hover:not([aria-selected="true"]) {
    color: var(--text-primary) !important;
    background: rgba(255,255,255,0.04) !important;
}

/* ══════════════════════════════════════════════════════════════════
   BUTTONS — Premium gradient CTAs
══════════════════════════════════════════════════════════════════ */
.stButton > button {
    background: rgba(255,255,255,0.04) !important;
    border: 1px solid var(--border) !important;
    color: var(--text-secondary) !important;
    border-radius: 8px !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 0.83rem !important;
    font-weight: 500 !important;
    transition: all 0.18s ease !important;
    letter-spacing: 0.01em !important;
}
.stButton > button:hover {
    background: rgba(99,102,241,0.12) !important;
    border-color: rgba(99,102,241,0.5) !important;
    color: #a5b4fc !important;
    box-shadow: 0 0 16px rgba(99,102,241,0.15) !important;
    transform: translateY(-1px) !important;
}
.stButton > button:active { transform: translateY(0) !important; }

/* Primary CTA — Generate Reply button */
button[kind="primary"], .stButton > button[data-testid*="generate"],
div[data-testid="column"]:first-child .stButton > button {
    background: linear-gradient(135deg, #6366f1, #8b5cf6) !important;
    border: none !important;
    color: #ffffff !important;
    font-weight: 600 !important;
    box-shadow: 0 4px 15px rgba(99,102,241,0.4) !important;
}
div[data-testid="column"]:first-child .stButton > button:hover {
    background: linear-gradient(135deg, #818cf8, #a78bfa) !important;
    color: #ffffff !important;
    box-shadow: 0 6px 20px rgba(99,102,241,0.5) !important;
    transform: translateY(-2px) !important;
}

/* ══════════════════════════════════════════════════════════════════
   TEXT INPUTS & TEXTAREAS
══════════════════════════════════════════════════════════════════ */
.stTextArea textarea, .stTextInput input {
    background: rgba(255,255,255,0.04) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
    color: var(--text-primary) !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 0.9rem !important;
    transition: border-color 0.2s ease, box-shadow 0.2s ease !important;
}
.stTextArea textarea:focus, .stTextInput input:focus {
    border-color: var(--brand-1) !important;
    box-shadow: 0 0 0 3px var(--brand-glow) !important;
    outline: none !important;
}

/* ══════════════════════════════════════════════════════════════════
   EXPANDERS
══════════════════════════════════════════════════════════════════ */
[data-testid="stExpander"] {
    background: var(--bg-elevated) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
    margin-bottom: 0.75rem !important;
}
[data-testid="stExpander"] summary {
    font-weight: 500 !important;
    font-size: 0.875rem !important;
    color: var(--text-secondary) !important;
    padding: 0.75rem 1rem !important;
}
[data-testid="stExpander"] summary:hover { color: var(--text-primary) !important; }

/* ══════════════════════════════════════════════════════════════════
   CUSTOM COMPONENTS
══════════════════════════════════════════════════════════════════ */

/* ── Product header hero ── */
.hero-wrap {
    background: linear-gradient(135deg,
        rgba(99,102,241,0.1) 0%,
        rgba(139,92,246,0.06) 50%,
        transparent 100%);
    border: 1px solid rgba(99,102,241,0.2);
    border-radius: 16px;
    padding: 1.5rem 2rem;
    margin-bottom: 1.5rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 1rem;
}
.hero-logo {
    display: flex;
    align-items: center;
    gap: 12px;
}
.hero-icon {
    width: 44px;
    height: 44px;
    background: linear-gradient(135deg, #6366f1, #8b5cf6);
    border-radius: 12px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 1.3rem;
    box-shadow: 0 4px 14px rgba(99,102,241,0.4);
}
.hero-title {
    font-size: 1.5rem;
    font-weight: 800;
    background: linear-gradient(90deg, #e0e7ff, #c4b5fd);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    line-height: 1.2;
    letter-spacing: -0.02em;
}
.hero-sub {
    font-size: 0.8rem;
    color: var(--text-muted);
    margin-top: 2px;
    font-weight: 400;
}
.hero-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: rgba(16,185,129,0.12);
    border: 1px solid rgba(16,185,129,0.3);
    border-radius: 99px;
    padding: 4px 12px;
    font-size: 0.75rem;
    font-weight: 600;
    color: #34d399;
    white-space: nowrap;
}

/* ── Section headers ── */
.section-header {
    font-size: 0.75rem;
    font-weight: 700;
    color: var(--text-muted);
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin: 1.4rem 0 0.75rem;
    display: flex;
    align-items: center;
    gap: 8px;
}
.section-header::after {
    content: '';
    flex: 1;
    height: 1px;
    background: var(--border);
}

/* ── Glass cards ── */
.glass-card {
    background: var(--bg-elevated);
    backdrop-filter: blur(12px);
    -webkit-backdrop-filter: blur(12px);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 1.25rem 1.5rem;
    margin-top: 0.75rem;
    box-shadow: var(--shadow-md);
    transition: border-color 0.2s ease;
}
.glass-card:hover { border-color: rgba(99,102,241,0.2); }

.escalation-card {
    background: rgba(245,158,11,0.05);
    border: 1px solid rgba(245,158,11,0.25);
    border-radius: 14px;
    padding: 1.25rem 1.5rem;
    margin-top: 0.75rem;
    box-shadow: var(--shadow-md);
}

/* ── Reply text body ── */
.reply-text {
    background: rgba(0,0,0,0.3);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 1.1rem 1.25rem;
    font-size: 0.9rem;
    line-height: 1.75;
    color: var(--text-primary);
    max-height: 300px;
    overflow-y: auto;
    white-space: pre-wrap;
    font-family: 'Inter', sans-serif;
}
.reply-text::-webkit-scrollbar { width: 4px; }
.reply-text::-webkit-scrollbar-track { background: transparent; }
.reply-text::-webkit-scrollbar-thumb {
    background: rgba(99,102,241,0.3);
    border-radius: 99px;
}

/* ── Badges ── */
.badge {
    display: inline-flex;
    align-items: center;
    padding: 3px 10px;
    border-radius: 99px;
    font-size: 0.7rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    border: 1px solid;
}
.badge-billing   { background: rgba(96,165,250,0.1);  color: #60a5fa; border-color: rgba(96,165,250,0.25); }
.badge-account   { background: rgba(52,211,153,0.1);  color: #34d399; border-color: rgba(52,211,153,0.25); }
.badge-technical { background: rgba(167,139,250,0.1); color: #a78bfa; border-color: rgba(167,139,250,0.25); }
.badge-upgrade   { background: rgba(251,191,36,0.1);  color: #fbbf24; border-color: rgba(251,191,36,0.25); }
.badge-data      { background: rgba(251,113,133,0.1); color: #fb7185; border-color: rgba(251,113,133,0.25); }
.badge-general   { background: rgba(148,163,184,0.1); color: #94a3b8; border-color: rgba(148,163,184,0.2); }
.badge-answered  { background: rgba(16,185,129,0.1);  color: #34d399; border-color: rgba(16,185,129,0.25); }
.badge-escalated { background: rgba(245,158,11,0.1);  color: #fbbf24; border-color: rgba(245,158,11,0.25); }
.badge-error     { background: rgba(239,68,68,0.1);   color: #f87171; border-color: rgba(239,68,68,0.25); }

/* ── Confidence meter ── */
.conf-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin: 10px 0 4px;
    font-size: 0.75rem;
}
.conf-label { color: var(--text-secondary); font-weight: 500; }
.conf-score { color: var(--text-muted); font-family: 'JetBrains Mono', monospace; }
.confidence-bar-wrap {
    background: rgba(255,255,255,0.06);
    border-radius: 99px;
    height: 6px;
    margin: 4px 0 10px;
    overflow: hidden;
}
.confidence-bar {
    height: 6px;
    border-radius: 99px;
    transition: width 0.6s cubic-bezier(0.4,0,0.2,1);
}

/* ── Pipeline steps ── */
.pipeline-step {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 0.7rem 1rem;
    background: var(--bg-elevated);
    border: 1px solid var(--border);
    border-radius: 10px;
    margin: 5px 0;
    font-size: 0.83rem;
    color: var(--text-primary);
    transition: border-color 0.2s ease;
}
.pipeline-step:hover { border-color: rgba(99,102,241,0.3); }
.pipeline-step .step-icon { font-size: 1rem; flex-shrink: 0; }
.pipeline-step .step-label { flex: 1; font-weight: 500; }
.pipeline-step .step-detail {
    font-size: 0.72rem;
    color: var(--text-muted);
    margin-top: 1px;
}
.pipeline-step .step-value {
    color: var(--brand-1);
    font-weight: 600;
    font-size: 0.78rem;
    background: var(--brand-glow);
    padding: 2px 8px;
    border-radius: 99px;
    border: 1px solid rgba(99,102,241,0.2);
    white-space: nowrap;
}

/* ── Chunk cards ── */
.chunk-card {
    background: var(--bg-elevated);
    border: 1px solid var(--border);
    border-left: 3px solid var(--brand-1);
    border-radius: 0 10px 10px 0;
    padding: 0.9rem 1rem;
    margin-bottom: 0.7rem;
    font-size: 0.83rem;
    color: var(--text-secondary);
    line-height: 1.6;
    transition: border-left-color 0.2s ease;
}
.chunk-card:hover { border-left-color: var(--brand-2); }

/* ── Metric box — premium ── */
.metric-box {
    background: var(--bg-elevated);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 1.1rem 1rem;
    text-align: center;
    transition: all 0.2s ease;
    position: relative;
    overflow: hidden;
}
.metric-box::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, var(--brand-1), var(--brand-2));
    opacity: 0.6;
}
.metric-box:hover {
    border-color: rgba(99,102,241,0.25);
    box-shadow: var(--glow-brand);
    transform: translateY(-1px);
}
.metric-icon { font-size: 1.2rem; margin-bottom: 4px; }
.metric-value {
    font-size: 1.65rem;
    font-weight: 800;
    color: var(--brand-1);
    line-height: 1.1;
    letter-spacing: -0.03em;
}
.metric-label {
    font-size: 0.7rem;
    color: var(--text-muted);
    margin-top: 5px;
    font-weight: 500;
    text-transform: uppercase;
    letter-spacing: 0.06em;
}

/* ── Sidebar brand strip ── */
.sb-brand {
    background: linear-gradient(135deg, rgba(99,102,241,0.15), rgba(139,92,246,0.1));
    border: 1px solid rgba(99,102,241,0.2);
    border-radius: 12px;
    padding: 1rem;
    margin-bottom: 1rem;
    text-align: center;
}
.sb-brand-icon {
    font-size: 1.8rem;
    display: block;
    margin-bottom: 4px;
}
.sb-brand-name {
    font-size: 1.05rem;
    font-weight: 800;
    color: #e0e7ff;
    letter-spacing: -0.02em;
}
.sb-brand-tag {
    font-size: 0.7rem;
    color: var(--text-muted);
    margin-top: 2px;
}

/* ── Status indicator dots ── */
.status-row {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 6px 0;
    font-size: 0.82rem;
}
.status-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    flex-shrink: 0;
}
.status-dot.on  { background: #10b981; box-shadow: 0 0 6px #10b981; }
.status-dot.off { background: #374151; }
.status-label { flex: 1; color: var(--text-secondary); font-weight: 500; }
.status-detail { color: var(--text-muted); font-size: 0.72rem; }

/* ── Ingest button override ── */
[data-testid="stSidebar"] .stButton > button {
    background: linear-gradient(135deg, rgba(99,102,241,0.2), rgba(139,92,246,0.15)) !important;
    border: 1px solid rgba(99,102,241,0.3) !important;
    color: #a5b4fc !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    transition: all 0.2s ease !important;
}
[data-testid="stSidebar"] .stButton > button:hover {
    background: linear-gradient(135deg, rgba(99,102,241,0.35), rgba(139,92,246,0.25)) !important;
    border-color: rgba(99,102,241,0.5) !important;
    box-shadow: 0 0 20px rgba(99,102,241,0.3) !important;
    transform: translateY(-1px) !important;
    color: #c7d2fe !important;
}

/* ── Feedback buttons ── */
.fb-yes > button {
    background: rgba(16,185,129,0.1) !important;
    border-color: rgba(16,185,129,0.3) !important;
    color: #34d399 !important;
}
.fb-yes > button:hover {
    background: rgba(16,185,129,0.2) !important;
    border-color: rgba(16,185,129,0.5) !important;
    box-shadow: 0 0 12px rgba(16,185,129,0.2) !important;
    color: #6ee7b7 !important;
}
.fb-no > button {
    background: rgba(239,68,68,0.08) !important;
    border-color: rgba(239,68,68,0.25) !important;
    color: #f87171 !important;
}
.fb-no > button:hover {
    background: rgba(239,68,68,0.15) !important;
    border-color: rgba(239,68,68,0.4) !important;
    box-shadow: 0 0 12px rgba(239,68,68,0.15) !important;
    color: #fca5a5 !important;
}

/* ── Sample ticket row ── */
.sample-grid .stButton > button {
    background: rgba(255,255,255,0.03) !important;
    border: 1px solid rgba(255,255,255,0.07) !important;
    color: var(--text-secondary) !important;
    text-align: left !important;
    padding: 0.55rem 0.9rem !important;
    font-size: 0.8rem !important;
}
.sample-grid .stButton > button:hover {
    background: rgba(99,102,241,0.1) !important;
    border-color: rgba(99,102,241,0.35) !important;
    color: #a5b4fc !important;
}

/* ── Divider ── */
hr { border-color: var(--border) !important; margin: 1rem 0 !important; }

/* ── Kanban board ── */
.kanban-col {
    background: var(--bg-elevated);
    border: 1px solid var(--border);
    border-radius: 14px;
    padding: 1rem;
    min-height: 200px;
}
.kanban-col-header {
    font-size: 0.75rem;
    font-weight: 700;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin-bottom: 0.75rem;
    display: flex;
    align-items: center;
    justify-content: space-between;
}
.kanban-count {
    background: rgba(99,102,241,0.15);
    border: 1px solid rgba(99,102,241,0.25);
    border-radius: 99px;
    padding: 1px 8px;
    font-size: 0.7rem;
    color: var(--brand-1);
    font-weight: 700;
}
.kanban-card {
    background: rgba(255,255,255,0.03);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 0.75rem 0.9rem;
    margin-bottom: 0.6rem;
    font-size: 0.82rem;
    transition: border-color 0.2s ease, box-shadow 0.2s ease;
}
.kanban-card:hover {
    border-color: rgba(99,102,241,0.3);
    box-shadow: 0 2px 12px rgba(99,102,241,0.1);
}
.kanban-card-id {
    font-size: 0.7rem;
    color: var(--text-muted);
    font-family: 'JetBrains Mono', monospace;
    margin-bottom: 4px;
}
.kanban-card-query {
    color: var(--text-secondary);
    line-height: 1.45;
    margin-bottom: 6px;
    display: -webkit-box;
    -webkit-line-clamp: 2;
    -webkit-box-orient: vertical;
    overflow: hidden;
}
.kanban-card-meta {
    font-size: 0.7rem;
    color: var(--text-muted);
}

/* ── Send Reply button ── */
.send-email-btn > button {
    background: rgba(59,130,246,0.12) !important;
    border-color: rgba(59,130,246,0.35) !important;
    color: #60a5fa !important;
}
.send-email-btn > button:hover {
    background: rgba(59,130,246,0.22) !important;
    border-color: rgba(59,130,246,0.55) !important;
    box-shadow: 0 0 12px rgba(59,130,246,0.2) !important;
    color: #93c5fd !important;
}

/* ── Scrollbar ── */
* { scrollbar-width: thin; scrollbar-color: rgba(99,102,241,0.3) transparent; }
*::-webkit-scrollbar { width: 4px; height: 4px; }
*::-webkit-scrollbar-track { background: transparent; }
*::-webkit-scrollbar-thumb { background: rgba(99,102,241,0.3); border-radius: 99px; }
</style>
""", unsafe_allow_html=True)


# ─── Session state defaults ────────────────────────────────────────────────────
if "ticket_log"   not in st.session_state: st.session_state.ticket_log   = []
if "ingested"     not in st.session_state: st.session_state.ingested     = False
if "ingest_info"  not in st.session_state: st.session_state.ingest_info  = {}
if "sample_query" not in st.session_state: st.session_state.sample_query = ""
if "last_result"  not in st.session_state: st.session_state.last_result  = None
if "rated_ids"    not in st.session_state: st.session_state.rated_ids    = {}  # ticket_id → 'thumbs_up'|'thumbs_down'
if "ocr_running"  not in st.session_state: st.session_state.ocr_running  = False
# Email config persisted in session
if "email_cfg"    not in st.session_state: st.session_state.email_cfg    = {}
if "email_sent"   not in st.session_state: st.session_state.email_sent   = {}  # ticket_id → bool
# Few-shot toggle
if "use_few_shot" not in st.session_state: st.session_state.use_few_shot = True

# ─── Intent → badge class mapping ─────────────────────────────────────────────
INTENT_BADGE = {
    "billing":   "badge-billing",
    "account":   "badge-account",
    "technical": "badge-technical",
    "upgrade":   "badge-upgrade",
    "data":      "badge-data",
    "general":   "badge-general",
}
STATUS_BADGE = {
    "answered":  "badge-answered",
    "escalated": "badge-escalated",
    "error":     "badge-error",
}

SAMPLE_TICKETS = [
    ("💳 Duplicate Charge",      "I was charged $49 twice this month. Please help me get a refund!"),
    ("🔐 Account Locked",        "My account is locked after too many failed login attempts. I need access urgently."),
    ("🚨 API 429 Error",         "My API calls are returning 429 Too Many Requests errors since this morning."),
    ("⬆️ Upgrade to Business", "How many team seats does the Business plan include and how do I upgrade?"),
    ("📦 Data Export",           "I need to export all my data. How do I do that?"),
    ("🔑 Password Reset",        "I forgot my password and the reset email never arrived."),
]

MODELS = {
    "Llama 3.3 70B (Recommended)": "llama-3.3-70b-versatile",
    "Llama 3.1 8B (Fast)":         "llama-3.1-8b-instant",
    "Llama 4 Scout 17B (Preview)":  "meta-llama/llama-4-scout-17b-16e-instruct",
}


# ─── Utility helpers ──────────────────────────────────────────────────────────

def _check_vectorstore_exists() -> bool:
    vs = Path(VS_PATH)
    return vs.exists() and any(vs.iterdir())


def _confidence_color(score: float) -> str:
    """Return CSS color based on L2 distance confidence score."""
    if score < 0.7:  return "#22c55e"   # green — very confident
    if score < 1.0:  return "#4f8ef7"   # blue — confident
    if score < 1.2:  return "#f59e0b"   # amber — borderline
    return "#ef4444"                     # red — escalated


def _confidence_label(score: float) -> str:
    if score < 0.7:  return "Very High"
    if score < 1.0:  return "High"
    if score < 1.2:  return "Moderate"
    return "Low (Escalated)"


def _sidebar():
    """Render sidebar and return config dict."""
    st.sidebar.markdown(
        '<div class="sb-brand">'
        '<span class="sb-brand-icon">⚡</span>'
        '<div class="sb-brand-name">AutoSupport</div>'
        '<div class="sb-brand-tag">AI-Powered Support Reply Platform</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    # API Key
    groq_key = st.sidebar.text_input(
        "🔑 Groq API Key",
        type="password",
        placeholder="gsk_...",
        help="Get your free key at console.groq.com/keys",
    )

    # Model
    model_label = st.sidebar.selectbox("🤖 LLM Model", list(MODELS.keys()))
    model = MODELS[model_label]

    # Top-K
    top_k = st.sidebar.slider("🔍 Top-K Chunks", min_value=2, max_value=8, value=4,
                               help="Number of knowledge base chunks retrieved per query")

    st.sidebar.divider()
    st.sidebar.markdown("**⚙️ Pipeline Status**")

    # Vector store detection
    vs_exists = _check_vectorstore_exists()
    if vs_exists:
        st.session_state.ingested = True

    phase1_ok = st.session_state.ingested
    phase2_ok = phase1_ok
    phase3_ok = phase1_ok and bool(groq_key)

    def phase_indicator(label: str, ok: bool, detail: str = ""):
        icon  = "🟢" if ok else "🔴"
        color = "#22c55e" if ok else "#ef4444"
        dtext = f' <span style="color:#8b949e;font-size:0.7rem">{detail}</span>' if detail else ""
        st.sidebar.markdown(
            f'<div style="display:flex;align-items:center;gap:8px;padding:4px 0;">'
            f'{icon} <span style="color:{color};font-size:0.85rem;font-weight:500;">{label}</span>'
            f'{dtext}</div>',
            unsafe_allow_html=True,
        )

    info = st.session_state.ingest_info

    def phase_indicator(label: str, ok: bool, detail: str = ""):
        dot = "on" if ok else "off"
        st.sidebar.markdown(
            f'<div class="status-row">'
            f'<span class="status-dot {dot}"></span>'
            f'<span class="status-label">{label}</span>'
            f'<span class="status-detail">{detail}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.sidebar.markdown(
        '<div style="font-size:0.7rem;font-weight:700;letter-spacing:0.08em;'
        'text-transform:uppercase;color:#475569;margin:1rem 0 0.5rem;">'
        'Pipeline Status</div>',
        unsafe_allow_html=True,
    )

    phase_indicator("Ingestion",  phase1_ok,
                    f"{info.get('num_chunks','')} chunks" if phase1_ok and info else "Not ingested")
    phase_indicator("Retrieval",  phase2_ok,
                    f"Top-{top_k} MMR" if phase2_ok else "Requires ingestion")
    phase_indicator("LLM",        phase3_ok,
                    "Ready" if phase3_ok else "Needs API key")

    st.sidebar.markdown('<hr style="margin:1rem 0;border-color:rgba(255,255,255,0.08)">', unsafe_allow_html=True)

    # Ingest button
    if st.sidebar.button("📥 Ingest Knowledge Base", use_container_width=True):
        with st.sidebar:
            with st.spinner("Ingesting documents…"):
                try:
                    from utils.rag_engine import ingest_documents
                    result = ingest_documents(KB_PATH, VS_PATH)
                    if result["status"] == "success":
                        st.session_state.ingested    = True
                        st.session_state.ingest_info = result
                        st.success(f"✅ {result['num_chunks']} chunks from {len(result['sources'])} source(s)")
                    else:
                        st.error(result.get("message", "Ingestion failed."))
                except Exception as e:
                    st.error(f"Error: {e}")

    st.sidebar.markdown(
        '<div style="text-align:center;color:#475569;font-size:0.68rem;padding-top:1.5rem;line-height:1.8;">'
        'LangChain · FAISS · Groq · Llama 3<br>'
        'sentence-transformers/all-MiniLM-L6-v2'
        '</div>',
        unsafe_allow_html=True,
    )

    # ── Email Settings expander ─────────────────────────────────────────
    st.sidebar.markdown(
        '<hr style="margin:1rem 0;border-color:rgba(255,255,255,0.08)">',
        unsafe_allow_html=True,
    )
    with st.sidebar.expander("📧 Email Settings", expanded=False):
        st.caption("Configure SMTP to send generated replies by email.")
        email_host = st.text_input(
            "SMTP Host", value=st.session_state.email_cfg.get("host", "smtp.gmail.com"),
            placeholder="smtp.gmail.com", key="email_host",
        )
        email_port = st.number_input(
            "Port", value=int(st.session_state.email_cfg.get("port", 465)),
            min_value=1, max_value=65535, step=1, key="email_port",
        )
        email_user = st.text_input(
            "Sender Email", value=st.session_state.email_cfg.get("user", ""),
            placeholder="support@yourcompany.com", key="email_user",
        )
        email_pass = st.text_input(
            "App Password", type="password",
            value=st.session_state.email_cfg.get("password", ""),
            help="Gmail: use an App Password (myaccount.google.com/apppasswords)",
            key="email_pass",
        )
        email_use_ssl = st.checkbox(
            "Use SSL (port 465)", value=st.session_state.email_cfg.get("use_ssl", True),
            help="Uncheck to use STARTTLS instead (port 587)",
            key="email_use_ssl",
        )
        email_to = st.text_input(
            "Default Recipient", value=st.session_state.email_cfg.get("to", ""),
            placeholder="customer@example.com", key="email_to",
        )
        # Persist to session state
        st.session_state.email_cfg = {
            "host":    email_host,
            "port":    email_port,
            "user":    email_user,
            "password": email_pass,
            "use_ssl": email_use_ssl,
            "to":      email_to,
        }

    # ── Few-Shot toggle ───────────────────────────────────────────
    with st.sidebar.expander("🎓 Few-Shot Feedback", expanded=False):
        st.session_state.use_few_shot = st.checkbox(
            "Inject top-rated examples into prompt",
            value=st.session_state.use_few_shot,
            help=(
                "When enabled, past 👍-rated replies of the same intent category "
                "are shown to the LLM as examples before generating a new reply."
            ),
            key="use_few_shot_cb",
        )
        if st.session_state.use_few_shot:
            st.caption("✅ Active — inject up to 3 examples per ticket")
        else:
            st.caption("⏸️ Disabled — standard prompting only")

    st.sidebar.markdown(
        '<div style="text-align:center;color:#475569;font-size:0.68rem;padding-top:1rem;line-height:1.8;">'
        'LangChain · FAISS · Groq · Llama 3<br>'
        'sentence-transformers/all-MiniLM-L6-v2'
        '</div>',
        unsafe_allow_html=True,
    )

    return {
        "groq_key":    groq_key,
        "model":       model,
        "top_k":       top_k,
        "email_cfg":   st.session_state.email_cfg,
        "use_few_shot":st.session_state.use_few_shot,
    }


# ─── Tab 1: Generate Reply ─────────────────────────────────────────────────────

def _tab_generate(config: dict):
    # ── Premium hero banner ──────────────────────────────────────────────────
    vs_ok  = st.session_state.ingested
    key_ok = bool(config.get("groq_key"))
    status_pill = (
        '<span class="hero-pill">🟢 Ready to generate</span>'
        if (vs_ok and key_ok)
        else '<span style="display:inline-flex;align-items:center;gap:6px;'
             'background:rgba(245,158,11,0.1);border:1px solid rgba(245,158,11,0.3);'
             'border-radius:99px;padding:4px 12px;font-size:0.75rem;font-weight:600;color:#fbbf24;">'
             '⚠️ Setup required</span>'
    )
    st.markdown(
        f'<div class="hero-wrap">'
        f'<div class="hero-logo">'
        f'<div class="hero-icon">⚡</div>'
        f'<div>'
        f'<div class="hero-title">AutoSupport</div>'
        f'<div class="hero-sub">Automated Support Reply Generator &mdash; LLM + RAG</div>'
        f'</div></div>'
        f'<div style="display:flex;flex-direction:column;align-items:flex-end;gap:6px;">'
        f'{status_pill}'
        f'<span style="font-size:0.68rem;color:#475569;">'
        f'Model: {config["model"].split("/")[-1]}</span>'
        f'</div></div>',
        unsafe_allow_html=True,
    )

    with st.container():
        st.markdown('<div class="section-header">🎫 Sample Tickets</div>', unsafe_allow_html=True)
        cols = st.columns(3)
        for i, (label, text) in enumerate(SAMPLE_TICKETS):
            if cols[i % 3].button(label, key=f"sample_{i}", use_container_width=True):
                st.session_state.sample_query = text

    st.markdown("")

    left_col, right_col = st.columns([6, 4], gap="large")

    with left_col:
        # ── Screenshot Upload ──────────────────────────────────────────────────
        with st.expander("📸 Upload Screenshot Ticket (Multimodal OCR)", expanded=False):
            up_col, prev_col = st.columns([3, 2])
            with up_col:
                uploaded = st.file_uploader(
                    "Drag & drop a screenshot",
                    type=["png", "jpg", "jpeg", "webp"],
                    key="screenshot_upload",
                    label_visibility="collapsed",
                    help="Upload a screenshot of a support ticket. Vision AI will extract the text.",
                )
                extract_btn = st.button(
                    "🔍 Extract Text from Screenshot",
                    disabled=(uploaded is None or not config["groq_key"]),
                    use_container_width=True,
                )
                if uploaded and not config["groq_key"]:
                    st.caption("⚠️ Add Groq API key in sidebar to enable OCR.")

            with prev_col:
                if uploaded:
                    st.image(uploaded, caption="Preview", use_container_width=True)

            # Run OCR
            if extract_btn and uploaded and config["groq_key"]:
                with st.spinner("👁️ Vision AI reading screenshot…"):
                    mime = f"image/{uploaded.type.split('/')[-1]}"
                    ocr_result = extract_ticket_from_image(
                        image_bytes=uploaded.read(),
                        groq_api_key=config["groq_key"],
                        mime_type=mime,
                    )
                if ocr_result["success"]:
                    st.session_state.sample_query = ocr_result["text"]
                    st.success("✅ Text extracted! Scroll down to review and click Generate Reply.")
                    st.session_state["ocr_source"] = uploaded.name
                    st.rerun()
                else:
                    st.error(f"❌ OCR failed: {ocr_result['error']}")

            # Show extracted text preview if just OCR'd
            if st.session_state.get("ocr_source") and st.session_state.sample_query:
                st.caption(f"🧠 Extracted from: `{st.session_state.get('ocr_source','')}` · Vision model: `llama-4-scout`")

        # ── Ticket Text Input ────────────────────────────────────────────────
        st.markdown('<div class="section-header">📝 Ticket Input</div>', unsafe_allow_html=True)
        query = st.text_area(
            label="",
            value=st.session_state.sample_query,
            height=120,
            placeholder="Type your support ticket here, or upload a screenshot above…",
            label_visibility="collapsed",
        )
        st.session_state.sample_query = query  # persist edits
        # Clear OCR source tag if user edits the text
        if st.session_state.get("ocr_source") and query != st.session_state.sample_query:
            st.session_state["ocr_source"] = ""

        col_btn, col_info = st.columns([2, 3])
        generate_clicked = col_btn.button(
            "🚀 Generate Reply",
            use_container_width=True,
            disabled=not st.session_state.ingested,
        )
        if not st.session_state.ingested:
            col_info.warning("⚠️ Ingest knowledge base first (sidebar).")

        # Run pipeline
        if generate_clicked and query.strip():
            if not config["groq_key"]:
                st.error("🔑 Enter your Groq API key in the sidebar first.")
            else:
                with st.spinner("🔍 Retrieving context… 🤖 Generating reply…"):
                    try:
                        from utils.rag_engine import process_ticket
                        result = process_ticket(
                            query             = query.strip(),
                            vector_store_path = VS_PATH,
                            groq_api_key      = config["groq_key"],
                            model             = config["model"],
                            top_k             = config["top_k"],
                            use_few_shot      = config.get("use_few_shot", True),
                        )
                        # ── Auto-evaluate using proxy reference from chunks ──
                        if not result.get("escalate") and result.get("reply"):
                            eval_scores = evaluate_reply(
                                generated=result["reply"],
                                reference=st.session_state.get("ref_answer", ""),
                                context_chunks=result.get("chunks", []),
                            )
                            result["eval_scores"] = eval_scores
                        else:
                            result["eval_scores"] = None

                        st.session_state.last_result = result
                        # Save to in-session log
                        is_screenshot = bool(st.session_state.get("ocr_source"))
                        log_entry = {
                            **result,
                            "query":           query.strip(),
                            "timestamp":       datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                            "chunks":          None,
                            "from_screenshot": is_screenshot,
                        }
                        st.session_state.ticket_log.append(log_entry)
                        # ── Feature 2: auto-save to SQLite triage store ──
                        try:
                            TicketStore().save_ticket({
                                **result,
                                "query":           query.strip(),
                                "timestamp":       log_entry["timestamp"],
                                "from_screenshot": is_screenshot,
                            })
                        except Exception:
                            pass   # DB errors must never block the pipeline

                        if is_screenshot:
                            st.session_state["ocr_source"] = ""  # clear after logging
                    except Exception as e:
                        st.error(f"Pipeline error: {e}")

        # Reference answer expander (for evaluation)
        with st.expander("📐 Add Reference Answer (for ROUGE/BLEU scoring)", expanded=False):
            st.caption(
                "Optional: paste the ideal/gold answer to score the reply against. "
                "Leave blank to auto-score using retrieved context."
            )
            ref_answer = st.text_area(
                label="", height=80,
                placeholder="The ideal answer would be…",
                label_visibility="collapsed",
                key="ref_answer_input",
            )
            st.session_state["ref_answer"] = ref_answer

        # Display result
        result = st.session_state.last_result
        if result:
            _render_reply_card(result, left_col)

    with right_col:
        _render_right_panel(result if result else None, config)


def _render_reply_card(result: dict, parent):
    intent    = result.get("intent", "general")
    status    = result.get("status", "answered")
    score     = result.get("confidence_score", 0)
    latency   = result.get("latency_ms", 0)
    reply     = result.get("reply", "")
    ticket_id = result.get("ticket_id", "")
    escalate  = result.get("escalate", False)

    badge_cls = INTENT_BADGE.get(intent, "badge-general")
    stat_cls  = STATUS_BADGE.get(status, "badge-answered")
    color     = _confidence_color(score)
    conf_pct  = max(0, int((1 - min(score / 1.5, 1.0)) * 100))

    card_class = "escalation-card" if escalate else "reply-card"

    # Header
    st.markdown(
        f'<div style="display:flex;align-items:center;gap:8px;margin-top:1rem;">'
        f'<span class="badge {badge_cls}">{intent}</span>'
        f'<span class="badge {stat_cls}">{status}</span>'
        f'<span style="margin-left:auto;color:#8b949e;font-size:0.75rem;">'
        f'{ticket_id} · {latency} ms</span></div>',
        unsafe_allow_html=True,
    )

    # Confidence bar
    label = _confidence_label(score)
    st.markdown(
        f'<div style="margin:8px 0 2px;display:flex;justify-content:space-between;">'
        f'<span style="font-size:0.75rem;color:#8b949e;">Confidence: <b style="color:{color}">{label}</b></span>'
        f'<span style="font-size:0.75rem;color:#8b949e;">L2={score}</span></div>'
        f'<div class="confidence-bar-wrap">'
        f'<div class="confidence-bar" style="width:{conf_pct}%;background:{color};"></div></div>',
        unsafe_allow_html=True,
    )

    # Reply text
    st.markdown(f'<div class="{"glass-card" if not escalate else "escalation-card"}">',
                unsafe_allow_html=True)
    if escalate:
        st.markdown("💳 **Escalated to Human Agent**")
    else:
        st.markdown("💬 **Generated Reply**")
    st.markdown(f'<div class="reply-text">{reply.replace(chr(10), "<br>")}</div>',
                unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    # ── ROUGE / BLEU Score cards ─────────────────────────────────────────────
    eval_scores = result.get("eval_scores")
    if eval_scores and not escalate:
        src = eval_scores.get("source", "proxy")
        src_icon = "👤" if src == "human" else "🤖"
        src_tip  = "Scored vs your reference" if src == "human" else "Auto-scored vs context"

        st.markdown(
            f'<div style="display:flex;align-items:center;gap:8px;margin:0.8rem 0 0.4rem;">'
            f'<span style="font-size:0.8rem;font-weight:600;color:#8b949e;">'
            f'📊 Evaluation Scores</span>'
            f'<span style="font-size:0.72rem;color:#8b949e;">{src_icon} {src_tip}</span>'
            f'</div>',
            unsafe_allow_html=True,
        )

        ec1, ec2, ec3, ec4 = st.columns(4)
        for col, metric, key in [
            (ec1, "ROUGE-1",  "rouge1"),
            (ec2, "ROUGE-L",  "rougeL"),
            (ec3, "BLEU-1",   "bleu1"),
            (ec4, "Overall",  "overall"),
        ]:
            val   = eval_scores.get(key)
            lbl, clr = score_label(val)
            col.markdown(
                f'<div style="background:#161b22;border:1px solid #30363d;'
                f'border-radius:8px;padding:0.6rem;text-align:center;">'
                f'<div style="font-size:0.7rem;color:#8b949e;margin-bottom:2px;">{metric}</div>'
                f'<div style="font-size:1rem;font-weight:700;color:{clr};">{lbl}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

    # ── Feedback row ────────────────────────────────────────────────────────
    current_rating = st.session_state.rated_ids.get(ticket_id)

    st.markdown(
        '<div style="margin-top:1rem;display:flex;align-items:center;gap:8px;">'
        '<span style="color:#8b949e;font-size:0.8rem;font-weight:500;">'
        'Was this reply helpful?</span></div>',
        unsafe_allow_html=True,
    )

    fb_col1, fb_col2, fb_col3, fb_col4 = st.columns([1, 1, 2, 2])

    # Determine button labels (highlight selected rating)
    up_label   = "👍 Yes" if current_rating != "thumbs_up"   else "✅ 👍 Helpful"
    down_label = "👎 No"  if current_rating != "thumbs_down" else "✅ 👎 Not helpful"

    if fb_col1.button(up_label,   key=f"fb_up_{ticket_id}",   use_container_width=True):
        save_feedback(
            ticket_id=ticket_id, rating="thumbs_up",
            intent=intent, query=result.get("query", ""),
            reply=reply, confidence_score=score, model=result.get("model", ""),
        )
        st.session_state.rated_ids[ticket_id] = "thumbs_up"
        st.rerun()

    if fb_col2.button(down_label, key=f"fb_down_{ticket_id}", use_container_width=True):
        save_feedback(
            ticket_id=ticket_id, rating="thumbs_down",
            intent=intent, query=result.get("query", ""),
            reply=reply, confidence_score=score, model=result.get("model", ""),
        )
        st.session_state.rated_ids[ticket_id] = "thumbs_down"
        st.rerun()

    # ── Download / Send Reply buttons ───────────────────────────────────────
    fb_col3.download_button(
        "📥 Download",
        data=reply,
        file_name=f"{ticket_id}_reply.txt",
        mime="text/plain",
        use_container_width=True,
    )

    if not escalate:
        # ── Feature 1: Real Send Reply via SMTP ─────────────────────────────
        email_cfg    = st.session_state.get("email_cfg", {})
        recipient    = email_cfg.get("to", "")
        smtp_ready   = is_smtp_configured(email_cfg, recipient)
        already_sent = st.session_state.email_sent.get(ticket_id, False)

        send_label = "✅ Email Sent" if already_sent else "📧 Send Reply"
        with fb_col4:
            st.markdown('<div class="send-email-btn">', unsafe_allow_html=True)
            if st.button(
                send_label,
                key=f"send_email_{ticket_id}",
                use_container_width=True,
                disabled=not smtp_ready or already_sent,
                help=(
                    "Configure SMTP in the sidebar 📧 Email Settings to enable."
                    if not smtp_ready else f"Send to {recipient}"
                ),
            ):
                with st.spinner(f"📧 Sending to {recipient}…"):
                    send_result = send_reply_email(
                        to=recipient,
                        subject=f"Re: Your Support Request [{ticket_id}]",
                        body=reply,
                        smtp_cfg=email_cfg,
                    )
                if send_result["success"]:
                    st.session_state.email_sent[ticket_id] = True
                    st.success(f"✅ Reply emailed to **{recipient}**")
                    st.rerun()
                else:
                    st.error(f"❌ Email failed: {send_result['error']}")
            st.markdown('</div>', unsafe_allow_html=True)


def _render_right_panel(result: dict | None, config: dict):
    st.markdown('<div class="section-header">🔬 Pipeline Details</div>', unsafe_allow_html=True)

    if result is None:
        st.markdown(
            '<div style="color:#8b949e;font-size:0.85rem;text-align:center;'
            'padding:2rem 0;">Run a ticket to see pipeline details here.</div>',
            unsafe_allow_html=True,
        )
        return

    # Pipeline steps
    few_shot_count = result.get("few_shot_count", 0) or 0
    use_few_shot   = st.session_state.get("use_few_shot", True)
    few_shot_val   = (
        "Off" if not use_few_shot
        else f"{few_shot_count} injected" if few_shot_count > 0
        else "None yet"
    )

    steps = [
        ("📥", "Phase 1 — Ingestion",    "Documents loaded & indexed", "✅ Done"),
        ("🎯", "Intent Classifier",       "Keyword matching (5 categories)", result.get("intent", "—").title()),
        ("🔍", "MMR Retrieval",           f"Top-{config['top_k']} diverse chunks", f"{len(result.get('chunks') or [])} chunks"),
        ("📊", "Confidence Score",        "L2 distance threshold < 1.2",
         "✅ Generate" if not result.get("escalate") else "⚠️ Escalate"),
        ("🎓", "Few-Shot Examples",       "Top-rated feedback (same intent)", few_shot_val),
        ("🤖", "LLM Generation",         result.get("model", "—"),
         "✅ Reply" if not result.get("escalate") else "⏭️ Skipped"),
    ]

    for icon, label, detail, value in steps:
        st.markdown(
            f'<div class="pipeline-step">'
            f'<span class="step-icon">{icon}</span>'
            f'<div><div class="step-label">{label}</div>'
            f'<div style="font-size:0.75rem;color:#8b949e;">{detail}</div></div>'
            f'<div class="step-value">{value}</div></div>',
            unsafe_allow_html=True,
        )

    # Retrieved chunks
    chunks = result.get("chunks")
    if chunks:
        st.markdown('<div class="section-header">📄 Retrieved Context Chunks</div>',
                    unsafe_allow_html=True)
        for i, chunk in enumerate(chunks, 1):
            source = chunk.metadata.get("source", "knowledge_base")
            preview = chunk.page_content[:280].replace("\n", " ")
            st.markdown(
                f'<div class="chunk-card">'
                f'<div style="color:#4f8ef7;font-size:0.78rem;font-weight:600;'
                f'margin-bottom:4px;">Chunk {i} · {source}</div>'
                f'{preview}…</div>',
                unsafe_allow_html=True,
            )


# ─── Tab 2: Ticket Log ────────────────────────────────────────────────────────

def _tab_log():
    log = st.session_state.ticket_log

    # ── Session metrics ─────────────────────────────────────────────────────
    total      = len(log)
    answered   = sum(1 for t in log if t.get("status") == "answered")
    escalated  = sum(1 for t in log if t.get("status") == "escalated")
    avg_lat    = (sum(t.get("latency_ms", 0) for t in log) / total) if total else 0

    # ── Feedback stats (persisted across sessions) ───────────────────────────
    fb_stats = get_stats()
    approval  = fb_stats["approval_rate"]
    approx_color = (
        "#22c55e" if approval >= 80
        else "#f59e0b" if approval >= 60
        else "#ef4444"
    )

    m1, m2, m3, m4, m5 = st.columns(5)
    for col, label, value, icon in [
        (m1, "Total Tickets",    str(total),            "🎫"),
        (m2, "Auto-Answered",    str(answered),          "✅"),
        (m3, "Escalated",        str(escalated),         "⚠️"),
        (m4, "Avg Latency",      f"{avg_lat:.0f} ms",   "⏱️"),
        (m5, "Approval Rate",    f"{approval}%",         "⭐"),
    ]:
        col.markdown(
            f'<div class="metric-box">'
            f'<div style="font-size:1.5rem">{icon}</div>'
            f'<div class="metric-value" style="color:{approx_color if label=="Approval Rate" else "#4f8ef7"}">'
            f'{value}</div>'
            f'<div class="metric-label">{label}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    st.markdown("")

    # ── Feedback Analytics ───────────────────────────────────────────────────
    if fb_stats["total"] > 0:
        st.markdown('<div class="section-header">📊 Feedback Analytics</div>',
                    unsafe_allow_html=True)

        fa1, fa2, fa3 = st.columns([1, 1, 2])

        # Thumbs up/down counts
        fa1.markdown(
            f'<div class="metric-box">'
            f'<div style="font-size:1.8rem">👍</div>'
            f'<div class="metric-value" style="color:#22c55e">{fb_stats["thumbs_up"]}</div>'
            f'<div class="metric-label">Helpful</div></div>',
            unsafe_allow_html=True,
        )
        fa2.markdown(
            f'<div class="metric-box">'
            f'<div style="font-size:1.8rem">👎</div>'
            f'<div class="metric-value" style="color:#ef4444">{fb_stats["thumbs_down"]}</div>'
            f'<div class="metric-label">Not Helpful</div></div>',
            unsafe_allow_html=True,
        )

        # Per-intent breakdown table
        with fa3:
            by_intent = fb_stats.get("by_intent", {})
            if by_intent:
                st.markdown(
                    '<div style="background:#161b22;border:1px solid #30363d;'
                    'border-radius:10px;padding:1rem;">'
                    '<div style="font-size:0.8rem;font-weight:600;color:#8b949e;'
                    'margin-bottom:8px;">Ratings by Intent</div>',
                    unsafe_allow_html=True,
                )
                for intent_name, counts in by_intent.items():
                    total_i = counts["up"] + counts["down"]
                    pct = int((counts["up"] / total_i) * 100) if total_i else 0
                    badge_cls = INTENT_BADGE.get(intent_name, "badge-general")
                    st.markdown(
                        f'<div style="display:flex;align-items:center;gap:8px;'
                        f'margin:4px 0;font-size:0.8rem;">'
                        f'<span class="badge {badge_cls}" style="min-width:70px;'
                        f'text-align:center">{intent_name}</span>'
                        f'<span style="color:#22c55e">👍 {counts["up"]}</span>'
                        f'<span style="color:#ef4444">👎 {counts["down"]}</span>'
                        f'<span style="margin-left:auto;color:#8b949e;'
                        f'font-weight:600">{pct}%</span></div>',
                        unsafe_allow_html=True,
                    )
                st.markdown('</div>', unsafe_allow_html=True)

        # Export feedback
        fb_records = load_feedback()
        if fb_records:
            st.download_button(
                "📤 Export Feedback JSON",
                data=json.dumps(fb_records, indent=2),
                file_name=f"feedback_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                mime="application/json",
            )

        st.markdown("")

    if not log:
        st.info("📭 No tickets processed yet. Go to **Generate Reply** tab to start.")
        return

    # Export tickets
    col1, col2 = st.columns([1, 5])
    export_data = json.dumps(
        [{k: v for k, v in t.items() if k != "chunks"} for t in log],
        indent=2,
    )
    col1.download_button(
        "📤 Export Tickets JSON",
        data=export_data,
        file_name=f"autosupport_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
        mime="application/json",
    )

    st.markdown('<div class="section-header">📋 Ticket History</div>', unsafe_allow_html=True)

    for i, ticket in enumerate(reversed(log)):
        intent   = ticket.get("intent", "general")
        status   = ticket.get("status", "answered")
        latency  = ticket.get("latency_ms", "—")
        ts       = ticket.get("timestamp", "—")
        tid      = ticket.get("ticket_id", "—")
        rating   = st.session_state.rated_ids.get(tid, "")
        rating_icon = " 👍" if rating == "thumbs_up" else " 👎" if rating == "thumbs_down" else ""

        with st.expander(
            f"🎫 {tid}  ·  {ts}  ·  {intent.title()}  ·  {status}  ·  {latency} ms{rating_icon}",
            expanded=False,
        ):
            cols = st.columns([1, 1])
            with cols[0]:
                st.markdown("**📥 Customer Query**")
                st.code(ticket.get("query", ""), language=None)
            with cols[1]:
                st.markdown("**📤 Generated Reply**")
                st.code(ticket.get("reply", ""), language=None)

            meta_cols = st.columns(4)
            meta_cols[0].metric("Confidence", ticket.get("confidence_score", "—"))
            meta_cols[1].metric("Latency",    f"{latency} ms")
            meta_cols[2].metric("Model",      ticket.get("model", "—").split("-")[0])
            meta_cols[3].metric("Feedback",   rating_icon if rating_icon else "Not rated")


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    config = _sidebar()

    tab1, tab2 = st.tabs(["⚡ Generate Reply", "📋 Ticket Log"])

    with tab1:
        _tab_generate(config)

    with tab2:
        _tab_log()


if __name__ == "__main__":
    main()
