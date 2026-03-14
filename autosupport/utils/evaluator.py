"""
AutoSupport — Evaluation Module
================================
Computes ROUGE and BLEU scores to measure reply quality.

How it works:
- ROUGE-1  : unigram overlap (word-level recall/precision/F1)
- ROUGE-L  : longest common subsequence (captures sentence structure)
- BLEU-1   : 1-gram precision with brevity penalty (via NLTK)

Usage:
  scores = evaluate_reply(generated_reply, reference_answer)
  # → {"rouge1": 0.72, "rougeL": 0.65, "bleu1": 0.68, "overall": 0.68}

If no reference is provided, auto-generates one from the retrieved context
chunks using the highest-scoring sentence as a proxy reference.
"""

import re
from typing import Optional


def _extract_proxy_reference(context_chunks: list) -> str:
    """
    Build a proxy reference answer from the top context chunk
    when no human reference is provided.
    """
    if not context_chunks:
        return ""
    top_chunk = context_chunks[0].page_content
    # Extract answer text from FAQ Q&A format ("A: ...")
    match = re.search(r"A:\s*(.+?)(?:\n|$)", top_chunk, re.DOTALL)
    if match:
        return match.group(1).strip()[:600]
    # Fallback: use first 300 chars of the chunk
    return top_chunk[:300].strip()


def evaluate_reply(
    generated: str,
    reference: Optional[str] = None,
    context_chunks: Optional[list] = None,
) -> dict:
    """
    Compute ROUGE-1, ROUGE-L, and BLEU-1 scores.

    Args:
        generated      : The LLM-generated reply text.
        reference      : Optional human-written gold answer.
        context_chunks : Retrieved chunks used to build a proxy reference
                         when no human reference is given.

    Returns:
        dict with keys: rouge1, rougeL, bleu1, overall, source
            source = "human" | "proxy" | "unavailable"
    """
    # ── Build reference ────────────────────────────────────────────────────
    ref_source = "unavailable"
    if reference and reference.strip():
        ref_text   = reference.strip()
        ref_source = "human"
    elif context_chunks:
        ref_text   = _extract_proxy_reference(context_chunks)
        ref_source = "proxy"
    else:
        return {
            "rouge1":  None,
            "rougeL":  None,
            "bleu1":   None,
            "overall": None,
            "source":  "unavailable",
        }

    if not ref_text or not generated.strip():
        return {
            "rouge1":  None,
            "rougeL":  None,
            "bleu1":   None,
            "overall": None,
            "source":  ref_source,
        }

    # ── ROUGE ──────────────────────────────────────────────────────────────
    try:
        from rouge_score import rouge_scorer
        scorer = rouge_scorer.RougeScorer(["rouge1", "rougeL"], use_stemmer=True)
        scores = scorer.score(ref_text, generated)
        r1 = round(scores["rouge1"].fmeasure, 4)
        rl = round(scores["rougeL"].fmeasure, 4)
    except ImportError:
        r1 = rl = None

    # ── BLEU-1 ─────────────────────────────────────────────────────────────
    try:
        import nltk
        # Download tokenizer data quietly if needed
        try:
            nltk.data.find("tokenizers/punkt_tab")
        except LookupError:
            nltk.download("punkt_tab", quiet=True)

        from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
        from nltk.tokenize import word_tokenize

        ref_tokens = word_tokenize(ref_text.lower())
        hyp_tokens = word_tokenize(generated.lower())
        smooth     = SmoothingFunction().method1
        bleu1      = round(
            sentence_bleu([ref_tokens], hyp_tokens,
                          weights=(1, 0, 0, 0),
                          smoothing_function=smooth),
            4,
        )
    except Exception:
        bleu1 = None

    # ── Overall composite score ────────────────────────────────────────────
    available = [s for s in [r1, rl, bleu1] if s is not None]
    overall   = round(sum(available) / len(available), 4) if available else None

    return {
        "rouge1":  r1,
        "rougeL":  rl,
        "bleu1":   bleu1,
        "overall": overall,
        "source":  ref_source,
    }


def score_label(score: Optional[float]) -> tuple[str, str]:
    """
    Return (label, hex_color) for a score value.
    Used by the UI to display colored badges.
    """
    if score is None:
        return ("N/A", "#8b949e")
    if score >= 0.70:
        return (f"{score:.0%} ⭐ Excellent", "#22c55e")
    if score >= 0.50:
        return (f"{score:.0%} Good",          "#4f8ef7")
    if score >= 0.30:
        return (f"{score:.0%} Fair",          "#f59e0b")
    return     (f"{score:.0%} Low",           "#ef4444")
