"""
AutoSupport — Feedback Module
==============================
Saves and retrieves 👍/👎 feedback for generated replies.
Records are stored in ~/.autosupport/feedback_log.json (ASCII-safe path).
"""

import json
import os
from datetime import datetime
from pathlib import Path

FEEDBACK_DIR  = Path.home() / ".autosupport"
FEEDBACK_FILE = FEEDBACK_DIR / "feedback_log.json"


def _load_all() -> list[dict]:
    if not FEEDBACK_FILE.exists():
        return []
    with open(FEEDBACK_FILE, encoding="utf-8") as f:
        try:
            return json.load(f)
        except json.JSONDecodeError:
            return []


def _save_all(records: list[dict]) -> None:
    FEEDBACK_DIR.mkdir(parents=True, exist_ok=True)
    with open(FEEDBACK_FILE, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)


def save_feedback(
    ticket_id: str,
    rating: str,          # "thumbs_up" | "thumbs_down"
    intent: str,
    query: str,
    reply: str,
    confidence_score: float,
    model: str,
) -> dict:
    """
    Persist a feedback record.
    Returns the saved record.
    """
    record = {
        "ticket_id":        ticket_id,
        "rating":           rating,
        "intent":           intent,
        "query":            query,
        "reply":            reply,
        "confidence_score": confidence_score,
        "model":            model,
        "timestamp":        datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
    }
    records = _load_all()
    # Overwrite previous feedback for same ticket if it exists
    records = [r for r in records if r.get("ticket_id") != ticket_id]
    records.append(record)
    _save_all(records)
    return record


def load_feedback() -> list[dict]:
    """Return all feedback records, newest first."""
    return list(reversed(_load_all()))


def get_stats() -> dict:
    """
    Compute aggregate feedback statistics.

    Returns:
        total, thumbs_up, thumbs_down, approval_rate,
        by_intent (dict[intent → {up, down}])
    """
    records     = _load_all()
    total       = len(records)
    thumbs_up   = sum(1 for r in records if r.get("rating") == "thumbs_up")
    thumbs_down = total - thumbs_up
    approval    = round((thumbs_up / total) * 100, 1) if total else 0.0

    by_intent: dict[str, dict[str, int]] = {}
    for r in records:
        intent = r.get("intent", "general")
        by_intent.setdefault(intent, {"up": 0, "down": 0})
        if r.get("rating") == "thumbs_up":
            by_intent[intent]["up"] += 1
        else:
            by_intent[intent]["down"] += 1

    return {
        "total":        total,
        "thumbs_up":    thumbs_up,
        "thumbs_down":  thumbs_down,
        "approval_rate": approval,
        "by_intent":    by_intent,
    }
