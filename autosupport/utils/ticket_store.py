"""
AutoSupport — Ticket Store (SQLite)
=====================================
Persistent ticket storage using stdlib sqlite3.
No extra pip dependencies required.

Database: ~/.autosupport/tickets.db  (ASCII-safe path, same pattern as FAISS index)

Ticket statuses (Kanban columns):
    pending   → ticket saved but not yet actioned
    answered  → LLM generated a reply
    escalated → low confidence, routed to human
    closed    → manually marked done by agent

Usage:
    from utils.ticket_store import TicketStore
    store = TicketStore()
    store.save_ticket(result_dict)         # upsert by ticket_id
    tickets = store.load_all()             # list[dict], newest first
    store.update_status(tid, "closed")
    store.delete_ticket(tid)
"""

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Optional


# DB lives in the same ASCII-safe dir as FAISS index and feedback log
_DB_DIR  = Path.home() / ".autosupport"
_DB_PATH = _DB_DIR / "tickets.db"

# Valid Kanban column statuses
VALID_STATUSES = {"pending", "answered", "escalated", "closed"}

# Column order for Kanban display
KANBAN_ORDER = ["pending", "answered", "escalated", "closed"]


# ─────────────────────────────────────────────────────────────────────────────
#  TicketStore
# ─────────────────────────────────────────────────────────────────────────────

class TicketStore:
    """SQLite-backed store for support tickets."""

    def __init__(self, db_path: Optional[Path] = None):
        self._db_path = db_path or _DB_PATH
        self._init_db()

    # ── Setup ───────────────────────────────────────────────────────────────

    def _init_db(self) -> None:
        """Create the tickets table if it doesn't exist."""
        _DB_DIR.mkdir(parents=True, exist_ok=True)
        with self._conn() as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS tickets (
                    ticket_id        TEXT PRIMARY KEY,
                    query            TEXT NOT NULL DEFAULT '',
                    reply            TEXT NOT NULL DEFAULT '',
                    intent           TEXT NOT NULL DEFAULT 'general',
                    status           TEXT NOT NULL DEFAULT 'pending',
                    confidence_score REAL NOT NULL DEFAULT 0.0,
                    model            TEXT NOT NULL DEFAULT '',
                    latency_ms       REAL NOT NULL DEFAULT 0.0,
                    timestamp        TEXT NOT NULL DEFAULT '',
                    from_screenshot  INTEGER NOT NULL DEFAULT 0,
                    few_shot_count   INTEGER NOT NULL DEFAULT 0,
                    escalate         INTEGER NOT NULL DEFAULT 0
                )
            """)

    def _conn(self) -> sqlite3.Connection:
        """Return a context-managed SQLite connection."""
        conn = sqlite3.connect(str(self._db_path))
        conn.row_factory = sqlite3.Row
        return conn

    # ── Write ───────────────────────────────────────────────────────────────

    def save_ticket(self, result: dict) -> None:
        """
        Upsert a ticket from a process_ticket() result dict.
        If ticket_id already exists, the record is fully updated.
        The status is derived from result['status']:
          'answered'  → 'answered'
          'escalated' → 'escalated'
          anything else → 'pending'
        """
        tid    = result.get("ticket_id") or ""
        if not tid:
            return

        raw_status = result.get("status", "pending")
        status = raw_status if raw_status in VALID_STATUSES else "pending"

        with self._conn() as conn:
            conn.execute("""
                INSERT INTO tickets
                    (ticket_id, query, reply, intent, status,
                     confidence_score, model, latency_ms, timestamp,
                     from_screenshot, few_shot_count, escalate)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?)
                ON CONFLICT(ticket_id) DO UPDATE SET
                    query            = excluded.query,
                    reply            = excluded.reply,
                    intent           = excluded.intent,
                    status           = excluded.status,
                    confidence_score = excluded.confidence_score,
                    model            = excluded.model,
                    latency_ms       = excluded.latency_ms,
                    timestamp        = excluded.timestamp,
                    from_screenshot  = excluded.from_screenshot,
                    few_shot_count   = excluded.few_shot_count,
                    escalate         = excluded.escalate
            """, (
                tid,
                result.get("query", ""),
                result.get("reply", ""),
                result.get("intent", "general"),
                status,
                float(result.get("confidence_score", 0.0)),
                result.get("model", ""),
                float(result.get("latency_ms", 0.0)),
                result.get("timestamp") or datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                1 if result.get("from_screenshot") else 0,
                int(result.get("few_shot_count", 0)),
                1 if result.get("escalate") else 0,
            ))

    def update_status(self, ticket_id: str, new_status: str) -> bool:
        """
        Move a ticket to a new Kanban column.
        Returns True if a record was updated.
        """
        if new_status not in VALID_STATUSES:
            raise ValueError(f"Invalid status: {new_status!r}. Must be one of {VALID_STATUSES}")
        with self._conn() as conn:
            cur = conn.execute(
                "UPDATE tickets SET status = ? WHERE ticket_id = ?",
                (new_status, ticket_id),
            )
            return cur.rowcount > 0

    def delete_ticket(self, ticket_id: str) -> bool:
        """Hard-delete a ticket. Returns True if deleted."""
        with self._conn() as conn:
            cur = conn.execute("DELETE FROM tickets WHERE ticket_id = ?", (ticket_id,))
            return cur.rowcount > 0

    # ── Read ────────────────────────────────────────────────────────────────

    def load_all(self) -> list[dict]:
        """Return all tickets as list[dict], newest first."""
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM tickets ORDER BY timestamp DESC"
            ).fetchall()
        return [dict(r) for r in rows]

    def load_by_status(self, status: str) -> list[dict]:
        """Return tickets for a specific Kanban column, newest first."""
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM tickets WHERE status = ? ORDER BY timestamp DESC",
                (status,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_counts(self) -> dict[str, int]:
        """Return {status: count} for all Kanban columns."""
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT status, COUNT(*) as cnt FROM tickets GROUP BY status"
            ).fetchall()
        counts = {s: 0 for s in VALID_STATUSES}
        for row in rows:
            counts[row["status"]] = row["cnt"]
        return counts

    def get_stats(self) -> dict:
        """
        Overall aggregate stats for the triage dashboard.
        Returns: total, by_status, avg_latency_ms, avg_confidence
        """
        all_tickets = self.load_all()
        total = len(all_tickets)
        if total == 0:
            return {
                "total": 0,
                "by_status": {s: 0 for s in VALID_STATUSES},
                "avg_latency_ms": 0.0,
                "avg_confidence": 0.0,
            }

        by_status = {s: 0 for s in VALID_STATUSES}
        lat_sum = conf_sum = 0.0
        for t in all_tickets:
            by_status[t["status"]] = by_status.get(t["status"], 0) + 1
            lat_sum  += t.get("latency_ms", 0) or 0
            conf_sum += t.get("confidence_score", 0) or 0

        return {
            "total":           total,
            "by_status":       by_status,
            "avg_latency_ms":  round(lat_sum  / total, 1),
            "avg_confidence":  round(conf_sum / total, 4),
        }
