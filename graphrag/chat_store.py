"""
Chat and session history for the Graph-RAG chatbot (SQLite, graphrag_store/chat.db).

Why SQLite: a single file with no server, built into Python, and already used
for graph.db. Every assistant turn keeps its evidence, reference chains,
boundary notices, grounding score, latency and tokens (``meta`` JSON), and user
feedback (thumbs up/down), so real usage can be analysed and fed back into the
evaluation set. For a shared multi-user server, swap this module for
PostgreSQL; the interface (create/list/rename/delete sessions, add/list
messages, rate) stays the same.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone

from graphrag import config

SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS sessions (
    session_id  TEXT PRIMARY KEY,
    title       TEXT NOT NULL,
    mode        TEXT NOT NULL DEFAULT 'graph',
    created_at  TEXT NOT NULL,
    updated_at  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    message_id  INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  TEXT NOT NULL REFERENCES sessions(session_id) ON DELETE CASCADE,
    role        TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content     TEXT NOT NULL,
    mode        TEXT,
    standalone_question TEXT,
    meta        TEXT,
    rating      INTEGER,            -- 1 = helpful, -1 = not helpful, NULL = unrated
    created_at  TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, message_id);
CREATE INDEX IF NOT EXISTS idx_sessions_updated ON sessions(updated_at DESC);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class ChatStore:
    def __init__(self, db_path: str | None = None):
        self.db_path = db_path or config.store_file("chat.db")
        self._lock = threading.Lock()          # Gradio handlers run on worker threads
        self.con = sqlite3.connect(self.db_path, check_same_thread=False)
        self.con.row_factory = sqlite3.Row
        self.con.executescript(SCHEMA)
        self.con.commit()

    # ── sessions ────────────────────────────────────────────────────────────
    def create_session(self, title: str = "New chat", mode: str = "graph") -> str:
        sid = uuid.uuid4().hex
        with self._lock:
            self.con.execute("INSERT INTO sessions VALUES (?,?,?,?,?)", (sid, title, mode, _now(), _now()))
            self.con.commit()
        return sid

    def list_sessions(self, limit: int = 100) -> list[dict]:
        with self._lock:
            rows = self.con.execute(
                "SELECT s.*, (SELECT COUNT(*) FROM messages m WHERE m.session_id = s.session_id) AS n "
                "FROM sessions s ORDER BY updated_at DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows]

    def get_session(self, sid: str) -> dict | None:
        with self._lock:
            r = self.con.execute("SELECT * FROM sessions WHERE session_id = ?", (sid,)).fetchone()
        return dict(r) if r else None

    def rename_session(self, sid: str, title: str) -> None:
        with self._lock:
            self.con.execute("UPDATE sessions SET title = ?, updated_at = ? WHERE session_id = ?",
                             (title.strip()[:120] or "Untitled", _now(), sid))
            self.con.commit()

    def repair_titles(self, make_title) -> int:
        """Fix titles that were saved as the first question cut at 60/80 characters (older
        versions). Titles the user renamed are left alone; activity order is not changed."""
        fixed = 0
        with self._lock:
            rows = self.con.execute(
                "SELECT s.session_id, s.title, (SELECT content FROM messages m WHERE m.session_id = s.session_id "
                "AND m.role = 'user' ORDER BY message_id LIMIT 1) AS first FROM sessions s").fetchall()
            for sid, title, first in rows:
                if first and title != first and title in (first[:60], first[:80]):
                    self.con.execute("UPDATE sessions SET title = ? WHERE session_id = ?", (make_title(first), sid))
                    fixed += 1
            self.con.commit()
        return fixed

    def delete_session(self, sid: str) -> None:
        with self._lock:
            self.con.execute("DELETE FROM sessions WHERE session_id = ?", (sid,))
            self.con.commit()

    # ── messages ────────────────────────────────────────────────────────────
    def add_message(self, sid: str, role: str, content: str, mode: str | None = None,
                    standalone_question: str | None = None, meta: dict | None = None) -> int:
        with self._lock:
            cur = self.con.execute(
                "INSERT INTO messages (session_id, role, content, mode, standalone_question, meta, created_at) "
                "VALUES (?,?,?,?,?,?,?)",
                (sid, role, content, mode, standalone_question,
                 json.dumps(meta, ensure_ascii=False) if meta is not None else None, _now()))
            self.con.execute("UPDATE sessions SET updated_at = ? WHERE session_id = ?", (_now(), sid))
            self.con.commit()
            return cur.lastrowid

    def messages(self, sid: str) -> list[dict]:
        with self._lock:
            rows = self.con.execute("SELECT * FROM messages WHERE session_id = ? ORDER BY message_id",
                                    (sid,)).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["meta"] = json.loads(d["meta"]) if d["meta"] else None
            out.append(d)
        return out

    def delete_messages(self, sid: str, message_ids: list[int]) -> None:
        """Remove messages (a question and its answer) from a chat's history."""
        if not message_ids:
            return
        with self._lock:
            self.con.executemany("DELETE FROM messages WHERE session_id = ? AND message_id = ?",
                                 [(sid, m) for m in message_ids])
            self.con.execute("UPDATE sessions SET updated_at = ? WHERE session_id = ?", (_now(), sid))
            self.con.commit()

    def rate(self, message_id: int, rating: int | None) -> None:
        with self._lock:
            self.con.execute("UPDATE messages SET rating = ? WHERE message_id = ?", (rating, message_id))
            self.con.commit()

    def export_session(self, sid: str) -> dict:
        return {"session": self.get_session(sid), "messages": self.messages(sid)}

    def close(self) -> None:
        self.con.close()
