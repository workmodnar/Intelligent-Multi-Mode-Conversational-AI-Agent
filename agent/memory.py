"""SQLite-backed conversational memory."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime
import json
import logging
import sqlite3
from pathlib import Path
from typing import Any, Iterator

from config import settings

logger = logging.getLogger(__name__)


class ChatMemory:
    """Persist and retrieve recent chat turns by session."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = Path(db_path or settings.sqlite_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        except sqlite3.Error:
            conn.rollback()
            logger.exception("SQLite operation failed")
            raise
        finally:
            conn.close()

    def initialize(self) -> None:
        schema_path = Path(__file__).resolve().parent.parent / "database" / "schema.sql"
        with self.connect() as conn:
            conn.executescript(schema_path.read_text(encoding="utf-8"))
            
            # Check if columns mode_used and sources_used exist, if not, add them (migration)
            cursor = conn.execute("PRAGMA table_info(messages)")
            columns = [row["name"] for row in cursor.fetchall()]
            if "mode_used" not in columns:
                try:
                    conn.execute("ALTER TABLE messages ADD COLUMN mode_used TEXT")
                except sqlite3.Error:
                    pass
            if "sources_used" not in columns:
                try:
                    conn.execute("ALTER TABLE messages ADD COLUMN sources_used TEXT")
                except sqlite3.Error:
                    pass

    def save_turn(
        self,
        session_id: str,
        user_message: str,
        assistant_message: str,
        mode_used: str | None = None,
        sources_used: list[str] | None = None,
    ) -> None:
        sources_json = json.dumps(sources_used or [])
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO messages (session_id, user_message, assistant_message, mode_used, sources_used) VALUES (?, ?, ?, ?, ?)",
                (session_id, user_message, assistant_message, mode_used or "GENERAL", sources_json),
            )

    def get_recent_messages(self, session_id: str, limit: int | None = None) -> list[dict[str, Any]]:
        row_limit = limit or settings.memory_limit
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT user_message, assistant_message, mode_used, sources_used
                FROM messages
                WHERE session_id = ?
                ORDER BY timestamp DESC, id DESC
                LIMIT ?
                """,
                (session_id, row_limit),
            ).fetchall()

        messages: list[dict[str, Any]] = []
        for row in reversed(rows):
            messages.append({"role": "user", "content": row["user_message"]})
            
            sources_list = []
            if row["sources_used"]:
                try:
                    sources_list = json.loads(row["sources_used"])
                except Exception:
                    sources_list = []
                    
            messages.append({
                "role": "assistant",
                "content": row["assistant_message"],
                "metadata": {
                    "mode_used": row["mode_used"] or "GENERAL",
                    "sources_used": sources_list,
                }
            })
        return messages

    def get_recent_messages_across_sessions(
        self,
        exclude_session_id: str | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """Return recent turns from all sessions, newest sessions last in chat order."""
        row_limit = limit or settings.memory_limit
        with self.connect() as conn:
            if exclude_session_id:
                rows = conn.execute(
                    """
                    SELECT session_id, user_message, assistant_message, mode_used, sources_used
                    FROM messages
                    WHERE session_id != ?
                    ORDER BY timestamp DESC, id DESC
                    LIMIT ?
                    """,
                    (exclude_session_id, row_limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT session_id, user_message, assistant_message, mode_used, sources_used
                    FROM messages
                    ORDER BY timestamp DESC, id DESC
                    LIMIT ?
                    """,
                    (row_limit,),
                ).fetchall()

        messages: list[dict[str, Any]] = []
        for row in reversed(rows):
            session_note = f"Prior session {row['session_id']}"
            messages.append({"role": "user", "content": f"[{session_note}] {row['user_message']}"})
            
            sources_list = []
            if row["sources_used"]:
                try:
                    sources_list = json.loads(row["sources_used"])
                except Exception:
                    sources_list = []
                    
            messages.append({
                "role": "assistant",
                "content": row["assistant_message"],
                "metadata": {
                    "mode_used": row["mode_used"] or "GENERAL",
                    "sources_used": sources_list,
                }
            })
        return messages

    def get_context_messages(self, session_id: str, limit: int | None = None) -> list[dict[str, Any]]:
        """Return recent prior-session memory plus recent current-session memory."""
        current_messages = self.get_recent_messages(session_id, limit)
        prior_messages = self.get_recent_messages_across_sessions(exclude_session_id=session_id, limit=limit)
        return prior_messages + current_messages

    def list_sessions(self) -> list[dict[str, str]]:
        with self.connect() as conn:
            rows = conn.execute(
                """
                SELECT session_id, MAX(timestamp) AS last_seen, COUNT(*) AS turns
                FROM messages
                GROUP BY session_id
                ORDER BY last_seen DESC
                """
            ).fetchall()
        return [
            {
                "session_id": row["session_id"],
                "last_seen": row["last_seen"] or datetime.utcnow().isoformat(),
                "turns": str(row["turns"]),
            }
            for row in rows
        ]

    def clear_session(self, session_id: str) -> None:
        with self.connect() as conn:
            conn.execute("DELETE FROM messages WHERE session_id = ?", (session_id,))

