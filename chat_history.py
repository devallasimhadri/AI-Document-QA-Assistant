
import sqlite3
import json
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "chat_history.db"


def get_connection():
    return sqlite3.connect(DB_PATH)


def init_db():
    with get_connection() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # Add sources column to existing databases if needed.
        columns = [
            row[1]
            for row in conn.execute(
                "PRAGMA table_info(messages)"
            ).fetchall()
        ]

        if "sources" not in columns:
            conn.execute("""
                ALTER TABLE messages
                ADD COLUMN sources TEXT NOT NULL DEFAULT '[]'
            """)


def save_message(session_id, role, content, sources=None):
    if role not in ("user", "assistant"):
        raise ValueError("Role must be user or assistant.")

    sources_json = json.dumps(sources or [])

    with get_connection() as conn:
        conn.execute(
            """
            INSERT INTO messages
            (session_id, role, content, sources)
            VALUES (?, ?, ?, ?)
            """,
            (session_id, role, content, sources_json)
        )


def get_chat_history(session_id):
    with get_connection() as conn:
        rows = conn.execute(
            """
            SELECT role, content, sources
            FROM messages
            WHERE session_id = ?
            ORDER BY id ASC
            """,
            (session_id,)
        ).fetchall()

    return [
        {
            "role": role,
            "content": content,
            "sources": json.loads(sources or "[]")
        }
        for role, content, sources in rows
    ]


def clear_chat_history(session_id):
    with get_connection() as conn:
        conn.execute(
            "DELETE FROM messages WHERE session_id = ?",
            (session_id,)
        )


init_db()
