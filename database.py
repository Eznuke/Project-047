"""SQLite layer: schema and connections. One short-lived connection per operation, so it is safe across FastAPI threads."""
from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

SCHEMA = """
CREATE TABLE IF NOT EXISTS messages (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id     TEXT NOT NULL,
    role        TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
    content     TEXT NOT NULL,
    is_question INTEGER NOT NULL DEFAULT 0,
    reply_to    INTEGER REFERENCES messages(id) ON DELETE SET NULL,  -- an answer points to its question
    embedding   BLOB,                                                -- NULL when embedding failed
    created_at  TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);
CREATE INDEX IF NOT EXISTS idx_messages_user ON messages (user_id, id);

CREATE TABLE IF NOT EXISTS facts (
    user_id           TEXT NOT NULL,
    key               TEXT NOT NULL,
    value             TEXT NOT NULL,
    embedding         BLOB,
    source_message_id INTEGER,
    updated_at        TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    PRIMARY KEY (user_id, key)
);

CREATE TABLE IF NOT EXISTS topics (
    user_id   TEXT NOT NULL,
    topic     TEXT NOT NULL,
    mentions  INTEGER NOT NULL DEFAULT 1,
    last_seen TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now')),
    PRIMARY KEY (user_id, topic)
);

CREATE TABLE IF NOT EXISTS summaries (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id         TEXT NOT NULL,
    content         TEXT NOT NULL,
    upto_message_id INTEGER NOT NULL,  -- every message up to this id is covered by the summary
    created_at      TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ', 'now'))
);
CREATE INDEX IF NOT EXISTS idx_summaries_user ON summaries (user_id, id);

CREATE TABLE IF NOT EXISTS emotion_state (
    user_id             TEXT PRIMARY KEY,
    emotions            TEXT NOT NULL,   -- JSON object: emotion name -> value in [0, 1]
    updated_at          TEXT NOT NULL,   -- when the values were last brought up to date
    last_interaction_at TEXT             -- last time the user wrote; NULL before the first message
);

CREATE TABLE IF NOT EXISTS emotion_log (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id         TEXT NOT NULL,
    created_at      TEXT NOT NULL,
    user_message_id INTEGER,
    elapsed_hours   REAL NOT NULL,       -- time since the previous update (what decay acted on)
    tone            TEXT NOT NULL,
    distress        INTEGER NOT NULL,
    appraisal_ok    INTEGER NOT NULL,    -- 0 when the LLM appraisal failed and the turn was treated as neutral
    deltas          TEXT NOT NULL,       -- JSON: validated appraisal deltas
    before_values   TEXT,                -- JSON; NULL on the very first turn
    after_values    TEXT NOT NULL        -- JSON: stored state after the turn
);
CREATE INDEX IF NOT EXISTS idx_emotion_log_user ON emotion_log (user_id, id);
"""


def parse_ts(value: str) -> datetime:
    """ISO timestamp -> timezone-aware datetime; a naive value is taken as UTC."""
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


@contextmanager
def session(db_path: Path) -> Iterator[sqlite3.Connection]:
    """Open a connection; commit on success, roll back on error."""
    conn = sqlite3.connect(db_path, timeout=10)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path) -> None:
    """Create the file and tables if missing (safe to call on every start)."""
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    with session(db_path) as conn:
        conn.execute("PRAGMA journal_mode = WAL")  # readers and writers do not block each other
        conn.executescript(SCHEMA)
