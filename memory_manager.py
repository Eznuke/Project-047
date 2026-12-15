"""Persistent memory: messages, question/answer pairs, facts, recurring topics, summaries, plus semantic search."""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable

import numpy as np

from config import Settings
from database import init_db, parse_ts, session
from embedders import Embedder, make_embedder

log = logging.getLogger("her.memory")

_QUESTION_RE = re.compile(
    r"^\s*(apa|apakah|siapa|kapan|dimana|di mana|kenapa|mengapa|gimana|bagaimana|berapa|ingat|masih ingat|"
    r"what|who|when|where|why|how|which|do you|did you|can you|are you|is|does)\b",
    re.I,
)


def looks_like_question(text: str) -> bool:
    return "?" in text or bool(_QUESTION_RE.match(text))


def _unit(vec: Iterable[float]) -> np.ndarray:
    v = np.asarray(list(vec), dtype=np.float32)
    n = float(np.linalg.norm(v))
    return v / n if n else v  # already normalised: cosine = dot product


@dataclass(frozen=True)
class Message:
    id: int
    role: str
    content: str
    created_at: datetime


@dataclass(frozen=True)
class Hit:
    id: int
    content: str
    score: float
    created_at: datetime


@dataclass(frozen=True)
class Fact:
    key: str
    value: str
    updated_at: datetime
    score: float = 0.0


@dataclass(frozen=True)
class Summary:
    content: str
    upto_message_id: int


class MemoryManager:
    def __init__(self, settings: Settings, embedder: Embedder | None = None) -> None:
        self.settings = settings
        self.db_path = Path(settings.db_path)
        self.embedder = embedder or make_embedder(settings.embedder)
        init_db(self.db_path)

    # ---- embedding -------------------------------------------------------
    def embed_one(self, text: str) -> np.ndarray | None:
        """Embed one text; None on failure, so one model error cannot take chat down."""
        try:
            return _unit(self.embedder.embed([text])[0])
        except Exception:
            log.warning("Embedding failed; semantic search skipped", exc_info=True)
            return None

    def _rank(self, rows, vec: np.ndarray, min_score: float, k: int, exclude=frozenset()):
        """Cosine score for rows whose embedding has the same dimension, most similar first."""
        rows = [r for r in rows if r["embedding"] and len(r["embedding"]) == vec.size * 4 and r["id"] not in exclude]
        if not rows:
            return []
        scores = np.vstack([np.frombuffer(r["embedding"], dtype=np.float32) for r in rows]) @ vec
        order = np.argsort(-scores)
        return [(rows[i], float(scores[i])) for i in order[:k] if scores[i] >= min_score]

    # ---- messages --------------------------------------------------------
    def add_message(self, user_id: str, role: str, content: str, reply_to: int | None = None) -> int:
        """Store a message. Only user messages are embedded; answers are found through reply_to."""
        vec = self.embed_one(content) if role == "user" else None
        question = int(role == "user" and looks_like_question(content))
        with session(self.db_path) as c:
            cur = c.execute(
                "INSERT INTO messages (user_id, role, content, is_question, reply_to, embedding) VALUES (?,?,?,?,?,?)",
                (user_id, role, content, question, reply_to, vec.tobytes() if vec is not None else None),
            )
            return int(cur.lastrowid)

    def recent(self, user_id: str, limit: int) -> list[Message]:
        with session(self.db_path) as c:
            rows = c.execute(
                "SELECT id, role, content, created_at FROM messages WHERE user_id=? ORDER BY id DESC LIMIT ?",
                (user_id, limit),
            ).fetchall()
        return [Message(r["id"], r["role"], r["content"], parse_ts(r["created_at"])) for r in reversed(rows)]

    def similar_messages(self, user_id: str, vec: np.ndarray, *, questions: bool, min_score: float, k: int,
                         exclude: frozenset[int] = frozenset()) -> list[Hit]:
        with session(self.db_path) as c:
            rows = c.execute(
                "SELECT id, content, embedding, created_at FROM messages "
                "WHERE user_id=? AND role='user' AND is_question=? AND embedding IS NOT NULL ORDER BY id DESC LIMIT ?",
                (user_id, int(questions), self.settings.history_scan_limit),
            ).fetchall()
        return [Hit(r["id"], r["content"], s, parse_ts(r["created_at"])) for r, s in self._rank(rows, vec, min_score, k, exclude)]

    def answer_for(self, message_id: int) -> str | None:
        with session(self.db_path) as c:
            row = c.execute("SELECT content FROM messages WHERE reply_to=? LIMIT 1", (message_id,)).fetchone()
        return row["content"] if row else None

    def message_count(self, user_id: str) -> int:
        with session(self.db_path) as c:
            return c.execute("SELECT COUNT(*) FROM messages WHERE user_id=?", (user_id,)).fetchone()[0]

    # ---- durable facts about the user ------------------------------------
    def upsert_fact(self, user_id: str, key: str, value: str, source_message_id: int | None = None) -> None:
        vec = self.embed_one(f"{key.replace('_', ' ')}: {value}")
        with session(self.db_path) as c:
            c.execute(
                "INSERT INTO facts (user_id, key, value, embedding, source_message_id) VALUES (?,?,?,?,?) "
                "ON CONFLICT(user_id, key) DO UPDATE SET value=excluded.value, embedding=excluded.embedding, "
                "source_message_id=excluded.source_message_id, updated_at=strftime('%Y-%m-%dT%H:%M:%fZ','now')",
                (user_id, key, value, vec.tobytes() if vec is not None else None, source_message_id),
            )

    def list_facts(self, user_id: str) -> list[Fact]:
        with session(self.db_path) as c:
            rows = c.execute("SELECT key, value, updated_at FROM facts WHERE user_id=? ORDER BY key", (user_id,)).fetchall()
        return [Fact(r["key"], r["value"], parse_ts(r["updated_at"])) for r in rows]

    def search_facts(self, user_id: str, vec: np.ndarray, min_score: float, k: int) -> list[Fact]:
        with session(self.db_path) as c:
            rows = c.execute(
                "SELECT rowid AS id, key, value, embedding, updated_at FROM facts WHERE user_id=?", (user_id,)
            ).fetchall()
        return [Fact(r["key"], r["value"], parse_ts(r["updated_at"]), s) for r, s in self._rank(rows, vec, min_score, k)]

    # ---- recurring topics ------------------------------------------------
    def bump_topics(self, user_id: str, topics: Iterable[str]) -> None:
        with session(self.db_path) as c:
            for t in {t.strip().lower() for t in topics if t.strip()}:
                c.execute(
                    "INSERT INTO topics (user_id, topic) VALUES (?, ?) ON CONFLICT(user_id, topic) DO UPDATE SET "
                    "mentions=mentions+1, last_seen=strftime('%Y-%m-%dT%H:%M:%fZ','now')",
                    (user_id, t[:60]),
                )

    def top_topics(self, user_id: str, k: int = 5, min_mentions: int = 2) -> list[tuple[str, int]]:
        with session(self.db_path) as c:
            rows = c.execute(
                "SELECT topic, mentions FROM topics WHERE user_id=? AND mentions>=? ORDER BY mentions DESC, last_seen DESC LIMIT ?",
                (user_id, min_mentions, k),
            ).fetchall()
        return [(r["topic"], r["mentions"]) for r in rows]

    # ---- conversation summaries ------------------------------------------
    def latest_summary(self, user_id: str) -> Summary | None:
        with session(self.db_path) as c:
            r = c.execute(
                "SELECT content, upto_message_id FROM summaries WHERE user_id=? ORDER BY id DESC LIMIT 1", (user_id,)
            ).fetchone()
        return Summary(r["content"], r["upto_message_id"]) if r else None

    def unsummarized(self, user_id: str) -> list[Message]:
        s = self.latest_summary(user_id)
        with session(self.db_path) as c:
            rows = c.execute(
                "SELECT id, role, content, created_at FROM messages WHERE user_id=? AND id>? ORDER BY id",
                (user_id, s.upto_message_id if s else 0),
            ).fetchall()
        return [Message(r["id"], r["role"], r["content"], parse_ts(r["created_at"])) for r in rows]

    def save_summary(self, user_id: str, content: str, upto_message_id: int) -> None:
        with session(self.db_path) as c:
            c.execute("INSERT INTO summaries (user_id, content, upto_message_id) VALUES (?,?,?)",
                      (user_id, content, upto_message_id))

    # ---- delete ----------------------------------------------------------
    def forget(self, user_id: str) -> None:
        with session(self.db_path) as c:
            for table in ("messages", "facts", "topics", "summaries"):
                c.execute(f"DELETE FROM {table} WHERE user_id=?", (user_id,))
