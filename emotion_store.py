"""SQLite persistence for emotional state and its change history."""
from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path

from database import init_db, parse_ts, session
from emotion import EMOTIONS, SPECS, Appraisal, EmotionState, clamp, finite_or

log = logging.getLogger("her.emotion")


class EmotionStore:
    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        init_db(self.db_path)

    def load(self, user_id: str) -> EmotionState | None:
        """The saved state, or None when there is none or it is unreadable (the caller then starts from baseline)."""
        with session(self.db_path) as c:
            row = c.execute(
                "SELECT emotions, updated_at, last_interaction_at FROM emotion_state WHERE user_id=?", (user_id,)
            ).fetchone()
        if row is None:
            return None
        try:
            raw = json.loads(row["emotions"])
            values = {e: clamp(finite_or(raw.get(e), SPECS[e].baseline)) for e in EMOTIONS}  # unknown keys dropped
            last = parse_ts(row["last_interaction_at"]) if row["last_interaction_at"] else None
            return EmotionState(values, parse_ts(row["updated_at"]), last)
        except (ValueError, TypeError, AttributeError):
            log.warning("Unreadable emotion state for a user; falling back to baseline")
            return None

    def save(self, user_id: str, state: EmotionState) -> None:
        with session(self.db_path) as c:
            c.execute(
                "INSERT INTO emotion_state (user_id, emotions, updated_at, last_interaction_at) VALUES (?,?,?,?) "
                "ON CONFLICT(user_id) DO UPDATE SET emotions=excluded.emotions, updated_at=excluded.updated_at, "
                "last_interaction_at=excluded.last_interaction_at",
                (
                    user_id,
                    json.dumps(state.values),
                    state.updated_at.isoformat(),
                    state.last_interaction_at.isoformat() if state.last_interaction_at else None,
                ),
            )

    def log_change(
        self, user_id: str, *, at: datetime, user_message_id: int | None, elapsed_hours: float,
        appraisal: Appraisal, before: EmotionState | None, after: EmotionState,
    ) -> None:
        with session(self.db_path) as c:
            c.execute(
                "INSERT INTO emotion_log (user_id, created_at, user_message_id, elapsed_hours, tone, distress, "
                "appraisal_ok, deltas, before_values, after_values) VALUES (?,?,?,?,?,?,?,?,?,?)",
                (
                    user_id, at.isoformat(), user_message_id, elapsed_hours, appraisal.tone, int(appraisal.user_distress),
                    int(appraisal.ok), json.dumps(appraisal.deltas),
                    json.dumps(before.values) if before else None, json.dumps(after.values),
                ),
            )

    def history(self, user_id: str, limit: int = 20) -> list[dict]:
        """Change history, newest first."""
        with session(self.db_path) as c:
            rows = c.execute(
                "SELECT * FROM emotion_log WHERE user_id=? ORDER BY id DESC LIMIT ?", (user_id, limit)
            ).fetchall()
        return [
            {
                "at": r["created_at"], "user_message_id": r["user_message_id"], "elapsed_hours": round(r["elapsed_hours"], 3),
                "tone": r["tone"], "user_distress": bool(r["distress"]), "appraisal_ok": bool(r["appraisal_ok"]),
                "deltas": json.loads(r["deltas"]),
                "before": json.loads(r["before_values"]) if r["before_values"] else None,
                "after": json.loads(r["after_values"]),
            }
            for r in rows
        ]

    def forget(self, user_id: str) -> None:
        with session(self.db_path) as c:
            c.execute("DELETE FROM emotion_state WHERE user_id=?", (user_id,))
            c.execute("DELETE FROM emotion_log WHERE user_id=?", (user_id,))
