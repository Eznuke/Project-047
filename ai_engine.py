"""Orchestration: retrieve context -> appraise emotion -> build prompt -> call the LLM -> persist memory and emotion.
Also fact extraction and summarisation, which run in the background after the reply."""
from __future__ import annotations

import json
import logging
import random
import re
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Callable

from appraiser import EmotionAppraiser
from config import Settings
from context_retriever import Context, ContextRetriever
from emotion import EMOTIONS, Appraisal, EmotionState, absence_hours, decay, describe, mood_label, process_turn
from emotion_store import EmotionStore
from llm_client import LLMClient, LLMError  # re-exported: other modules import them from here
from memory_manager import MemoryManager
from personality import build_system_prompt, choose_style

__all__ = ["AIEngine", "ChatResult", "LLMClient", "LLMError"]

log = logging.getLogger("her.engine")


@dataclass(frozen=True)
class ChatResult:
    reply: str
    user_message_id: int
    repeated_question: bool
    remembered_facts: list[str]
    style: str
    mood: str
    emotions: dict[str, float]  # the simulated state that coloured this reply


_EXTRACT_PROMPT = """Extract durable personal facts the USER explicitly stated about themselves in the message below.
Return JSON only: {{"facts": [{{"key": "snake_case_name", "value": "short value"}}], "topics": ["one or two word topic"]}}
Rules: only what the user clearly said (never guess or infer); skip questions, small talk and temporary states;
reuse an existing key if it is the same thing; empty lists if nothing qualifies.
Existing keys: {keys}

Message: {text}"""

_SUMMARY_PROMPT = """Update the running summary of a long conversation between a user and a companion.
Keep what matters for future chats: what the user shared, shared jokes, ongoing topics, unresolved things.
Use only what appears below, never add details. Max 150 words, plain prose, same language as the conversation.

Previous summary: {prev}

New messages:
{transcript}"""


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


class AIEngine:
    def __init__(
        self, memory: MemoryManager, retriever: ContextRetriever, llm: LLMClient, settings: Settings,
        rng: random.Random | None = None, emotions: EmotionStore | None = None,
        appraiser: EmotionAppraiser | None = None, clock: Callable[[], datetime] = _utc_now,
    ) -> None:
        self.memory, self.retriever, self.llm, self.s = memory, retriever, llm, settings
        self.rng = rng or random.Random()
        self.emotions = emotions or EmotionStore(settings.db_path)
        self._appraiser = appraiser
        self.clock = clock
        self._last_style: dict[str, str] = {}  # last style per user, for variety (process memory is enough)
        self._locks: dict[str, threading.Lock] = {}
        self._locks_guard = threading.Lock()

    @property
    def appraiser(self) -> EmotionAppraiser:
        # built lazily so tests can swap `engine.llm` and the appraiser follows
        return self._appraiser or EmotionAppraiser(self.llm)

    def _lock(self, user_id: str) -> threading.Lock:
        with self._locks_guard:
            return self._locks.setdefault(user_id, threading.Lock())

    def chat(self, user_id: str, message: str) -> ChatResult:
        # One turn at a time per user: emotion state is read-modify-write, so two parallel turns would lose an update.
        with self._lock(user_id):
            return self._chat(user_id, message)

    def _chat(self, user_id: str, message: str) -> ChatResult:
        try:
            ctx = self.retriever.retrieve(user_id, message)
        except Exception:  # broken/missing memory must not stop the conversation
            log.exception("Retrieval failed; continuing without memory")
            ctx = Context(query=message)

        now = self.clock()
        try:
            previous = self.emotions.load(user_id)
        except Exception:
            log.exception("Could not load emotion state; starting from baseline")
            previous = None

        appraisal = self.appraiser.appraise(message, ctx.recent)
        felt, stored = process_turn(previous, appraisal, now)

        style = choose_style(ctx, self._last_style.get(user_id), self.rng, distress=appraisal.user_distress)
        system = build_system_prompt(
            self.s.persona_name, self.retriever.render(ctx), style, describe(felt, appraisal.user_distress)
        )
        messages = [{"role": "system", "content": system}]
        messages += [{"role": m.role, "content": m.content} for m in ctx.recent]
        messages.append({"role": "user", "content": message})

        reply = self.llm.complete(messages)  # on failure the error propagates and this turn is NOT persisted

        uid = self.memory.add_message(user_id, "user", message)
        self.memory.add_message(user_id, "assistant", reply, reply_to=uid)
        self._last_style[user_id] = style
        self._persist_emotion(user_id, uid, previous, stored, appraisal, now)
        return ChatResult(
            reply, uid, ctx.repeat is not None, [f.key for f in ctx.facts], style,
            mood_label(felt), {e: round(felt.values[e], 3) for e in EMOTIONS},
        )

    def _persist_emotion(self, user_id: str, message_id: int, previous: EmotionState | None, stored: EmotionState,
                         appraisal: Appraisal, now: datetime) -> None:
        """The reply is already saved, so a failure here is logged, not raised."""
        try:
            elapsed = max(0.0, (now - previous.updated_at).total_seconds() / 3600) if previous else 0.0
            self.emotions.save(user_id, stored)
            self.emotions.log_change(user_id, at=now, user_message_id=message_id, elapsed_hours=elapsed,
                                     appraisal=appraisal, before=previous, after=stored)
        except Exception:
            log.exception("Could not persist emotion state")

    def current_state(self, user_id: str) -> dict:
        """The state as of now (decayed to the present, not persisted). Never invents a history for unknown users."""
        now = self.clock()
        saved = self.emotions.load(user_id)
        state = decay(saved, now) if saved else EmotionState.initial(now)
        gap = absence_hours(state, now) if saved else None
        return {
            "simulated": True,
            "note": "These numbers are a simulation that shapes the companion's tone. They are not felt experience.",
            "mood": mood_label(state),
            "emotions": {e: round(state.values[e], 3) for e in EMOTIONS},
            "updated_at": saved.updated_at.isoformat() if saved else None,
            "last_interaction_at": saved.last_interaction_at.isoformat() if saved and saved.last_interaction_at else None,
            "hours_since_last_message": round(gap, 2) if gap is not None else None,
        }

    def forget(self, user_id: str) -> None:
        self.memory.forget(user_id)
        self.emotions.forget(user_id)
        self._last_style.pop(user_id, None)

    # ---- background work after the reply has been sent ---------------------
    def learn(self, user_id: str, message_id: int, text: str) -> None:
        """Extract facts and topics from what the user said. Fails silently: this is an extra."""
        if len(text) < 12:
            return
        try:
            keys = ", ".join(f.key for f in self.memory.list_facts(user_id)) or "(none)"
            raw = self.llm.complete([{"role": "user", "content": _EXTRACT_PROMPT.format(keys=keys, text=text)}],
                                    temperature=0, json_mode=True)
            data = json.loads(re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.M).strip())
            for f in data.get("facts", [])[:5]:
                key = re.sub(r"[^a-z0-9_]+", "_", str(f.get("key", "")).lower()).strip("_")[:40]
                value = str(f.get("value", "")).strip()[:200]
                if key and value:
                    self.memory.upsert_fact(user_id, key, value, message_id)
            self.memory.bump_topics(user_id, [str(t) for t in data.get("topics", [])[:3]])
        except Exception:
            log.warning("Fact extraction skipped", exc_info=True)

    def summarize_if_needed(self, user_id: str) -> None:
        """Summarise old messages (outside the recent window) so the context stays small."""
        try:
            pending = self.memory.unsummarized(user_id)
            to_sum = pending[: -self.s.recent_messages] if self.s.recent_messages else pending
            if len(to_sum) < self.s.summary_every:
                return
            prev = self.memory.latest_summary(user_id)
            transcript = "\n".join(f"{m.role}: {m.content}" for m in to_sum)
            text = self.llm.complete(
                [{"role": "user", "content": _SUMMARY_PROMPT.format(prev=prev.content if prev else "(none)", transcript=transcript)}],
                temperature=0.2)
            self.memory.save_summary(user_id, text, to_sum[-1].id)
        except Exception:
            log.warning("Summary skipped", exc_info=True)
