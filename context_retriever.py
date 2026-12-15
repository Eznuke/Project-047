"""Builds the context before the LLM answers: recent messages, summary, similar questions, facts, topics."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone

from config import Settings
from memory_manager import Fact, Message, MemoryManager, looks_like_question

log = logging.getLogger("her.retriever")


def human_ago(when: datetime) -> str:
    secs = (datetime.now(timezone.utc) - when).total_seconds()
    if secs < 90:
        return "just now"
    if secs < 3600:
        return f"{int(secs // 60)} minutes ago"
    if secs < 86400:
        return f"{int(secs // 3600)} hours ago"
    if secs < 14 * 86400:
        return f"{int(secs // 86400)} days ago"
    return when.strftime("%d %b %Y")


@dataclass(frozen=True)
class RepeatInfo:
    question: str  # the most recent matching earlier question
    answer: str | None
    times: int  # how many times it was asked before
    last_asked: datetime
    score: float


@dataclass(frozen=True)
class PastQA:
    question: str
    answer: str | None
    score: float
    asked_at: datetime


@dataclass(frozen=True)
class PastStatement:
    content: str
    score: float
    said_at: datetime


@dataclass
class Context:
    query: str
    recent: list[Message] = field(default_factory=list)
    summary: str | None = None
    repeat: RepeatInfo | None = None
    similar_questions: list[PastQA] = field(default_factory=list)
    facts: list[Fact] = field(default_factory=list)
    related: list[PastStatement] = field(default_factory=list)
    topics: list[tuple[str, int]] = field(default_factory=list)

    @property
    def has_memory(self) -> bool:
        """True when something relevant from the past exists (not just the recent-message window)."""
        return bool(self.summary or self.repeat or self.similar_questions or self.facts or self.related or self.topics)


class ContextRetriever:
    def __init__(self, memory: MemoryManager, settings: Settings) -> None:
        self.memory, self.s = memory, settings

    def retrieve(self, user_id: str, text: str) -> Context:
        """Call BEFORE the new message is stored, so the message cannot match itself."""
        m, s = self.memory, self.s
        ctx = Context(query=text, recent=m.recent(user_id, s.recent_messages), summary=None)
        summary = m.latest_summary(user_id)
        ctx.summary = summary.content if summary else None
        ctx.topics = m.top_topics(user_id)

        vec = m.embed_one(text)
        if vec is None:  # embedding is down: still answer with recent messages + summary
            return ctx

        # 1) similar earlier questions -> repeat detection
        q_hits = m.similar_messages(user_id, vec, questions=True, min_score=s.related_threshold, k=20)
        strong = [h for h in q_hits if h.score >= s.repeat_threshold]
        if strong and looks_like_question(text):
            last = max(strong, key=lambda h: h.id)
            ctx.repeat = RepeatInfo(last.content, m.answer_for(last.id), len(strong), last.created_at, max(h.score for h in strong))
        ctx.similar_questions = [PastQA(h.content, m.answer_for(h.id), h.score, h.created_at) for h in q_hits[: s.top_k]]

        # 2) relevant personal facts
        ctx.facts = m.search_facts(user_id, vec, s.fact_threshold, s.top_k)

        # 3) things the user said before (not questions) that are not already in the recent window
        recent_ids = frozenset(x.id for x in ctx.recent)
        ctx.related = [
            PastStatement(h.content, h.score, h.created_at)
            for h in m.similar_messages(user_id, vec, questions=False, min_score=s.related_threshold, k=s.top_k, exclude=recent_ids)
        ]
        return ctx

    @staticmethod
    def render(ctx: Context) -> str:
        """Turn the context into prompt text. With no memory we say so firmly, so the LLM does not make things up."""
        if not ctx.has_memory:
            return "No relevant memory found for this message. Do NOT claim to remember anything about it."
        parts: list[str] = []
        if ctx.summary:
            parts.append(f"[Summary of earlier conversations]\n{ctx.summary}")
        if ctx.facts:
            parts.append("[Facts the user told you]\n" + "\n".join(
                f"- {f.key.replace('_', ' ')}: {f.value} (noted {human_ago(f.updated_at)})" for f in ctx.facts))
        if ctx.repeat:
            r = ctx.repeat
            parts.append(
                f"[Repeated question] The user has asked something very similar {r.times} time(s) before; "
                f"last time {human_ago(r.last_asked)}: \"{r.question}\""
                + (f" and you answered: \"{r.answer}\"" if r.answer else " (no stored answer)")
            )
        elif ctx.similar_questions:
            parts.append("[Loosely similar past questions]\n" + "\n".join(
                f"- \"{q.question}\" ({human_ago(q.asked_at)})" + (f" -> you said: \"{q.answer}\"" if q.answer else "")
                for q in ctx.similar_questions))
        if ctx.related:
            parts.append("[Related things the user said before]\n" + "\n".join(
                f"- \"{p.content}\" ({human_ago(p.said_at)})" for p in ctx.related))
        if ctx.topics:
            parts.append("[Recurring topics]\n" + ", ".join(f"{t} ({n}x)" for t, n in ctx.topics))
        return "\n\n".join(parts)
