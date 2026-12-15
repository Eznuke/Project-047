"""FastAPI entry point. Run: uvicorn main:app --env-file .env"""
from __future__ import annotations

import logging
import secrets
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Path, Query, Request
from pydantic import BaseModel, Field

from ai_engine import AIEngine, LLMClient, LLMError
from config import Settings
from context_retriever import ContextRetriever
from memory_manager import MemoryManager

logging.basicConfig(level=logging.INFO)

_ID_PATTERN = r"^[A-Za-z0-9_-]{1,64}$"
UserId = Field(default="default", pattern=_ID_PATTERN)
PathUserId = Annotated[str, Path(pattern=_ID_PATTERN)]


class ChatIn(BaseModel):
    message: str = Field(min_length=1, max_length=2000)
    user_id: str = UserId


class ChatOut(BaseModel):
    reply: str
    repeated_question: bool
    remembered_facts: list[str]
    style: str
    mood: str  # simulated mood label, not a felt state
    emotions: dict[str, float]  # simulated values in [0, 1]


def build_engine(settings: Settings) -> AIEngine:
    memory = MemoryManager(settings)
    return AIEngine(memory, ContextRetriever(memory, settings), LLMClient(settings), settings)


def create_app(settings: Settings | None = None, engine: AIEngine | None = None) -> FastAPI:
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.engine = engine or build_engine(settings)  # created at startup; the database is created if missing
        yield

    app = FastAPI(title="Project HER", lifespan=lifespan)

    def require_token(x_app_token: str = Header(default="")) -> None:
        # when APP_TOKEN is set, every endpoint (including reading memory and emotions) needs the token
        if settings.app_token and not secrets.compare_digest(x_app_token, settings.app_token):
            raise HTTPException(401, "Missing or wrong token")

    def get_engine(request: Request) -> AIEngine:
        return request.app.state.engine

    @app.get("/health")
    def health() -> dict:
        return {"ok": True}

    @app.post("/chat", response_model=ChatOut, dependencies=[Depends(require_token)])
    def chat(body: ChatIn, tasks: BackgroundTasks, eng: AIEngine = Depends(get_engine)) -> ChatOut:
        try:
            r = eng.chat(body.user_id, body.message)
        except LLMError as exc:
            raise HTTPException(exc.status, str(exc)) from exc
        # facts, topics and summaries are processed after the reply is sent, so they add no waiting time
        tasks.add_task(eng.learn, body.user_id, r.user_message_id, body.message)
        tasks.add_task(eng.summarize_if_needed, body.user_id)
        return ChatOut(reply=r.reply, repeated_question=r.repeated_question, remembered_facts=r.remembered_facts,
                       style=r.style, mood=r.mood, emotions=r.emotions)

    @app.get("/state/{user_id}", dependencies=[Depends(require_token)])
    def state(user_id: PathUserId, eng: AIEngine = Depends(get_engine)) -> dict:
        return eng.current_state(user_id)

    @app.get("/state/{user_id}/history", dependencies=[Depends(require_token)])
    def state_history(user_id: PathUserId, limit: int = Query(20, ge=1, le=200),
                      eng: AIEngine = Depends(get_engine)) -> dict:
        return {"simulated": True, "history": eng.emotions.history(user_id, limit)}

    @app.get("/memory/{user_id}", dependencies=[Depends(require_token)])
    def memory_overview(user_id: PathUserId, eng: AIEngine = Depends(get_engine)) -> dict:
        m = eng.memory
        s = m.latest_summary(user_id)
        return {
            "messages": m.message_count(user_id),
            "facts": {f.key: f.value for f in m.list_facts(user_id)},
            "topics": [{"topic": t, "mentions": n} for t, n in m.top_topics(user_id, min_mentions=1)],
            "summary": s.content if s else None,
        }

    @app.delete("/memory/{user_id}", dependencies=[Depends(require_token)])
    def forget(user_id: PathUserId, eng: AIEngine = Depends(get_engine)) -> dict:
        eng.forget(user_id)
        return {"forgotten": user_id}

    return app


app = create_app()
