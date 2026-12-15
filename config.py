"""All settings come from environment variables. The API key is never written in code or sent to the frontend."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

# Similarity scales differ per embedder, so the defaults depend on it: (repeat, related, fact).
# The 'hash' values were measured: near-identical repeats score 0.89-0.97, same-topic different questions
# 0.71-0.80, unrelated text below 0.12. 'onnx' values are semantic-model estimates and have not been tuned here.
_THRESHOLDS = {"hash": (0.85, 0.35, 0.35), "onnx": (0.80, 0.50, 0.40)}


@dataclass(frozen=True)
class Settings:
    api_key: str = ""  # LLM_API_KEY
    base_url: str = "https://api.groq.com/openai/v1"  # LLM_BASE_URL (OpenAI-compatible)
    model: str = "openai/gpt-oss-120b"  # LLM_MODEL
    temperature: float = 0.8
    reasoning_effort: str = ""  # LLM_REASONING_EFFORT: low/medium/high for reasoning models; empty = provider default
    db_path: Path = Path(__file__).parent / "her.db"  # HER_DB_PATH
    app_token: str = ""  # APP_TOKEN: when set, every endpoint requires the X-App-Token header
    persona_name: str = "HER"  # PERSONA_NAME
    embedder: str = "hash"  # EMBEDDER: 'hash' (pure numpy, Termux-safe) or 'onnx' (needs chromadb)
    repeat_threshold: float = 0.85  # minimum similarity to treat a question as repeated
    related_threshold: float = 0.35  # minimum similarity for related past statements
    fact_threshold: float = 0.35  # minimum similarity for a stored fact to count as relevant
    top_k: int = 4  # memory snippets per category
    recent_messages: int = 8  # latest messages sent verbatim to the LLM
    summary_every: int = 12  # summarize once this many messages pile up outside the recent window
    history_scan_limit: int = 5000  # shortcut: brute-force scan; switch to sqlite-vec/FAISS for much larger histories

    @classmethod
    def from_env(cls) -> "Settings":
        e = os.getenv
        d = cls()
        embedder = e("EMBEDDER", d.embedder)
        repeat, related, fact = _THRESHOLDS.get(embedder, _THRESHOLDS["hash"])
        return cls(
            api_key=e("LLM_API_KEY", ""),
            base_url=e("LLM_BASE_URL", d.base_url),
            model=e("LLM_MODEL", d.model),
            temperature=float(e("LLM_TEMPERATURE", d.temperature)),
            reasoning_effort=e("LLM_REASONING_EFFORT", ""),
            db_path=Path(e("HER_DB_PATH", str(d.db_path))),
            app_token=e("APP_TOKEN", ""),
            persona_name=e("PERSONA_NAME", d.persona_name),
            embedder=embedder,
            repeat_threshold=float(e("REPEAT_THRESHOLD", repeat)),
            related_threshold=float(e("RELATED_THRESHOLD", related)),
            fact_threshold=float(e("FACT_THRESHOLD", fact)),
        )
