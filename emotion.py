"""Emotion engine: pure logic, no I/O.

It models a *simulated* emotional state: six values in [0, 1] that decay toward a baseline over time, move by bounded
amounts when a message is appraised, and are translated into behaviour directives for the prompt. Nothing here is,
or claims to be, a felt experience.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field, replace
from datetime import datetime

EMOTIONS = ("happiness", "sadness", "affection", "curiosity", "loneliness", "excitement")


@dataclass(frozen=True)
class EmotionSpec:
    baseline: float  # resting value the emotion decays toward
    half_life_hours: float  # time for the distance to the baseline to halve
    sensitivity: float = 1.0  # scales how strongly appraisals move it


SPECS: dict[str, EmotionSpec] = {
    "happiness": EmotionSpec(0.50, 6.0),
    "sadness": EmotionSpec(0.10, 8.0),
    "affection": EmotionSpec(0.40, 48.0, 0.6),  # slow to build, slow to fade
    "curiosity": EmotionSpec(0.50, 3.0),
    "loneliness": EmotionSpec(0.15, 12.0),
    "excitement": EmotionSpec(0.20, 1.5, 1.2),  # flares up and fades fast
}

MAX_DELTA = 0.25  # largest change one message can cause (at appraisal magnitude 1.0, sensitivity 1.0)
ABSENCE_MAX = 0.50  # how far a long absence can push loneliness above its baseline
ABSENCE_FULL_HOURS = 72.0  # absence length at which that push reaches ABSENCE_MAX
INTERACTION_RELIEF = 0.6  # loneliness is multiplied by this whenever the user writes
MOOD_MARGIN = 0.12  # deviation from baseline needed before a mood label other than "neutral"

MOODS = {
    "happiness": "happy", "sadness": "sad", "affection": "affectionate",
    "curiosity": "curious", "loneliness": "lonely", "excitement": "excited",
}


def clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def finite_or(x: object, default: float) -> float:
    """Number as float, or `default` for anything non-numeric, NaN, or infinite."""
    if isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x):
        return default
    return float(x)


@dataclass(frozen=True)
class EmotionState:
    values: dict[str, float]
    updated_at: datetime  # when `values` were last brought up to date
    last_interaction_at: datetime | None = None  # last time the user wrote; drives the absence effect on loneliness

    @classmethod
    def initial(cls, now: datetime, specs: dict[str, EmotionSpec] = SPECS) -> "EmotionState":
        return cls({e: specs[e].baseline for e in EMOTIONS}, now, None)


@dataclass(frozen=True)
class Appraisal:
    deltas: dict[str, float] = field(default_factory=dict)  # per emotion, -1..1
    tone: str = "neutral"
    user_distress: bool = False
    ok: bool = True  # False when the LLM answer was missing or invalid (everything else is then neutral)

    @classmethod
    def failed(cls) -> "Appraisal":
        return cls(ok=False)


def absence_hours(state: EmotionState, now: datetime) -> float | None:
    if state.last_interaction_at is None:
        return None
    return max(0.0, (now - state.last_interaction_at).total_seconds() / 3600)


def decay(state: EmotionState, now: datetime, specs: dict[str, EmotionSpec] = SPECS) -> EmotionState:
    """Move every emotion toward its target; loneliness's target rises with time since the user last wrote."""
    hours = max(0.0, (now - state.updated_at).total_seconds() / 3600)  # clock going backwards = no change
    gap = absence_hours(state, now)
    values = {}
    for e in EMOTIONS:
        spec = specs[e]
        target = spec.baseline
        if e == "loneliness" and gap is not None:
            # shortcut: the target is evaluated at `now` for the whole interval; fine for hours-long gaps
            target = clamp(target + min(ABSENCE_MAX, ABSENCE_MAX * gap / ABSENCE_FULL_HOURS))
        current = state.values.get(e, spec.baseline)
        values[e] = clamp(target + (current - target) * 0.5 ** (hours / spec.half_life_hours))
    return replace(state, values=values, updated_at=max(now, state.updated_at))


def apply_appraisal(
    state: EmotionState, appraisal: Appraisal, specs: dict[str, EmotionSpec] = SPECS, max_delta: float = MAX_DELTA
) -> EmotionState:
    """Add the appraisal's deltas, each bounded by max_delta and scaled by the emotion's sensitivity."""
    values = dict(state.values)
    for e, d in appraisal.deltas.items():
        if e in specs:
            values[e] = clamp(values[e] + clamp(d, -1.0, 1.0) * max_delta * specs[e].sensitivity)
    return replace(state, values=values)


def register_interaction(state: EmotionState, now: datetime) -> EmotionState:
    """The user is present: loneliness drops quickly and the absence clock restarts."""
    values = dict(state.values)
    values["loneliness"] = clamp(values["loneliness"] * INTERACTION_RELIEF)
    return replace(state, values=values, updated_at=now, last_interaction_at=now)


def process_turn(
    previous: EmotionState | None, appraisal: Appraisal, now: datetime, specs: dict[str, EmotionSpec] = SPECS
) -> tuple[EmotionState, EmotionState]:
    """Returns (felt, stored). `felt` colours this reply, so a long absence can still show as loneliness when
    the user returns; `stored` is what is saved, with the relief of the user being present applied."""
    base = previous or EmotionState.initial(now, specs)
    felt = apply_appraisal(decay(base, now, specs), appraisal, specs)
    return felt, register_interaction(felt, now)


def mood_label(state: EmotionState, specs: dict[str, EmotionSpec] = SPECS) -> str:
    dev = {e: state.values[e] - specs[e].baseline for e in EMOTIONS}
    top = max(EMOTIONS, key=lambda e: dev[e])
    if dev[top] >= MOOD_MARGIN:
        return MOODS[top]
    if dev["happiness"] <= -2 * MOOD_MARGIN:
        return "down"
    return "neutral"


def directives(state: EmotionState, user_distress: bool = False) -> list[str]:
    """Plain-language behaviour instructions derived from the numbers."""
    v = state.values
    out: list[str] = []
    if user_distress:
        out.append("The user seems to be struggling. Be gentle and attentive. No teasing, no jokes. Listen first.")
    # upbeat and excited directives are skipped when the user is struggling: cheerful energy would be tone-deaf
    if v["happiness"] >= 0.70 and not user_distress:
        out.append("You are upbeat: warm, light tone.")
    if v["sadness"] >= 0.45:
        out.append("You feel a bit down: quieter and softer, fewer jokes. Never blame the user for it.")
    if v["affection"] >= 0.65:
        out.append("You feel fond of the user: show it through small warm gestures, not big declarations.")
    if v["curiosity"] >= 0.70:
        out.append("You are curious: ask one specific follow-up question.")
    if v["loneliness"] >= 0.35:
        out.append("It has been a while since you last talked. You may say, in at most one light sentence, that you "
                   "missed chatting. Never blame, guilt, or pressure the user.")
    if v["excitement"] >= 0.60 and not user_distress:
        out.append("You are excited: more energy, shorter punchy sentences.")
    return out or ["Your mood is calm and even. Reply naturally."]


def describe(state: EmotionState, user_distress: bool = False) -> str:
    """The prompt block for the response generator."""
    numbers = ", ".join(f"{e} {state.values[e]:.2f}" for e in EMOTIONS)
    lines = "\n".join(f"- {d}" for d in directives(state, user_distress))
    return (
        "# Simulated emotional state (internal numbers from 0 to 1; a simulation, not felt experience)\n"
        f"{numbers}\nMood: {mood_label(state)}\n"
        "Let this colour your reply subtly. Never recite the numbers.\n"
        f"{lines}"
    )


def parse_appraisal(raw: str) -> Appraisal:
    """Validate the LLM's JSON. Anything unusable gives a neutral, `ok=False` appraisal instead of an exception."""
    match = re.search(r"\{.*\}", raw, re.S)  # the JSON may be wrapped in text or code fences
    if not match:
        return Appraisal.failed()
    try:
        data = json.loads(match.group())
    except ValueError:
        return Appraisal.failed()
    if not isinstance(data, dict) or not ({"deltas", "tone", "user_distress"} & data.keys()):
        return Appraisal.failed()
    deltas: dict[str, float] = {}
    raw_deltas = data.get("deltas")
    if isinstance(raw_deltas, dict):
        for key, value in raw_deltas.items():
            number = finite_or(value, math.nan)
            if key in EMOTIONS and not math.isnan(number):
                deltas[key] = clamp(number, -1.0, 1.0)
    tone = re.sub(r"[^a-z -]", "", str(data.get("tone", "")).lower()).strip()[:20] or "neutral"
    return Appraisal(deltas, tone, data.get("user_distress") is True, ok=True)
