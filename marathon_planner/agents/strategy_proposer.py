"""Agent 1: Strategy Proposer — generates three candidate training paths."""

from __future__ import annotations

import json
import os
import time
from datetime import datetime

from langchain_google_genai import ChatGoogleGenerativeAI

from marathon_planner.schemas.state import CandidateStrategy, GraphState


_MODEL = os.getenv("GEMINI_MODEL", "gemini-3-flash-preview")


def _get_llm() -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(model=_MODEL, temperature=0.3)


_SYSTEM_PROMPT = """\
You are an expert marathon coach and exercise physiologist.
Given a runner's profile, propose exactly THREE distinct training strategies.
Each strategy must have a unique philosophy:
  1. "Aerobic Monster" - high volume (≥10% above baseline), low intensity (80/12/8 easy/threshold/interval)
  2. "Speed Specialist" - lower volume, higher intensity (70/18/12 easy/threshold/interval)
  3. "Balanced Approach" - standard Pfitzinger/Daniels periodization (80/12/8, moderate volume)

Return a JSON array of 3 objects with these exact keys:
  name, description, peak_weekly_miles, intensity_distribution (dict with easy/threshold/interval as floats summing to 1.0), taper_weeks

Use the runner's VDOT, injury_risk_tolerance, weeks_to_race, and weekly_max_total_hours to calibrate volumes.
Typical marathon training: 35–70 miles/week. Adjust for the runner's current fitness.
Only return valid JSON, no markdown fences.
"""


def strategy_proposer(state: GraphState) -> GraphState:
    """Generate three candidate training strategies."""
    cfg = state.config
    weeks = cfg.weeks_to_race

    user_msg = (
        f"Runner profile:\n"
        f"- Age: {cfg.age}, Gender: {cfg.gender}\n"
        f"- VDOT: {cfg.vdot}\n"
        f"- Injury risk tolerance: {cfg.injury_risk_tolerance}\n"
        f"- Target race: {cfg.target_race_type} on {cfg.race_date}\n"
        f"- Target finish time: {cfg.target_pace}\n"
        f"- Weeks available: {weeks}\n"
        f"- Max weekly hours: {cfg.weekly_max_total_hours}\n"
        f"- Latest results: {cfg.latest_results}\n\n"
        f"Propose three training strategies as JSON."
    )

    extra = ""
    if state.agent_documents:
        extra = state.agent_documents.build_context_block("strategy_proposer")

    llm = _get_llm()
    print(f"  [{datetime.now().strftime('%H:%M:%S')}] LLM call: strategy_proposer (model={_MODEL})", flush=True)
    t0 = time.monotonic()
    response = llm.invoke([
        {"role": "system", "content": _SYSTEM_PROMPT + extra},
        {"role": "user", "content": user_msg},
    ])
    print(f"  [{datetime.now().strftime('%H:%M:%S')}] LLM done in {time.monotonic() - t0:.1f}s", flush=True)

    content = response.content
    if isinstance(content, list):
        raw = "".join(b.get("text", "") if isinstance(b, dict) else str(b) for b in content)
    else:
        raw = content
    raw = raw.strip()
    # Strip markdown fences if present
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    raw = raw.strip()

    data = json.loads(raw)
    strategies = [CandidateStrategy(**item) for item in data]

    return state.model_copy(update={"candidate_strategies": strategies})
