"""Agent 3: Envelope Architect — LLM-based weekly volume planner."""

from __future__ import annotations

import json
import os
import time
from datetime import datetime

from langchain_google_genai import ChatGoogleGenerativeAI

from marathon_planner.schemas.state import GraphState, VolumeEnvelope
from marathon_planner.tools.workload import enforce_weekly_increase_limit


_MODEL = os.getenv("GEMINI_MODEL", "gemini-3-flash-preview")


def _get_llm() -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(model=_MODEL, temperature=0.2)


_SYSTEM_PROMPT = """\
You are an expert marathon training volume planner.
Given a set of approved training strategies and a runner's profile, generate a
week-by-week mileage envelope for each strategy.

Principles to follow:
1. Build phase: increase volume by no more than 10% per week.
2. Cutback weeks: every 4th week should be a recovery week at ~80% of the prior week.
3. Taper: reduce volume for the final taper_weeks of the plan (85% → 70% → 55% of peak).
4. Recovery start: if the runner recently completed a race or needs initial recovery,
   begin the first 2–4 weeks at 25–35% of peak before building. Do NOT jump straight
   to 50% of peak if the context indicates post-race recovery is needed.
5. Peak week: one week at full peak_weekly_miles before the taper begins.
6. Strength hours: inversely proportional to run volume. Use ~1.5h/week at low mileage,
   tapering to ~0.5h at peak mileage.
7. The total number of weeks in weekly_miles must equal weeks_to_race exactly.

Return a JSON array of objects — one per strategy — with these exact keys:
  strategy_name (string), weekly_miles (array of floats), weekly_strength_hours (array of floats)

Both arrays must have exactly weeks_to_race elements.
Only return valid JSON, no markdown fences.
"""


def envelope_architect(state: GraphState) -> GraphState:
    """Use an LLM to generate week-by-week volume envelopes for each approved strategy."""
    cfg = state.config
    approved = [s for s in state.validated_strategies if s.approved]

    extra = ""
    if state.agent_documents:
        extra = state.agent_documents.build_context_block("envelope_architect")

    strategies_json = json.dumps(
        [
            {
                "name": s.name,
                "description": s.description,
                "peak_weekly_miles": s.peak_weekly_miles,
                "taper_weeks": s.taper_weeks,
                "intensity_distribution": s.intensity_distribution,
            }
            for s in approved
        ],
        indent=2,
    )

    user_msg = (
        f"Runner profile:\n"
        f"- Age: {cfg.age}, VDOT: {cfg.vdot}\n"
        f"- Injury risk tolerance: {cfg.injury_risk_tolerance}\n"
        f"- Weeks to race: {cfg.weeks_to_race}\n"
        f"- Max weekly hours: {cfg.weekly_max_total_hours}\n\n"
        f"Approved strategies:\n{strategies_json}\n\n"
        f"Generate a volume envelope for each strategy. "
        f"Each weekly_miles array must have exactly {cfg.weeks_to_race} values."
    )

    llm = _get_llm()
    print(f"  [{datetime.now().strftime('%H:%M:%S')}] LLM call: envelope_architect (model={_MODEL})", flush=True)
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
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        if raw.startswith("json"):
            raw = raw[4:]
    raw = raw.strip()

    data = json.loads(raw)

    peak_by_name = {s.name: s.peak_weekly_miles for s in approved}
    envelopes = []
    for item in data:
        peak = peak_by_name.get(item["strategy_name"])
        miles = enforce_weekly_increase_limit(item["weekly_miles"], peak_weekly_miles=peak)
        envelopes.append(VolumeEnvelope(**{**item, "weekly_miles": miles}))

    return state.model_copy(update={"volume_envelopes": envelopes})
