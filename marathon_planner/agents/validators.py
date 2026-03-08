"""Agents 2 & 4 & 6: Philosophy Validator, Biomechanical Validator, Golden Thread Auditor."""

from __future__ import annotations

import json
import os
import time
from datetime import datetime

from langchain_google_genai import ChatGoogleGenerativeAI

from marathon_planner.schemas.state import (
    CandidateStrategy,
    GraphState,
    TrainingPlan,
    VolumeEnvelope,
)
from marathon_planner.tools.workload import check_acwr_safety, compute_acwr

_MODEL = os.getenv("GEMINI_MODEL", "gemini-3-flash-preview")


def _get_llm() -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(model=_MODEL, temperature=0.1)


# ---------------------------------------------------------------------------
# Agent 2: Philosophy Validator
# ---------------------------------------------------------------------------

_PHILOSOPHY_SYSTEM = """\
You are a training philosophy expert. Your job is to validate whether each
proposed strategy is appropriate for the given runner's risk profile and timeline.

Rules:
- If injury_risk_tolerance is "low", reject any strategy whose intensity_distribution
  has threshold + interval > 0.25 (too much intensity).
- If weeks_to_race < 12, reject the "Aerobic Monster" (insufficient time for high volume build).
- If the runner is over 50, reduce peak_weekly_miles by at least 10% for all strategies.
- A strategy with peak_weekly_miles > weekly_max_total_hours * 8 is unrealistic (assume ~8 min/mile).

For each strategy, return a JSON array of objects with keys:
  name, approved (bool), critique (string, empty if approved)
Only return valid JSON, no markdown fences.
"""


def philosophy_validator(state: GraphState) -> GraphState:
    """Filter strategies based on risk profile and timeline compatibility."""
    cfg = state.config
    strategies = state.candidate_strategies

    # Rule-based pre-filter (fast, no LLM needed)
    rule_results: dict[str, tuple[bool, str]] = {}
    max_miles = cfg.weekly_max_total_hours * 8.0  # approx

    for s in strategies:
        reject_reason = ""
        intensity_total = s.intensity_distribution.get("threshold", 0) + s.intensity_distribution.get("interval", 0)

        if cfg.injury_risk_tolerance == "low" and intensity_total > 0.25:
            reject_reason = f"Too much intensity ({intensity_total:.0%}) for low injury risk tolerance."
        elif cfg.weeks_to_race < 12 and s.name == "Aerobic Monster":
            reject_reason = f"Only {cfg.weeks_to_race} weeks — insufficient time for high-volume build."
        elif s.peak_weekly_miles > max_miles:
            reject_reason = f"Peak {s.peak_weekly_miles} miles exceeds hour-budget ceiling of {max_miles:.0f} miles."

        rule_results[s.name] = (reject_reason == "", reject_reason)

    # LLM secondary check for nuanced cases
    user_msg = (
        f"Runner: age={cfg.age}, vdot={cfg.vdot}, injury_risk={cfg.injury_risk_tolerance}, "
        f"weeks_to_race={cfg.weeks_to_race}, max_hours={cfg.weekly_max_total_hours}\n\n"
        f"Strategies:\n{json.dumps([s.model_dump() for s in strategies], indent=2)}\n\n"
        f"Validate each strategy. Return JSON array with name, approved, critique."
    )

    extra = ""
    if state.agent_documents:
        extra = state.agent_documents.build_context_block("philosophy_validator")

    llm = _get_llm()
    print(f"  [{datetime.now().strftime('%H:%M:%S')}] LLM call: philosophy_validator (model={_MODEL})", flush=True)
    t0 = time.monotonic()
    response = llm.invoke([
        {"role": "system", "content": _PHILOSOPHY_SYSTEM + extra},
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

    llm_results = {item["name"]: item for item in json.loads(raw)}

    validated: list[CandidateStrategy] = []
    for s in strategies:
        rule_ok, rule_critique = rule_results.get(s.name, (True, ""))
        llm_item = llm_results.get(s.name, {"approved": True, "critique": ""})

        # Strategy passes only if BOTH rule and LLM approve
        approved = rule_ok and llm_item.get("approved", True)
        critique = rule_critique or llm_item.get("critique", "")
        validated.append(s.model_copy(update={"approved": approved, "critique": critique}))

    return state.model_copy(update={"validated_strategies": validated})


# ---------------------------------------------------------------------------
# Agent 4: Biomechanical Validator
# ---------------------------------------------------------------------------

def biomechanical_validator(state: GraphState) -> GraphState:
    """Check ACWR of each volume envelope against injury risk tolerance."""
    cfg = state.config
    approved: list[VolumeEnvelope] = []

    for envelope in state.volume_envelopes:
        acwr = compute_acwr(envelope.weekly_miles)
        envelope = envelope.model_copy(update={"acwr_values": acwr})

        passed, critique = check_acwr_safety(acwr, cfg.injury_risk_tolerance)
        envelope = envelope.model_copy(
            update={"passed_biomechanical_check": passed, "critique": critique}
        )
        approved.append(envelope)

    return state.model_copy(update={"approved_envelopes": approved})


# ---------------------------------------------------------------------------
# Agent 6: Golden Thread Validator (Final Auditor)
# ---------------------------------------------------------------------------

_AUDIT_SYSTEM = """\
You are a final quality auditor for marathon training plans. Check the plan against these criteria:
1. Does peak mileage match the approved envelope's peak?
2. Are there at least 2 easy days between any two hard days (Threshold/Interval)?
3. Is the Long Run placed on the preferred day?
4. Is the taper at the right duration for the race type?
5. Do paces in the plan match the runner's VDOT-derived training paces?

Return JSON: { "audit_passed": bool, "audit_notes": "..." }
Only return valid JSON, no markdown fences.
"""


def golden_thread_validator(state: GraphState) -> GraphState:
    """Final QA audit of the training plan."""
    cfg = state.config
    plan = state.training_plan

    if plan is None:
        return state.model_copy(
            update={"error_messages": state.error_messages + ["No training plan to audit."]}
        )

    from marathon_planner.tools.vdot import training_paces
    paces = training_paces(cfg.vdot)

    user_msg = (
        f"Runner config: vdot={cfg.vdot}, preferred_long_run_day={cfg.preferred_long_run_day}, "
        f"target_race_type={cfg.target_race_type}, max_hours={cfg.weekly_max_total_hours}\n"
        f"VDOT paces: {json.dumps(paces)}\n\n"
        f"Training plan ({len(plan.workouts)} workouts):\n"
        f"{json.dumps([w.model_dump() for w in plan.workouts[:14]], indent=2)}\n"
        f"... (showing first 14 days)\n\n"
        f"Audit the plan against all criteria."
    )

    extra = ""
    if state.agent_documents:
        extra = state.agent_documents.build_context_block("golden_thread_validator")

    llm = _get_llm()
    print(f"  [{datetime.now().strftime('%H:%M:%S')}] LLM call: golden_thread_validator (model={_MODEL})", flush=True)
    t0 = time.monotonic()
    response = llm.invoke([
        {"role": "system", "content": _AUDIT_SYSTEM + extra},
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

    result = json.loads(raw)
    audited_plan = plan.model_copy(
        update={
            "audit_passed": result.get("audit_passed", False),
            "audit_notes": result.get("audit_notes", ""),
        }
    )

    return state.model_copy(update={"final_plan": audited_plan})
