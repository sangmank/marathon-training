"""Agent 5: Detailed Scheduler — converts the selected envelope into daily workouts."""

from __future__ import annotations

import json
import os
import time
from datetime import date, datetime, timedelta

from langchain_google_genai import ChatGoogleGenerativeAI

from marathon_planner.schemas.state import DailyWorkout, GraphState, TrainingPlan, VolumeEnvelope
from marathon_planner.tools.vdot import target_pace_per_mile, training_paces

_MODEL = os.getenv("GEMINI_MODEL", "gemini-3-flash-preview")


def _get_llm() -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(model=_MODEL, temperature=0.2)


def _select_best_envelope(envelopes: list[VolumeEnvelope]) -> VolumeEnvelope | None:
    """Pick the single best envelope: passed biomechanical check, highest average mileage."""
    candidates = [e for e in envelopes if e.passed_biomechanical_check]
    if not candidates:
        # Fallback: accept any envelope
        candidates = envelopes
    if not candidates:
        return None
    return max(candidates, key=lambda e: sum(e.weekly_miles) / max(len(e.weekly_miles), 1))


_SCHEDULER_SYSTEM = """\
You are an endurance training plan scheduler.
Given a weekly mileage target, training paces, and runner context, generate a 7-day workout schedule for ONE week.

Definitions:
- Hard days: Threshold, Interval, Tempo, Long Run
- Easy days: Easy run, Rest, Strength (anything that is NOT a Hard day)

═══════════════════════════════════════════════════
NON-NEGOTIABLE RULES — these can never be overridden:
═══════════════════════════════════════════════════
1. Place the Long Run on the preferred_long_run_day.
2. CRITICAL — hard-day spacing: between any two Hard days there must be EITHER
   (a) at least 2 Easy days, OR (b) at least 1 Rest day.
   Examples — ILLEGAL:
     Tue=Threshold, Wed=Easy, Thu=Interval   (1 Easy, no Rest — not enough)
   Examples — LEGAL:
     Tue=Threshold, Wed=Easy, Thu=Easy, Fri=Interval   (2 Easy days — OK)
     Tue=Threshold, Wed=Rest, Thu=Interval              (1 Rest day — OK)
3. If the previous week's tail is provided, apply rule 2 across the week boundary too.
   Example: if the previous week ended Sun=Long Run, Mon must be Easy or Rest before
   the next Hard day (which requires one more Easy day or a Rest day after it).
4. If the race_date falls within this week, that day must be workout_type "Rest" with 0 miles
   (the race itself is added separately after scheduling — do not invent a race workout).
   Also schedule no Hard days in the 2 days before race_date.
5. Honour the intensity_distribution: the fraction of hard sessions (Threshold/Interval/Tempo)
   vs easy sessions must approximately match the given percentages across the week.
6. In Taper weeks use only Easy runs and one moderate Long Run — no Threshold or Interval sessions.
   In Cutback/Recovery weeks: no Interval sessions; at most one Threshold.
7. Use the correct pace_target for each workout type from the provided training paces:
   - Easy run        → use "easy" pace
   - Threshold/Tempo → use "threshold" pace
   - Interval        → use "interval" pace
   - Marathon Race   → use "marathon_pace" pace
   - Rest/Strength   → use "" (empty string)
   - Long Run        → PROGRESSIVE structure, set pace_target to the long_run_phases string
                       provided in the user message (copy it verbatim).
                       Structure: first 25% at warmup pace, middle 50% at steady pace,
                       final 25% at goal race pace.
                       Write the description field to explain all three phases with distances.

8. Interval session structure — choose rep format based on race type and plan phase:
   Race type      | Base/Build phase          | Peak phase
   5k             | 8–12 × 400m @ interval    | 6–8 × 600m @ interval
   10k            | 6–8 × 800m @ interval     | 5–6 × 1000m @ interval
   half_marathon  | 5–6 × 1000m @ interval    | 4–5 × 1200m @ interval
   marathon       | 4–5 × 1200m @ interval    | 3–4 × 1600m @ interval (cruise intervals)
   Always include: 1–2 mile warmup + 1 mile cooldown in the distance_miles total.
   Recovery between reps: 60–90 sec jog for short reps (≤800m), 2 min jog for longer.
   Write the full rep structure in the description field (e.g. "6×800m @ 7:10/mile w/ 90s jog recovery").
   In Cutback/Recovery weeks: no Interval sessions (substitute an Easy run).

═══════════════════════════════════════════════════
CONFIGURABLE DEFAULTS — runner context below overrides these:
═══════════════════════════════════════════════════
D1. Include at least 1 full Rest day per week (runner may request more).
D2. Distribute Easy runs to fill remaining mileage.
D3. Strength training scheduling — "Hard Days Hard, Easy Days Easy":
    - Schedule strength on the SAME day as Interval or Tempo/Threshold runs, NOT on easy or rest days.
    - Always run first, then lift (so running form is not compromised by prior muscle fatigue).
    - Target 2–3 strength sessions per week, ~30 minutes each.
    - Do NOT create standalone Strength-only days. Instead, append strength to a hard run day:
        keep workout_type as "Interval" / "Threshold" / "Tempo" (so hard-day detection still works),
        and note the strength session in the description and notes fields.
      Example description: "6×800m @ 7:10/mile, then 30min strength (compound lifts)"
      Example notes: "Run first. Strength: squats, deadlifts, single-leg work. ~30min."
    - In Taper weeks reduce to 1 strength session, lighter load.

IMPORTANT: If the "Additional Reference Documents" section below specifies any runner preferences
(e.g. number of rest days, days to avoid, preferred workout types), those instructions OVERRIDE
the configurable defaults above. Treat them as hard constraints, not suggestions.

═══════════════════════════════════════════════════
OUTPUT FORMAT
═══════════════════════════════════════════════════
Return a JSON array of exactly 7 objects, one per day of the week (starting Monday), with keys:
  date (ISO), day_of_week, workout_type, description, distance_miles, duration_minutes, pace_target, notes

pace_target must always be a string (use "" for Rest days, never null).
Only return valid JSON array, no markdown fences.
"""

_RACE_DISTANCES: dict[str, float] = {
    "5k": 3.1,
    "10k": 6.2,
    "half_marathon": 13.1,
    "marathon": 26.2,
}


def _apply_race_day(workouts: list[DailyWorkout], cfg: object) -> list[DailyWorkout]:
    """Replace the workout on race_date with a Race entry."""
    race_date_str = cfg.race_date.isoformat()
    distance = _RACE_DISTANCES.get(cfg.target_race_type, 0.0)
    race_type_label = cfg.target_race_type.replace("_", " ").title()

    return [
        DailyWorkout(
            date=w.date,
            day_of_week=w.day_of_week,
            workout_type="Race",
            description=f"{race_type_label} — goal: {cfg.target_pace}",
            distance_miles=distance,
            duration_minutes=0.0,
            pace_target=cfg.target_pace,
            notes="Race day. Execute your plan!",
        ) if w.date == race_date_str else w
        for w in workouts
    ]


_WEEK_MAX_ATTEMPTS = 3


def _week_phase(week_idx: int, weekly_miles: list[float], taper_weeks: int) -> str:
    """Return a human-readable phase label for the given week index."""
    n = len(weekly_miles)
    peak = max(weekly_miles)
    if week_idx >= n - taper_weeks:
        return "Taper"
    if weekly_miles[week_idx] == peak:
        return "Peak"
    if week_idx > 0 and weekly_miles[week_idx] < weekly_miles[week_idx - 1]:
        return "Cutback/Recovery"
    return "Build"


def _generate_week(
    llm: ChatGoogleGenerativeAI,
    week_num: int,
    total_weeks: int,
    week_start: date,
    weekly_miles: float,
    strength_hours: float,
    paces: dict[str, str],
    cfg_dict: dict,
    phase: str = "Build",
    extra_context: str = "",
    audit_feedback: str = "",
    prev_week_tail: list[DailyWorkout] | None = None,
) -> list[DailyWorkout]:
    """Ask the LLM to schedule one week of workouts, retrying on parse/validation errors."""
    # Derive actual day names from the real calendar dates — never hardcode
    day_dates = [week_start + timedelta(days=i) for i in range(7)]
    date_day_pairs = [(d.strftime("%A"), d.isoformat()) for d in day_dates]

    tail_context = ""
    if prev_week_tail:
        tail_lines = [
            f"  {w.day_of_week} {w.date}: {w.workout_type}"
            for w in prev_week_tail
        ]
        tail_context = (
            "\n- Previous week's final days (respect hard-day spacing across the boundary):\n"
            + "\n".join(tail_lines)
        )

    intensity_dist = cfg_dict.get("intensity_distribution", {})
    intensity_str = ", ".join(
        f"{k}: {v:.0%}" for k, v in intensity_dist.items()
    ) if intensity_dist else "not specified"

    base_user_msg = (
        f"Week {week_num} of {total_weeks} — Phase: {phase}\n"
        f"Runner: age={cfg_dict['age']}, vdot={cfg_dict['vdot']}, "
        f"injury_risk={cfg_dict['injury_risk_tolerance']}, "
        f"race_type={cfg_dict['target_race_type']}\n"
        f"Strategy: {cfg_dict['strategy_name']} — intensity distribution: {intensity_str}\n\n"
        f"- Target weekly miles: {weekly_miles}\n"
        f"- Strength hours this week: {strength_hours}h\n"
        f"- Training paces: {json.dumps(paces)}\n"
        f"- Long Run pace structure (copy verbatim into pace_target): {cfg_dict['long_run_phases']}\n"
        f"- Preferred long run day: {cfg_dict['preferred_long_run_day']}\n"
        f"- Max weekly hours: {cfg_dict['weekly_max_total_hours']}\n"
        f"- Race date: {cfg_dict['race_date']}\n"
        f"- Dates (day_of_week, ISO date): {date_day_pairs}"
        f"{tail_context}\n\n"
        f"Remember: any runner-specific constraints in the system prompt's Additional Reference "
        f"Documents override the defaults. Apply them strictly.\n\n"
        f"Generate the 7-day schedule."
    )

    last_error: Exception | None = None
    for attempt in range(1, _WEEK_MAX_ATTEMPTS + 1):
        user_msg = base_user_msg
        if last_error is not None:
            user_msg += f"\n\nPrevious attempt failed validation: {last_error}\nFix the issue and return valid JSON only."

        print(
            f"  [{datetime.now().strftime('%H:%M:%S')}] LLM call: week {week_num} schedule "
            f"({weekly_miles:.1f} mi, {strength_hours:.1f}h strength)"
            + (f" [attempt {attempt}/{_WEEK_MAX_ATTEMPTS}]" if attempt > 1 else ""),
            flush=True,
        )
        system_prompt = _SCHEDULER_SYSTEM + extra_context
        if audit_feedback:
            system_prompt += f"\n\nPREVIOUS PLAN AUDIT FAILED — fix these issues:\n{audit_feedback}"

        t0 = time.monotonic()
        response = llm.invoke([
            {"role": "system", "content": system_prompt},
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

        try:
            data = json.loads(raw)
            workouts = [DailyWorkout(**item) for item in data]
            # Overwrite day_of_week from the ISO date — never trust the LLM for this
            for w in workouts:
                try:
                    w.day_of_week = datetime.strptime(w.date, "%Y-%m-%d").strftime("%A")
                except ValueError:
                    pass
            return workouts
        except Exception as exc:
            last_error = exc
            print(
                f"  [{datetime.now().strftime('%H:%M:%S')}] Week {week_num} attempt {attempt} failed: {exc}",
                flush=True,
            )

    raise RuntimeError(
        f"Week {week_num} failed after {_WEEK_MAX_ATTEMPTS} attempts. Last error: {last_error}"
    )


def _failed_week_indices(failed_dates: list[str], plan_start_date: date, weeks: int) -> set[int]:
    """Return the set of week indices (0-based) that contain at least one failed date.

    Dates that fall exactly one week past the plan end (e.g. race day landing just
    after the last generated week) are clamped to the last week so they still trigger
    targeted re-planning.  Dates further out of range, or unparseable strings, are
    logged and skipped.
    """
    indices: set[int] = set()
    for d in failed_dates:
        try:
            delta = (date.fromisoformat(d) - plan_start_date).days
            idx = delta // 7
            if 0 <= idx < weeks:
                indices.add(idx)
            elif idx == weeks:
                # Race day (or similar) falls just past the last generated week —
                # clamp to the final week so it gets re-planned.
                indices.add(weeks - 1)
                print(
                    f"  [targeted-retry] {d} maps to week {idx + 1} (past plan end) "
                    f"— clamping to week {weeks}",
                    flush=True,
                )
            else:
                print(
                    f"  [targeted-retry] {d} maps to week idx={idx}, "
                    f"out of plan range [0, {weeks}) — skipping",
                    flush=True,
                )
        except ValueError as exc:
            print(
                f"  [targeted-retry] could not parse failed date {d!r}: {exc} — skipping",
                flush=True,
            )
    return indices


def detailed_scheduler(state: GraphState) -> GraphState:
    """Convert the best-surviving envelope into a day-by-day training plan.

    On an audit retry, only regenerates weeks that contain failed dates;
    all other weeks are kept from the existing training_plan unchanged.
    """
    cfg = state.config
    envelopes = state.approved_envelopes

    best = _select_best_envelope(envelopes)
    if best is None:
        return state.model_copy(
            update={"error_messages": state.error_messages + ["No valid envelopes to schedule."]}
        )

    # Detect retry: existing plan + failed_dates from the last audit
    existing_plan = state.training_plan
    failed_dates: list[str] = []
    audit_feedback = ""
    if existing_plan and existing_plan.failed_dates:
        failed_dates = existing_plan.failed_dates
        audit_feedback = existing_plan.audit_notes
        print(
            f"  [{datetime.now().strftime('%H:%M:%S')}] detailed_scheduler: targeted retry — "
            f"re-planning {len(failed_dates)} failed date(s) in audit",
            flush=True,
        )

    weeks = len(best.weekly_miles)
    failed_week_idxs = _failed_week_indices(failed_dates, cfg.plan_start_date, weeks)
    is_partial_retry = bool(existing_plan and failed_week_idxs)

    if is_partial_retry:
        print(
            f"  [{datetime.now().strftime('%H:%M:%S')}] detailed_scheduler: re-planning "
            f"week(s) {sorted(w + 1 for w in failed_week_idxs)} of {weeks} "
            f"(keeping {weeks - len(failed_week_idxs)} week(s) unchanged)",
            flush=True,
        )
    else:
        print(
            f"  [{datetime.now().strftime('%H:%M:%S')}] detailed_scheduler: generating {weeks} weeks "
            f"({weeks} LLM calls) for strategy '{best.strategy_name}'",
            flush=True,
        )

    paces = training_paces(cfg.vdot)
    llm = _get_llm()

    # Look up the selected strategy for intensity distribution and taper length
    strategy_lookup = {s.name: s for s in state.validated_strategies}
    strategy = strategy_lookup.get(best.strategy_name)
    intensity_distribution = strategy.intensity_distribution if strategy else {}
    taper_weeks = strategy.taper_weeks if strategy else 3

    goal_pace = target_pace_per_mile(cfg.target_pace, cfg.target_race_type)
    long_run_phases = (
        f"25% warmup at {paces['easy']}, "
        f"50% steady at {paces['marathon_pace']}, "
        f"25% goal pace at {goal_pace}"
    )

    cfg_dict = {
        "preferred_long_run_day": cfg.preferred_long_run_day,
        "weekly_max_total_hours": cfg.weekly_max_total_hours,
        "race_date": cfg.race_date.isoformat(),
        "age": cfg.age,
        "vdot": cfg.vdot,
        "injury_risk_tolerance": cfg.injury_risk_tolerance,
        "target_race_type": cfg.target_race_type,
        "strategy_name": best.strategy_name,
        "intensity_distribution": intensity_distribution,
        "long_run_phases": long_run_phases,
    }
    extra_context = ""
    if state.agent_documents:
        extra_context = state.agent_documents.build_context_block("detailed_scheduler")

    # Build a lookup of existing workouts by week index for partial retries
    existing_by_week: dict[int, list[DailyWorkout]] = {}
    if is_partial_retry and existing_plan:
        for i, w in enumerate(existing_plan.workouts):
            existing_by_week.setdefault(i // 7, []).append(w)

    all_workouts: list[DailyWorkout] = []
    prev_week_tail: list[DailyWorkout] = []

    for week_idx in range(weeks):
        week_start = cfg.plan_start_date + timedelta(weeks=week_idx)

        if is_partial_retry and week_idx not in failed_week_idxs:
            # Keep existing workouts for this week unchanged
            week_workouts = existing_by_week.get(week_idx, [])
        else:
            weekly_miles_val = best.weekly_miles[week_idx]
            strength_hours = (
                best.weekly_strength_hours[week_idx]
                if week_idx < len(best.weekly_strength_hours)
                else 0.5
            )
            phase = _week_phase(week_idx, best.weekly_miles, taper_weeks)

            # In race week, subtract the race distance so the LLM schedules only
            # the remaining training miles — _apply_race_day adds race miles after.
            week_end = week_start + timedelta(days=6)
            race_this_week = week_start <= cfg.race_date <= week_end
            race_miles = _RACE_DISTANCES.get(cfg.target_race_type, 0.0) if race_this_week else 0.0
            training_miles = max(0.0, round(weekly_miles_val - race_miles, 1))

            week_workouts = _generate_week(
                llm=llm,
                week_num=week_idx + 1,
                total_weeks=weeks,
                week_start=week_start,
                weekly_miles=training_miles,
                strength_hours=strength_hours,
                paces=paces,
                cfg_dict=cfg_dict,
                phase=phase,
                extra_context=extra_context,
                audit_feedback=audit_feedback,
                prev_week_tail=prev_week_tail,
            )

        all_workouts.extend(week_workouts)
        prev_week_tail = week_workouts[-2:] if len(week_workouts) >= 2 else week_workouts

    all_workouts = _apply_race_day(all_workouts, cfg)

    plan = TrainingPlan(
        strategy_name=best.strategy_name,
        weeks=weeks,
        workouts=all_workouts,
    )

    return state.model_copy(update={"training_plan": plan, "selected_envelope": best})
