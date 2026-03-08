"""Agent 5: Detailed Scheduler — converts the selected envelope into daily workouts."""

from __future__ import annotations

import json
import os
import time
from datetime import date, datetime, timedelta

from langchain_google_genai import ChatGoogleGenerativeAI

from marathon_planner.schemas.state import DailyWorkout, GraphState, TrainingPlan, VolumeEnvelope
from marathon_planner.tools.vdot import training_paces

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
You are a marathon training plan scheduler.
Given a weekly mileage target and training paces, generate a 7-day workout schedule for ONE week.

Definitions:
- Hard days: Threshold, Interval, Tempo, Long Run
- Easy days: Easy run, Rest, Strength (anything that is NOT a Hard day)

Rules:
1. Place the Long Run on the preferred_long_run_day.
2. CRITICAL — hard-day spacing: there must be AT LEAST 2 easy days between any two Hard days.
   Example of ILLEGAL schedule: Mon=Easy, Tue=Threshold, Wed=Easy, Thu=Interval (only 1 easy day gap).
   Example of LEGAL schedule:   Mon=Easy, Tue=Threshold, Wed=Easy, Thu=Easy, Fri=Interval (2 easy days).
3. If the previous week's tail is provided, apply rule 2 across the week boundary too.
   Example: if the previous week ended Sun=Long Run, do NOT place a Hard day on Mon or Tue.
4. Include at least one full Rest day per week.
5. Distribute Easy runs to fill remaining mileage.
6. Place Strength sessions on Easy or Rest days, never on Hard days.
7. If the race_date falls within this week, that day must be workout_type "Rest" with 0 miles
   (the race itself is added separately after scheduling — do not invent a race workout).
   Also schedule no Hard days in the 2 days before race_date.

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


def _generate_week(
    llm: ChatGoogleGenerativeAI,
    week_num: int,
    week_start: date,
    weekly_miles: float,
    strength_hours: float,
    paces: dict[str, str],
    cfg_dict: dict,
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

    base_user_msg = (
        f"Week {week_num} schedule:\n"
        f"- Target weekly miles: {weekly_miles}\n"
        f"- Strength hours this week: {strength_hours}h\n"
        f"- Training paces: {json.dumps(paces)}\n"
        f"- Preferred long run day: {cfg_dict['preferred_long_run_day']}\n"
        f"- Max weekly hours: {cfg_dict['weekly_max_total_hours']}\n"
        f"- Race date: {cfg_dict['race_date']}\n"
        f"- Dates (day_of_week, ISO date): {date_day_pairs}"
        f"{tail_context}\n\n"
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
    """Return the set of week indices (0-based) that contain at least one failed date."""
    indices: set[int] = set()
    for d in failed_dates:
        try:
            delta = (date.fromisoformat(d) - plan_start_date).days
            idx = delta // 7
            if 0 <= idx < weeks:
                indices.add(idx)
        except ValueError:
            pass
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
    cfg_dict = {
        "preferred_long_run_day": cfg.preferred_long_run_day,
        "weekly_max_total_hours": cfg.weekly_max_total_hours,
        "race_date": cfg.race_date.isoformat(),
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
            weekly_miles = best.weekly_miles[week_idx]
            strength_hours = (
                best.weekly_strength_hours[week_idx]
                if week_idx < len(best.weekly_strength_hours)
                else 0.5
            )
            week_workouts = _generate_week(
                llm=llm,
                week_num=week_idx + 1,
                week_start=week_start,
                weekly_miles=weekly_miles,
                strength_hours=strength_hours,
                paces=paces,
                cfg_dict=cfg_dict,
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
