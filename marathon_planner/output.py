"""Output persistence: creates a run directory and saves intermediate/final results."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path


_OUTPUT_ROOT = Path(__file__).parent.parent / "output"


def create_run_dir() -> Path:
    """Create a timestamped directory for this run and return its path."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = _OUTPUT_ROOT / f"run_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def save_json(run_dir: str | Path, filename: str, data: object) -> None:
    """Serialise `data` to JSON and write it to run_dir/filename."""
    path = Path(run_dir) / filename
    with path.open("w") as f:
        json.dump(data, f, indent=2, default=str)


def save_markdown(run_dir: str | Path, state: "GraphState") -> Path:
    """Write a human-readable training plan markdown file."""
    from marathon_planner.tools.vdot import training_paces

    cfg = state.config
    plan = state.final_plan or state.training_plan
    path = Path(run_dir) / "training_plan.md"

    lines: list[str] = []

    # ── Header ──────────────────────────────────────────────────────────────
    lines += [
        f"# {cfg.target_race_type.title()} Training Plan",
        f"**Strategy:** {plan.strategy_name if plan else 'N/A'}  ",
        f"**Race date:** {cfg.race_date}  ",
        f"**Plan start:** {cfg.plan_start_date}  ",
        f"**Weeks:** {cfg.weeks_to_race}  ",
        f"**Target finish:** {cfg.target_pace}  ",
        "",
    ]

    # ── Runner profile ───────────────────────────────────────────────────────
    lines += [
        "## Runner Profile",
        f"| Field | Value |",
        f"|---|---|",
        f"| Age | {cfg.age} |",
        f"| Gender | {cfg.gender} |",
        f"| VDOT | {cfg.vdot} |",
        f"| Injury risk tolerance | {cfg.injury_risk_tolerance} |",
        f"| Max weekly hours | {cfg.weekly_max_total_hours} |",
        "",
    ]

    # ── Prescribed paces ────────────────────────────────────────────────────
    paces = training_paces(cfg.vdot)
    lines += [
        "## Prescribed Training Paces",
        "| Zone | Pace |",
        "|---|---|",
    ]
    for zone, pace in paces.items():
        lines.append(f"| {zone.replace('_', ' ').title()} | {pace} |")
    lines.append("")

    # ── Audit status ────────────────────────────────────────────────────────
    if plan:
        status = "✅ PASSED" if plan.audit_passed else "⚠️ FAILED"
        lines += [
            "## Audit",
            f"**Status:** {status}  ",
            f"**Notes:** {plan.audit_notes}  " if plan.audit_notes else "",
            "",
        ]

    # ── Weekly schedule ─────────────────────────────────────────────────────
    if plan and plan.workouts:
        lines.append("## Weekly Schedule")
        lines.append("")

        workouts_by_week: dict[int, list] = {}
        for i, w in enumerate(plan.workouts):
            workouts_by_week.setdefault(i // 7, []).append(w)

        for week_num, workouts in sorted(workouts_by_week.items()):
            total_miles = sum(w.distance_miles for w in workouts)
            lines.append(f"### Week {week_num + 1}  ·  {total_miles:.1f} miles")
            lines.append("")
            lines.append("| Date | Day | Type | Miles | Duration | Pace | Notes |")
            lines.append("|---|---|---|---|---|---|---|")
            for w in workouts:
                duration = f"{int(w.duration_minutes)}min" if w.duration_minutes else "—"
                miles = f"{w.distance_miles:.1f}" if w.distance_miles else "—"
                pace = w.pace_target or "—"
                notes = w.notes.replace("|", "/") if w.notes else ""
                lines.append(
                    f"| {w.date} | {w.day_of_week} | {w.workout_type} "
                    f"| {miles} | {duration} | {pace} | {notes} |"
                )
            lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")
    return path
