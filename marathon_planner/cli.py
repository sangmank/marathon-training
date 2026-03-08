"""CLI entrypoint for the marathon training pipeline."""

from __future__ import annotations

import json
import os
import sys
from datetime import date


def main() -> None:
    """Run the pipeline from the command line.

    Usage:
        marathon-planner [CONFIG] [--context FILE ...] [--docs DOCS]

    Arguments:
        CONFIG              Path to a runner config JSON file (optional).
        --context FILE      Inject a .md/.txt file as global context for all agents.
                            Can be repeated to add multiple files.
        --docs DOCS         Path to a structured AgentDocuments JSON file for
                            fine-grained per-agent document control (optional).

    Examples:
        marathon-planner sample_config.json
        marathon-planner sample_config.json --context my_notes.md
        marathon-planner sample_config.json --context notes.md --context history.md
        marathon-planner sample_config.json --docs agent_docs.json
    """
    if not os.getenv("GOOGLE_API_KEY"):
        print("ERROR: GOOGLE_API_KEY environment variable is not set.", file=sys.stderr)
        sys.exit(1)

    # --- Parse args ---
    args = sys.argv[1:]
    config_path: str | None = None
    docs_path: str | None = None
    context_files: list[str] = []

    i = 0
    while i < len(args):
        if args[i] == "--docs" and i + 1 < len(args):
            docs_path = args[i + 1]
            i += 2
        elif args[i] == "--context" and i + 1 < len(args):
            context_files.append(args[i + 1])
            i += 2
        elif not args[i].startswith("--"):
            config_path = args[i]
            i += 1
        else:
            print(f"Unknown argument: {args[i]}", file=sys.stderr)
            sys.exit(1)

    # --- Load runner config ---
    if config_path:
        with open(config_path) as f:
            config_dict = json.load(f)
    else:
        print("No config file provided. Using built-in example.\n")
        config_dict = {
            "age": 35,
            "gender": "male",
            "vdot": 50.0,
            "injury_risk_tolerance": "medium",
            "race_date": str(date.today().replace(year=date.today().year + 1)),
            "target_race_type": "marathon",
            "target_pace": "3:30:00",
            "preferred_long_run_day": "Sunday",
            "weekly_max_total_hours": 10.0,
        }

    # --- Build documents dict ---
    # --docs takes precedence; --context files are merged in as global_docs
    documents_dict: dict | None = None

    if docs_path:
        with open(docs_path) as f:
            documents_dict = json.load(f)
        print(f"Loaded documents config: {docs_path}")

    if context_files:
        documents_dict = documents_dict or {}
        existing = documents_dict.get("global_docs", [])
        for path in context_files:
            existing.append({"path": path, "description": os.path.basename(path)})
            print(f"Added context file: {path}")
        documents_dict["global_docs"] = existing

    print(f"Config: {config_dict}\n")

    # --- Run pipeline ---
    from marathon_planner.graph import run_pipeline
    final_state = run_pipeline(config_dict, documents_dict)

    # --- Print summary ---
    if final_state.error_messages:
        print("\n--- Errors / Warnings ---")
        for msg in final_state.error_messages:
            print(f"  {msg}")

    plan = final_state.final_plan
    if plan:
        print(f"\n--- Training Plan: {plan.strategy_name} ({plan.weeks} weeks) ---")
        print(f"Audit: {'PASSED' if plan.audit_passed else 'REVIEW NEEDED'}")
        if plan.audit_notes:
            print(f"Notes: {plan.audit_notes}")
        print("\nFirst 7 days:")
        for workout in plan.workouts[:7]:
            print(f"  {workout.date} ({workout.day_of_week}): "
                  f"{workout.workout_type} — {workout.description}")
        print(f"\nFull plan saved to: {final_state.run_dir}/")
    else:
        print("\nNo plan generated. Check errors above.")


if __name__ == "__main__":
    main()
