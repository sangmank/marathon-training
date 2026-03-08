"""Agent 3: Envelope Architect — builds weekly mileage curves for validated strategies."""

from __future__ import annotations

from marathon_planner.schemas.state import GraphState, VolumeEnvelope
from marathon_planner.tools.workload import add_cutback_weeks, build_volume_envelope


_STRENGTH_HOURS_PER_MILE = 0.015  # rough heuristic: ~1h strength per 65 miles


def envelope_architect(state: GraphState) -> GraphState:
    """Convert validated strategies into volume envelopes with weekly mileage arrays."""
    cfg = state.config
    weeks = cfg.weeks_to_race
    envelopes: list[VolumeEnvelope] = []

    approved = [s for s in state.validated_strategies if s.approved]

    for strategy in approved:
        raw_miles = build_volume_envelope(
            weeks=weeks,
            peak_weekly_miles=strategy.peak_weekly_miles,
            taper_weeks=strategy.taper_weeks,
            build_rate=0.10,
        )
        # Insert cutback/recovery weeks every 4 weeks
        weekly_miles = add_cutback_weeks(raw_miles, every_n=4)

        # Strength hours: inversely proportional to run volume (more running = less S&C time)
        weekly_strength = [
            round(max(0.5, cfg.weekly_max_total_hours * 0.15 - m * _STRENGTH_HOURS_PER_MILE), 2)
            for m in weekly_miles
        ]

        envelopes.append(
            VolumeEnvelope(
                strategy_name=strategy.name,
                weekly_miles=weekly_miles,
                weekly_strength_hours=weekly_strength,
            )
        )

    return state.model_copy(update={"volume_envelopes": envelopes})
