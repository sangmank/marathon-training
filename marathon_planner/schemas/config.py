"""User configuration schema — the single source of truth for all inputs."""

from datetime import date
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class RunnerConfig(BaseModel):
    """All user-provided inputs required to generate a training plan."""

    # Runner profile
    age: int = Field(..., ge=18, le=80, description="Runner age in years")
    gender: Literal["male", "female", "other"] = "male"
    vdot: float | None = Field(
        None,
        ge=30.0,
        le=85.0,
        description=(
            "Current VDOT fitness score. If omitted, computed automatically "
            "from the best result in latest_results."
        ),
    )
    injury_risk_tolerance: Literal["low", "medium", "high"] = Field(
        "medium",
        description="Low = conservative build; high = aggressive build",
    )

    # Race details
    race_date: date = Field(..., description="Target race date")
    long_term_goal_date: date | None = Field(
        None, description="Future goal race date (e.g., BQ attempt 12 months out)"
    )
    target_race_type: Literal["5k", "10k", "half_marathon", "marathon"] = "marathon"
    target_pace: str = Field(
        ...,
        description="Goal finish time in H:MM:SS format (e.g., '3:30:00')",
        pattern=r"^\d{1,2}:\d{2}:\d{2}$",
    )

    # Recent race results — used to auto-compute VDOT when not supplied
    latest_results: list[dict] = Field(
        default_factory=list,
        description=(
            "Recent race results, e.g. "
            "[{'distance': 'half_marathon', 'time': '1:45:00'}]. "
            "Required when vdot is not provided. "
            "Valid distances: 1500m, mile, 3k, 5k, 10k, half_marathon, marathon."
        ),
    )

    # Weekly schedule preferences
    preferred_long_run_day: Literal[
        "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"
    ] = "Sunday"
    weekly_max_total_hours: float = Field(
        10.0, ge=4.0, le=20.0, description="Maximum weekly training hours (run + strength)"
    )
    plan_start_date: date = Field(
        default_factory=date.today, description="Date to start the training plan"
    )

    @field_validator("race_date")
    @classmethod
    def race_must_be_future(cls, v: date) -> date:
        if v <= date.today():
            raise ValueError("race_date must be in the future")
        return v

    @model_validator(mode="after")
    def resolve_vdot_and_validate(self) -> "RunnerConfig":
        # Auto-compute VDOT from latest_results if not provided
        if self.vdot is None:
            if not self.latest_results:
                raise ValueError(
                    "Either 'vdot' or at least one entry in 'latest_results' must be provided."
                )
            self.vdot = self._best_vdot_from_results()

        # Ensure plan fits before race
        weeks_available = (self.race_date - self.plan_start_date).days // 7
        if weeks_available < 8:
            raise ValueError(
                f"Only {weeks_available} weeks between plan start and race — minimum is 8."
            )
        return self

    def _best_vdot_from_results(self) -> float:
        """Return the highest VDOT computed from all entries in latest_results."""
        from marathon_planner.tools.vdot import vdot_from_race

        best = 0.0
        errors = []
        for result in self.latest_results:
            try:
                v = vdot_from_race(result["distance"], result["time"])
                best = max(best, v)
            except Exception as exc:
                errors.append(str(exc))

        if best == 0.0:
            detail = "; ".join(errors) if errors else "no valid results"
            raise ValueError(f"Could not compute VDOT from latest_results: {detail}")
        return round(best, 2)

    @property
    def weeks_to_race(self) -> int:
        return (self.race_date - self.plan_start_date).days // 7

    @property
    def target_pace_seconds(self) -> int:
        """Parse H:MM:SS target pace into total seconds."""
        parts = self.target_pace.split(":")
        return int(parts[0]) * 3600 + int(parts[1]) * 60 + int(parts[2])
