"""LangGraph state schema — data flowing through the multi-agent graph."""

from pydantic import BaseModel, Field, field_validator

from .config import RunnerConfig
from .documents import AgentDocuments


class CandidateStrategy(BaseModel):
    """A proposed training strategy from the Strategy Proposer."""

    name: str = ""
    description: str = ""
    peak_weekly_miles: float = 0.0
    intensity_distribution: dict[str, float] = Field(
        default_factory=lambda: {"easy": 0.80, "threshold": 0.12, "interval": 0.08}
    )
    taper_weeks: int = 3
    approved: bool | None = None
    critique: str = ""


class VolumeEnvelope(BaseModel):
    """Weekly mileage + strength load curve for a strategy."""

    strategy_name: str = ""
    weekly_miles: list[float] = Field(default_factory=list)
    weekly_strength_hours: list[float] = Field(default_factory=list)
    acwr_values: list[float] = Field(default_factory=list)
    passed_biomechanical_check: bool | None = None
    critique: str = ""


class DailyWorkout(BaseModel):
    """A single day's workout."""

    date: str  # ISO format
    day_of_week: str
    workout_type: str  # "Easy", "Threshold", "Interval", "Long Run", "Rest", "Strength"
    description: str = ""
    distance_miles: float = 0.0
    duration_minutes: float = 0.0
    pace_target: str = ""
    notes: str = ""

    @field_validator("description", "pace_target", "notes", mode="before")
    @classmethod
    def _none_to_empty(cls, v: object) -> str:
        return "" if v is None else v


class TrainingPlan(BaseModel):
    """Final output: the complete day-by-day training schedule."""

    strategy_name: str = ""
    weeks: int = 0
    workouts: list[DailyWorkout] = Field(default_factory=list)
    audit_passed: bool = False
    audit_notes: str = ""
    failed_dates: list[str] = Field(default_factory=list)  # ISO dates flagged by auditor


class GraphState(BaseModel):
    """Shared state flowing through the LangGraph pipeline."""

    config: RunnerConfig

    # Phase 1: Strategy generation
    candidate_strategies: list[CandidateStrategy] = Field(default_factory=list)

    # Phase 2: Philosophy validation
    validated_strategies: list[CandidateStrategy] = Field(default_factory=list)

    # Phase 3: Volume envelopes
    volume_envelopes: list[VolumeEnvelope] = Field(default_factory=list)

    # Phase 4: Biomechanical validation
    approved_envelopes: list[VolumeEnvelope] = Field(default_factory=list)

    # Phase 5: Selected plan
    selected_envelope: VolumeEnvelope | None = None

    # Phase 6: Detailed schedule
    training_plan: TrainingPlan | None = None

    # Phase 7: Final audited plan
    final_plan: TrainingPlan | None = None

    # Error tracking / retry
    error_messages: list[str] = Field(default_factory=list)
    retry_count: int = 0
    max_retries: int = 3

    # Output persistence
    run_dir: str = ""  # Set once by run_pipeline; propagated through all nodes

    # Optional per-agent extra documents
    agent_documents: AgentDocuments | None = None
