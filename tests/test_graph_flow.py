"""Integration tests for the LangGraph pipeline — uses mocks to avoid LLM calls."""

from __future__ import annotations

import json
from datetime import date, timedelta
from unittest.mock import MagicMock, patch

import pytest

from marathon_planner.schemas.config import RunnerConfig
from marathon_planner.schemas.state import (
    CandidateStrategy,
    DailyWorkout,
    GraphState,
    TrainingPlan,
    VolumeEnvelope,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def base_config() -> RunnerConfig:
    race_date = date.today() + timedelta(weeks=18)
    return RunnerConfig(
        age=35,
        gender="male",
        vdot=50.0,
        injury_risk_tolerance="medium",
        race_date=race_date,
        target_race_type="marathon",
        target_pace="3:30:00",
        preferred_long_run_day="Sunday",
        weekly_max_total_hours=10.0,
        plan_start_date=date.today(),
    )


@pytest.fixture
def base_state(base_config) -> GraphState:
    return GraphState(config=base_config)


# ---------------------------------------------------------------------------
# Strategy Proposer (mocked)
# ---------------------------------------------------------------------------

class TestStrategyProposer:
    def test_produces_three_strategies(self, base_state):
        mock_strategies = [
            {"name": "Aerobic Monster", "description": "High volume", "peak_weekly_miles": 55,
             "intensity_distribution": {"easy": 0.80, "threshold": 0.12, "interval": 0.08},
             "taper_weeks": 3},
            {"name": "Speed Specialist", "description": "High intensity", "peak_weekly_miles": 40,
             "intensity_distribution": {"easy": 0.70, "threshold": 0.18, "interval": 0.12},
             "taper_weeks": 3},
            {"name": "Balanced Approach", "description": "Standard Pfitzinger", "peak_weekly_miles": 48,
             "intensity_distribution": {"easy": 0.80, "threshold": 0.12, "interval": 0.08},
             "taper_weeks": 3},
        ]
        mock_response = MagicMock()
        mock_response.content = json.dumps(mock_strategies)

        with patch("marathon_planner.agents.strategy_proposer.ChatGoogleGenerativeAI") as MockLLM:
            MockLLM.return_value.invoke.return_value = mock_response
            from marathon_planner.agents.strategy_proposer import strategy_proposer
            result = strategy_proposer(base_state)

        assert len(result.candidate_strategies) == 3
        assert result.candidate_strategies[0].name == "Aerobic Monster"


# ---------------------------------------------------------------------------
# Philosophy Validator (mocked)
# ---------------------------------------------------------------------------

class TestPhilosophyValidator:
    def _state_with_strategies(self, base_config, strategies) -> GraphState:
        return GraphState(config=base_config, candidate_strategies=strategies)

    def test_rejects_high_intensity_for_low_risk(self, base_config):
        """Speed Specialist should be rejected when injury_risk='low'."""
        low_risk_config = base_config.model_copy(update={"injury_risk_tolerance": "low"})
        strategies = [
            CandidateStrategy(
                name="Speed Specialist",
                peak_weekly_miles=40,
                intensity_distribution={"easy": 0.70, "threshold": 0.18, "interval": 0.12},
                taper_weeks=3,
            )
        ]
        state = GraphState(config=low_risk_config, candidate_strategies=strategies)

        mock_response = MagicMock()
        mock_response.content = json.dumps([
            {"name": "Speed Specialist", "approved": False, "critique": "Too intense for low risk"}
        ])

        with patch("marathon_planner.agents.validators.ChatGoogleGenerativeAI") as MockLLM:
            MockLLM.return_value.invoke.return_value = mock_response
            from marathon_planner.agents.validators import philosophy_validator
            result = philosophy_validator(state)

        rejected = [s for s in result.validated_strategies if not s.approved]
        assert len(rejected) == 1

    def test_approves_balanced_for_medium_risk(self, base_config):
        """Balanced approach should pass for medium risk."""
        strategies = [
            CandidateStrategy(
                name="Balanced Approach",
                peak_weekly_miles=48,
                intensity_distribution={"easy": 0.80, "threshold": 0.12, "interval": 0.08},
                taper_weeks=3,
            )
        ]
        state = GraphState(config=base_config, candidate_strategies=strategies)

        mock_response = MagicMock()
        mock_response.content = json.dumps([
            {"name": "Balanced Approach", "approved": True, "critique": ""}
        ])

        with patch("marathon_planner.agents.validators.ChatGoogleGenerativeAI") as MockLLM:
            MockLLM.return_value.invoke.return_value = mock_response
            from marathon_planner.agents.validators import philosophy_validator
            result = philosophy_validator(state)

        approved = [s for s in result.validated_strategies if s.approved]
        assert len(approved) == 1


# ---------------------------------------------------------------------------
# Envelope Architect (LLM-based)
# ---------------------------------------------------------------------------

def _make_envelope_response(strategy_names: list[str], weeks: int) -> str:
    """Build a fake LLM JSON response for envelope_architect."""
    return json.dumps([
        {
            "strategy_name": name,
            "weekly_miles": [round(20.0 + i * 1.5, 1) for i in range(weeks)],
            "weekly_strength_hours": [round(1.2 - i * 0.03, 2) for i in range(weeks)],
        }
        for name in strategy_names
    ])


class TestEnvelopeArchitect:
    def test_produces_envelope_per_approved_strategy(self, base_config):
        strategies = [
            CandidateStrategy(name="Balanced Approach", peak_weekly_miles=48, taper_weeks=3, approved=True),
            CandidateStrategy(name="Speed Specialist", peak_weekly_miles=40, taper_weeks=3, approved=True),
            CandidateStrategy(name="Aerobic Monster", peak_weekly_miles=55, taper_weeks=3, approved=False),
        ]
        state = GraphState(config=base_config, validated_strategies=strategies)

        mock_response = MagicMock()
        mock_response.content = _make_envelope_response(
            ["Balanced Approach", "Speed Specialist"], base_config.weeks_to_race
        )

        with patch("marathon_planner.agents.envelope_architect.ChatGoogleGenerativeAI") as MockLLM:
            MockLLM.return_value.invoke.return_value = mock_response
            from marathon_planner.agents.envelope_architect import envelope_architect
            result = envelope_architect(state)

        # Only 2 approved strategies should produce envelopes
        assert len(result.volume_envelopes) == 2
        names = {e.strategy_name for e in result.volume_envelopes}
        assert "Balanced Approach" in names
        assert "Speed Specialist" in names
        assert "Aerobic Monster" not in names

    def test_envelope_length_matches_weeks(self, base_config):
        strategies = [
            CandidateStrategy(name="Balanced Approach", peak_weekly_miles=48, taper_weeks=3, approved=True),
        ]
        state = GraphState(config=base_config, validated_strategies=strategies)

        mock_response = MagicMock()
        mock_response.content = _make_envelope_response(
            ["Balanced Approach"], base_config.weeks_to_race
        )

        with patch("marathon_planner.agents.envelope_architect.ChatGoogleGenerativeAI") as MockLLM:
            MockLLM.return_value.invoke.return_value = mock_response
            from marathon_planner.agents.envelope_architect import envelope_architect
            result = envelope_architect(state)

        envelope = result.volume_envelopes[0]
        assert len(envelope.weekly_miles) == base_config.weeks_to_race
        assert len(envelope.weekly_strength_hours) == base_config.weeks_to_race

    def test_recovery_context_reaches_llm_prompt(self, base_config):
        """Global docs (e.g. post-race recovery note) must appear in the LLM system prompt."""
        from marathon_planner.schemas.documents import AgentDocuments, DocumentSource

        strategies = [
            CandidateStrategy(name="Balanced Approach", peak_weekly_miles=48, taper_weeks=3, approved=True),
        ]
        agent_docs = AgentDocuments(
            global_docs=[DocumentSource(text="Runner needs post-marathon recovery for first 3 weeks.")]
        )
        state = GraphState(config=base_config, validated_strategies=strategies, agent_documents=agent_docs)

        mock_response = MagicMock()
        mock_response.content = _make_envelope_response(["Balanced Approach"], base_config.weeks_to_race)

        with patch("marathon_planner.agents.envelope_architect.ChatGoogleGenerativeAI") as MockLLM:
            MockLLM.return_value.invoke.return_value = mock_response
            from marathon_planner.agents.envelope_architect import envelope_architect
            envelope_architect(state)

        call_args = MockLLM.return_value.invoke.call_args[0][0]
        system_content = next(m["content"] for m in call_args if m["role"] == "system")
        assert "post-marathon recovery" in system_content

    def test_unapproved_strategies_excluded_from_prompt(self, base_config):
        """The LLM user message must not include strategies that failed validation."""
        strategies = [
            CandidateStrategy(name="Approved", peak_weekly_miles=48, taper_weeks=3, approved=True),
            CandidateStrategy(name="Rejected", peak_weekly_miles=70, taper_weeks=3, approved=False),
        ]
        state = GraphState(config=base_config, validated_strategies=strategies)

        mock_response = MagicMock()
        mock_response.content = _make_envelope_response(["Approved"], base_config.weeks_to_race)

        with patch("marathon_planner.agents.envelope_architect.ChatGoogleGenerativeAI") as MockLLM:
            MockLLM.return_value.invoke.return_value = mock_response
            from marathon_planner.agents.envelope_architect import envelope_architect
            envelope_architect(state)

        call_args = MockLLM.return_value.invoke.call_args[0][0]
        user_content = next(m["content"] for m in call_args if m["role"] == "user")
        assert "Rejected" not in user_content


# ---------------------------------------------------------------------------
# Biomechanical Validator (pure — no LLM)
# ---------------------------------------------------------------------------

class TestBiomechanicalValidator:
    def test_safe_envelope_passes(self, base_state):
        # Build a conservative 16-week envelope
        from marathon_planner.tools.workload import build_volume_envelope
        miles = build_volume_envelope(16, 50, taper_weeks=3, build_rate=0.08)
        envelope = VolumeEnvelope(strategy_name="Balanced", weekly_miles=miles)
        state = base_state.model_copy(update={"volume_envelopes": [envelope]})

        from marathon_planner.agents.validators import biomechanical_validator
        result = biomechanical_validator(state)

        assert result.approved_envelopes[0].passed_biomechanical_check is True

    def test_aggressive_spike_fails_low_risk(self, base_config):
        low_risk_config = base_config.model_copy(update={"injury_risk_tolerance": "low"})
        miles = [30.0] * 4 + [60.0] + [55.0] * 4  # huge spike
        envelope = VolumeEnvelope(strategy_name="Aggressive", weekly_miles=miles)
        state = GraphState(config=low_risk_config, volume_envelopes=[envelope])

        from marathon_planner.agents.validators import biomechanical_validator
        result = biomechanical_validator(state)

        assert result.approved_envelopes[0].passed_biomechanical_check is False


# ---------------------------------------------------------------------------
# DailyWorkout schema
# ---------------------------------------------------------------------------

class TestDailyWorkout:
    def test_null_pace_target_coerced_to_empty_string(self):
        """LLM may return null for pace_target on Rest days — must not crash."""
        workout = DailyWorkout(
            date="2026-03-09",
            day_of_week="Monday",
            workout_type="Rest",
            pace_target=None,
        )
        assert workout.pace_target == ""

    def test_null_description_and_notes_coerced(self):
        workout = DailyWorkout(
            date="2026-03-09",
            day_of_week="Monday",
            workout_type="Rest",
            description=None,
            notes=None,
        )
        assert workout.description == ""
        assert workout.notes == ""

    def test_valid_string_pace_target_preserved(self):
        workout = DailyWorkout(
            date="2026-03-09",
            day_of_week="Tuesday",
            workout_type="Easy",
            pace_target="8:30/mile",
        )
        assert workout.pace_target == "8:30/mile"


# ---------------------------------------------------------------------------
# Detailed Scheduler — week-level retry
# ---------------------------------------------------------------------------

class TestDetailedSchedulerRetry:
    def _make_week(self, workout_type: str = "Easy", pace: str = "8:30/mile") -> list[dict]:
        return [
            {
                "date": f"2026-03-{9 + i:02d}",
                "day_of_week": ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"][i],
                "workout_type": workout_type,
                "description": "Run",
                "distance_miles": 5.0,
                "duration_minutes": 45.0,
                "pace_target": pace,
                "notes": "",
            }
            for i in range(7)
        ]

    def test_retries_on_validation_error(self, base_config):
        """If the first LLM response has an invalid field, a retry is made."""
        from marathon_planner.tools.workload import build_volume_envelope
        from marathon_planner.schemas.state import VolumeEnvelope

        miles = build_volume_envelope(base_config.weeks_to_race, 48, taper_weeks=3)
        envelope = VolumeEnvelope(
            strategy_name="Balanced Approach",
            weekly_miles=miles,
            weekly_strength_hours=[0.7] * len(miles),
            passed_biomechanical_check=True,
        )
        state = base_state = GraphState(
            config=base_config,
            approved_envelopes=[envelope],
        )

        bad_week = self._make_week()
        bad_week[0]["pace_target"] = None   # will fail validation before our coercion layer
        bad_week[0]["distance_miles"] = "not-a-number"  # invalid float → ValidationError

        good_week = self._make_week()

        responses = iter([
            MagicMock(content=json.dumps(bad_week)),
            MagicMock(content=json.dumps(good_week)),
        ] * 20)  # enough for all weeks

        with patch("marathon_planner.agents.detailed_scheduler.ChatGoogleGenerativeAI") as MockLLM:
            MockLLM.return_value.invoke.side_effect = lambda *a, **kw: next(responses)
            from marathon_planner.agents.detailed_scheduler import detailed_scheduler
            result = detailed_scheduler(state)

        assert result.training_plan is not None
        assert len(result.training_plan.workouts) == base_config.weeks_to_race * 7


# ---------------------------------------------------------------------------
# Config Validation
# ---------------------------------------------------------------------------

class TestRunnerConfig:
    def test_past_race_date_rejected(self):
        with pytest.raises(Exception):
            RunnerConfig(
                age=30,
                vdot=50,
                race_date=date.today() - timedelta(days=1),
                target_pace="3:30:00",
            )

    def test_too_few_weeks_rejected(self):
        with pytest.raises(Exception):
            RunnerConfig(
                age=30,
                vdot=50,
                race_date=date.today() + timedelta(weeks=4),
                target_pace="3:30:00",
                plan_start_date=date.today(),
            )

    def test_valid_config_accepted(self, base_config):
        assert base_config.weeks_to_race >= 8

    def test_target_pace_seconds(self, base_config):
        assert base_config.target_pace_seconds == 3 * 3600 + 30 * 60

    def test_vdot_auto_computed_from_results(self):
        """VDOT is derived from latest_results when not explicitly provided."""
        cfg = RunnerConfig(
            age=35,
            race_date=date.today() + timedelta(weeks=18),
            target_pace="3:30:00",
            latest_results=[{"distance": "half_marathon", "time": "1:42:00"}],
        )
        assert cfg.vdot is not None
        assert 40 < cfg.vdot < 55

    def test_vdot_required_when_no_results(self):
        """Raises when neither vdot nor latest_results are supplied."""
        with pytest.raises(Exception, match="vdot.*latest_results|latest_results.*vdot"):
            RunnerConfig(
                age=35,
                race_date=date.today() + timedelta(weeks=18),
                target_pace="3:30:00",
            )
