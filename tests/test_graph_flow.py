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
# Envelope Architect (pure — no LLM)
# ---------------------------------------------------------------------------

class TestEnvelopeArchitect:
    def test_produces_envelope_per_approved_strategy(self, base_config):
        strategies = [
            CandidateStrategy(name="Balanced Approach", peak_weekly_miles=48, taper_weeks=3, approved=True),
            CandidateStrategy(name="Speed Specialist", peak_weekly_miles=40, taper_weeks=3, approved=True),
            CandidateStrategy(name="Aerobic Monster", peak_weekly_miles=55, taper_weeks=3, approved=False),
        ]
        state = GraphState(config=base_config, validated_strategies=strategies)

        from marathon_planner.agents.envelope_architect import envelope_architect
        result = envelope_architect(state)

        # Only 2 approved strategies should produce envelopes
        assert len(result.volume_envelopes) == 2

    def test_envelope_length_matches_weeks(self, base_config):
        strategies = [
            CandidateStrategy(name="Balanced Approach", peak_weekly_miles=48, taper_weeks=3, approved=True),
        ]
        state = GraphState(config=base_config, validated_strategies=strategies)

        from marathon_planner.agents.envelope_architect import envelope_architect
        result = envelope_architect(state)

        envelope = result.volume_envelopes[0]
        assert len(envelope.weekly_miles) == base_config.weeks_to_race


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
