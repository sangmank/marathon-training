"""Tests for recently added features:
- Race day injection (_apply_race_day)
- Failed-week targeting (_failed_week_indices)
- Targeted re-planning in detailed_scheduler
- Audit failed_dates extraction
- Markdown output (save_markdown)
- _retry_schedule preserves training_plan
"""

from __future__ import annotations

import json
import tempfile
from datetime import date, timedelta
from pathlib import Path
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
# Shared fixtures
# ---------------------------------------------------------------------------

RACE_DATE = date(2026, 5, 31)
START_DATE = date(2026, 3, 7)
WEEKS = ((RACE_DATE - START_DATE).days) // 7


@pytest.fixture
def cfg() -> RunnerConfig:
    return RunnerConfig(
        age=41,
        gender="male",
        vdot=48.0,
        injury_risk_tolerance="medium",
        race_date=RACE_DATE,
        target_race_type="half_marathon",
        target_pace="1:55:00",
        preferred_long_run_day="Sunday",
        weekly_max_total_hours=10.0,
        plan_start_date=START_DATE,
    )


@pytest.fixture
def base_state(cfg) -> GraphState:
    return GraphState(config=cfg)


def _make_workout(d: date, workout_type: str = "Easy", miles: float = 5.0) -> DailyWorkout:
    return DailyWorkout(
        date=d.isoformat(),
        day_of_week=d.strftime("%A"),
        workout_type=workout_type,
        distance_miles=miles,
        duration_minutes=45.0,
        pace_target="9:00/mile",
    )


def _make_full_plan(cfg: RunnerConfig, weeks: int) -> TrainingPlan:
    """Build a minimal TrainingPlan with one Easy workout per day."""
    workouts = [
        _make_workout(cfg.plan_start_date + timedelta(days=i))
        for i in range(weeks * 7)
    ]
    return TrainingPlan(strategy_name="Balanced Approach", weeks=weeks, workouts=workouts)


def _make_week_response(start: date) -> list[dict]:
    return [
        {
            "date": (start + timedelta(days=i)).isoformat(),
            "day_of_week": (start + timedelta(days=i)).strftime("%A"),
            "workout_type": "Easy",
            "description": "Easy run",
            "distance_miles": 5.0,
            "duration_minutes": 45.0,
            "pace_target": "9:00/mile",
            "notes": "",
        }
        for i in range(7)
    ]


def _envelope(cfg: RunnerConfig, weeks: int) -> VolumeEnvelope:
    return VolumeEnvelope(
        strategy_name="Balanced Approach",
        weekly_miles=[40.0] * weeks,
        weekly_strength_hours=[0.7] * weeks,
        passed_biomechanical_check=True,
    )


# ---------------------------------------------------------------------------
# _apply_race_day
# ---------------------------------------------------------------------------

class TestApplyRaceDay:

    def test_race_date_workout_type_is_race(self, cfg):
        from marathon_planner.agents.detailed_scheduler import _apply_race_day
        workouts = [_make_workout(RACE_DATE)]

        result = _apply_race_day(workouts, cfg)

        assert result[0].workout_type == "Race"

    def test_race_day_distance_matches_half_marathon(self, cfg):
        from marathon_planner.agents.detailed_scheduler import _apply_race_day
        workouts = [_make_workout(RACE_DATE)]

        result = _apply_race_day(workouts, cfg)

        assert result[0].distance_miles == pytest.approx(13.1)

    def test_race_day_distance_matches_marathon(self, cfg):
        from marathon_planner.agents.detailed_scheduler import _apply_race_day
        marathon_cfg = cfg.model_copy(update={"target_race_type": "marathon"})
        workouts = [_make_workout(RACE_DATE)]

        result = _apply_race_day(workouts, marathon_cfg)

        assert result[0].distance_miles == pytest.approx(26.2)

    def test_race_day_pace_target_is_goal_time(self, cfg):
        from marathon_planner.agents.detailed_scheduler import _apply_race_day
        workouts = [_make_workout(RACE_DATE)]

        result = _apply_race_day(workouts, cfg)

        assert result[0].pace_target == cfg.target_pace

    def test_non_race_days_are_unchanged(self, cfg):
        from marathon_planner.agents.detailed_scheduler import _apply_race_day
        other_day = RACE_DATE - timedelta(days=1)
        workouts = [_make_workout(other_day, "Threshold", 8.0)]

        result = _apply_race_day(workouts, cfg)

        assert result[0].workout_type == "Threshold"
        assert result[0].distance_miles == pytest.approx(8.0)

    def test_race_day_replaced_even_when_surrounded_by_other_workouts(self, cfg):
        from marathon_planner.agents.detailed_scheduler import _apply_race_day
        workouts = [
            _make_workout(RACE_DATE - timedelta(days=1)),
            _make_workout(RACE_DATE, "Long Run", 10.0),
            _make_workout(RACE_DATE + timedelta(days=1)),
        ]

        result = _apply_race_day(workouts, cfg)

        assert result[0].workout_type == "Easy"
        assert result[1].workout_type == "Race"
        assert result[2].workout_type == "Easy"


# ---------------------------------------------------------------------------
# _failed_week_indices
# ---------------------------------------------------------------------------

class TestFailedWeekIndices:

    def test_date_in_first_week_returns_index_zero(self, cfg):
        from marathon_planner.agents.detailed_scheduler import _failed_week_indices
        date_in_week0 = START_DATE + timedelta(days=2)

        result = _failed_week_indices([date_in_week0.isoformat()], cfg.plan_start_date, WEEKS)

        assert result == {0}

    def test_date_in_second_week_returns_index_one(self, cfg):
        from marathon_planner.agents.detailed_scheduler import _failed_week_indices
        date_in_week1 = START_DATE + timedelta(days=9)

        result = _failed_week_indices([date_in_week1.isoformat()], cfg.plan_start_date, WEEKS)

        assert result == {1}

    def test_two_dates_in_same_week_return_single_index(self, cfg):
        from marathon_planner.agents.detailed_scheduler import _failed_week_indices
        d1 = (START_DATE + timedelta(days=7)).isoformat()
        d2 = (START_DATE + timedelta(days=9)).isoformat()

        result = _failed_week_indices([d1, d2], cfg.plan_start_date, WEEKS)

        assert result == {1}

    def test_dates_in_different_weeks_return_multiple_indices(self, cfg):
        from marathon_planner.agents.detailed_scheduler import _failed_week_indices
        d1 = (START_DATE + timedelta(days=0)).isoformat()
        d2 = (START_DATE + timedelta(days=14)).isoformat()

        result = _failed_week_indices([d1, d2], cfg.plan_start_date, WEEKS)

        assert result == {0, 2}

    def test_empty_input_returns_empty_set(self, cfg):
        from marathon_planner.agents.detailed_scheduler import _failed_week_indices

        result = _failed_week_indices([], cfg.plan_start_date, WEEKS)

        assert result == set()

    def test_date_before_plan_start_is_ignored(self, cfg):
        from marathon_planner.agents.detailed_scheduler import _failed_week_indices
        before_start = (START_DATE - timedelta(days=1)).isoformat()

        result = _failed_week_indices([before_start], cfg.plan_start_date, WEEKS)

        assert result == set()

    def test_date_one_week_past_plan_end_clamped_to_last_week(self, cfg):
        # Arrange: date lands exactly in week index == WEEKS (one past the last)
        # This happens when the race date is plan_start + weeks*7 days.
        # The fix clamps it to the last week (WEEKS - 1) so targeted re-planning fires.
        from marathon_planner.agents.detailed_scheduler import _failed_week_indices
        one_past = (START_DATE + timedelta(weeks=WEEKS)).isoformat()

        result = _failed_week_indices([one_past], cfg.plan_start_date, WEEKS)

        assert result == {WEEKS - 1}

    def test_date_two_or_more_weeks_past_plan_end_is_ignored(self, cfg):
        from marathon_planner.agents.detailed_scheduler import _failed_week_indices
        beyond_end = (START_DATE + timedelta(weeks=WEEKS + 1)).isoformat()

        result = _failed_week_indices([beyond_end], cfg.plan_start_date, WEEKS)

        assert result == set()

    def test_invalid_date_string_is_ignored(self, cfg):
        from marathon_planner.agents.detailed_scheduler import _failed_week_indices

        result = _failed_week_indices(["not-a-date"], cfg.plan_start_date, WEEKS)

        assert result == set()


# ---------------------------------------------------------------------------
# Targeted re-planning in detailed_scheduler
# ---------------------------------------------------------------------------

class TestDetailedSchedulerTargetedReplanning:

    def _mock_responses(self, cfg, weeks):
        """Return enough per-week mock responses for a full plan."""
        responses = []
        for i in range(weeks * 3):  # extra buffer for retries
            week_start = cfg.plan_start_date + timedelta(weeks=i % weeks)
            responses.append(MagicMock(content=json.dumps(_make_week_response(week_start))))
        return iter(responses)

    def test_all_weeks_generated_on_first_run(self, cfg):
        """With no existing plan, every week must be sent to the LLM."""
        weeks = WEEKS
        state = GraphState(
            config=cfg,
            approved_envelopes=[_envelope(cfg, weeks)],
        )
        responses = self._mock_responses(cfg, weeks)

        with patch("marathon_planner.agents.detailed_scheduler.ChatGoogleGenerativeAI") as MockLLM:
            MockLLM.return_value.invoke.side_effect = lambda *a, **kw: next(responses)
            from marathon_planner.agents.detailed_scheduler import detailed_scheduler
            detailed_scheduler(state)

        assert MockLLM.return_value.invoke.call_count == weeks

    def test_only_failed_weeks_sent_to_llm_on_retry(self, cfg):
        """On retry, only weeks containing failed dates call the LLM."""
        weeks = WEEKS
        failed_date = (START_DATE + timedelta(days=7)).isoformat()  # week index 1
        existing = _make_full_plan(cfg, weeks)
        existing = existing.model_copy(update={"failed_dates": [failed_date]})

        state = GraphState(
            config=cfg,
            approved_envelopes=[_envelope(cfg, weeks)],
            training_plan=existing,
        )
        week1_start = cfg.plan_start_date + timedelta(weeks=1)
        response = MagicMock(content=json.dumps(_make_week_response(week1_start)))

        with patch("marathon_planner.agents.detailed_scheduler.ChatGoogleGenerativeAI") as MockLLM:
            MockLLM.return_value.invoke.return_value = response
            from marathon_planner.agents.detailed_scheduler import detailed_scheduler
            detailed_scheduler(state)

        assert MockLLM.return_value.invoke.call_count == 1

    def test_unchanged_weeks_kept_from_existing_plan(self, cfg):
        """Weeks without failed dates must contain the original workouts."""
        weeks = WEEKS
        failed_date = (START_DATE + timedelta(days=7)).isoformat()  # week 1 only
        existing = _make_full_plan(cfg, weeks)
        # Mark week-0 workouts distinctively
        week0_workouts = [
            w.model_copy(update={"notes": "original"}) if i < 7 else w
            for i, w in enumerate(existing.workouts)
        ]
        existing = existing.model_copy(update={
            "workouts": week0_workouts,
            "failed_dates": [failed_date],
        })

        state = GraphState(
            config=cfg,
            approved_envelopes=[_envelope(cfg, weeks)],
            training_plan=existing,
        )
        week1_start = cfg.plan_start_date + timedelta(weeks=1)
        response = MagicMock(content=json.dumps(_make_week_response(week1_start)))

        with patch("marathon_planner.agents.detailed_scheduler.ChatGoogleGenerativeAI") as MockLLM:
            MockLLM.return_value.invoke.return_value = response
            from marathon_planner.agents.detailed_scheduler import detailed_scheduler
            result = detailed_scheduler(state)

        week0_result = result.training_plan.workouts[:7]
        assert all(w.notes == "original" for w in week0_result)

    def test_race_day_is_always_replaced_regardless_of_retry(self, cfg):
        """_apply_race_day runs on the final workouts even during a partial retry.

        Uses a race date that lands on the last day of the plan so it appears
        in the generated workouts.
        """
        weeks = WEEKS
        # Last day of the plan (day 83, 0-based) is within the final week
        race_in_plan = START_DATE + timedelta(days=weeks * 7 - 1)
        cfg_with_inner_race = cfg.model_copy(update={
            "race_date": race_in_plan,
            "target_race_type": "half_marathon",
        })
        failed_date = race_in_plan.isoformat()
        existing = _make_full_plan(cfg_with_inner_race, weeks)
        existing = existing.model_copy(update={"failed_dates": [failed_date]})

        state = GraphState(
            config=cfg_with_inner_race,
            approved_envelopes=[_envelope(cfg_with_inner_race, weeks)],
            training_plan=existing,
        )
        # The failed date is in the last week (index weeks-1)
        last_week_start = START_DATE + timedelta(weeks=weeks - 1)
        response = MagicMock(content=json.dumps(_make_week_response(last_week_start)))

        with patch("marathon_planner.agents.detailed_scheduler.ChatGoogleGenerativeAI") as MockLLM:
            MockLLM.return_value.invoke.return_value = response
            from marathon_planner.agents.detailed_scheduler import detailed_scheduler
            result = detailed_scheduler(state)

        race_workouts = [w for w in result.training_plan.workouts if w.date == race_in_plan.isoformat()]
        assert len(race_workouts) == 1
        assert race_workouts[0].workout_type == "Race"


# ---------------------------------------------------------------------------
# Audit failed_dates extraction
# ---------------------------------------------------------------------------

class TestGoldenThreadFailedDates:

    def _state_with_plan(self, cfg, plan: TrainingPlan) -> GraphState:
        miles = [40.0] * plan.weeks
        envelope = VolumeEnvelope(
            strategy_name="Balanced Approach",
            weekly_miles=miles,
            weekly_strength_hours=[0.7] * plan.weeks,
            passed_biomechanical_check=True,
        )
        return GraphState(config=cfg, training_plan=plan, selected_envelope=envelope)

    def test_failed_dates_stored_in_final_plan(self, cfg):
        """Dates returned by the LLM auditor are stored in final_plan.failed_dates."""
        plan = _make_full_plan(cfg, WEEKS)
        state = self._state_with_plan(cfg, plan)
        bad_date = (START_DATE + timedelta(days=6)).isoformat()

        mock_response = MagicMock()
        mock_response.content = json.dumps({
            "audit_passed": False,
            "audit_notes": "Long run on wrong day.",
            "failed_dates": [bad_date],
        })

        with patch("marathon_planner.agents.validators.ChatGoogleGenerativeAI") as MockLLM:
            MockLLM.return_value.invoke.return_value = mock_response
            from marathon_planner.agents.validators import golden_thread_validator
            result = golden_thread_validator(state)

        assert bad_date in result.final_plan.failed_dates

    def test_empty_failed_dates_when_audit_passes(self, cfg):
        """A passing audit returns an empty failed_dates list."""
        plan = _make_full_plan(cfg, WEEKS)
        state = self._state_with_plan(cfg, plan)

        mock_response = MagicMock()
        mock_response.content = json.dumps({
            "audit_passed": True,
            "audit_notes": "All criteria met.",
            "failed_dates": [],
        })

        with patch("marathon_planner.agents.validators.ChatGoogleGenerativeAI") as MockLLM:
            MockLLM.return_value.invoke.return_value = mock_response
            from marathon_planner.agents.validators import golden_thread_validator
            result = golden_thread_validator(state)

        assert result.final_plan.failed_dates == []

    def test_missing_failed_dates_key_defaults_to_empty(self, cfg):
        """Older LLM responses without failed_dates key do not crash."""
        plan = _make_full_plan(cfg, WEEKS)
        state = self._state_with_plan(cfg, plan)

        mock_response = MagicMock()
        mock_response.content = json.dumps({
            "audit_passed": False,
            "audit_notes": "Some issue.",
        })

        with patch("marathon_planner.agents.validators.ChatGoogleGenerativeAI") as MockLLM:
            MockLLM.return_value.invoke.return_value = mock_response
            from marathon_planner.agents.validators import golden_thread_validator
            result = golden_thread_validator(state)

        assert result.final_plan.failed_dates == []


# ---------------------------------------------------------------------------
# _retry_schedule preserves training_plan
# ---------------------------------------------------------------------------

class TestRetrySchedule:

    def test_training_plan_preserved_on_retry(self, cfg):
        """_retry_schedule must not clear training_plan so targeted re-planning works."""
        from marathon_planner.graph import _retry_schedule
        plan = _make_full_plan(cfg, WEEKS)
        audit = plan.model_copy(update={
            "audit_passed": False,
            "audit_notes": "Long run on wrong day.",
            "failed_dates": ["2026-03-13"],
        })
        state = GraphState(config=cfg, training_plan=plan, final_plan=audit)

        result = _retry_schedule(state)

        assert result.training_plan is not None
        assert len(result.training_plan.workouts) == len(plan.workouts)

    def test_failed_dates_copied_from_final_plan_to_training_plan(self, cfg):
        """failed_dates must be forwarded into training_plan so detailed_scheduler sees them."""
        from marathon_planner.graph import _retry_schedule
        plan = _make_full_plan(cfg, WEEKS)
        audit = plan.model_copy(update={
            "audit_passed": False,
            "audit_notes": "Bad spacing.",
            "failed_dates": ["2026-03-13", "2026-03-20"],
        })
        state = GraphState(config=cfg, training_plan=plan, final_plan=audit)

        result = _retry_schedule(state)

        assert result.training_plan.failed_dates == ["2026-03-13", "2026-03-20"]

    def test_failed_dates_not_lost_when_final_plan_cleared(self, cfg):
        """After _retry_schedule, final_plan is None but failed_dates survive in training_plan."""
        from marathon_planner.graph import _retry_schedule
        plan = _make_full_plan(cfg, WEEKS)
        audit = plan.model_copy(update={
            "audit_passed": False,
            "failed_dates": ["2026-03-13"],
        })
        state = GraphState(config=cfg, training_plan=plan, final_plan=audit)

        result = _retry_schedule(state)

        assert result.final_plan is None
        assert "2026-03-13" in result.training_plan.failed_dates

    def test_final_plan_cleared_on_retry(self, cfg):
        """_retry_schedule must clear final_plan so the auditor runs fresh."""
        from marathon_planner.graph import _retry_schedule
        plan = _make_full_plan(cfg, WEEKS)
        audit = plan.model_copy(update={"audit_passed": False, "failed_dates": []})
        state = GraphState(config=cfg, training_plan=plan, final_plan=audit)

        result = _retry_schedule(state)

        assert result.final_plan is None

    def test_retry_count_incremented(self, cfg):
        """_retry_schedule increments retry_count by 1."""
        from marathon_planner.graph import _retry_schedule
        plan = _make_full_plan(cfg, WEEKS)
        state = GraphState(config=cfg, training_plan=plan, retry_count=1)

        result = _retry_schedule(state)

        assert result.retry_count == 2


# ---------------------------------------------------------------------------
# Markdown output
# ---------------------------------------------------------------------------

class TestSaveMarkdown:

    def _state_with_full_plan(self, cfg) -> GraphState:
        plan = _make_full_plan(cfg, WEEKS)
        plan = plan.model_copy(update={"audit_passed": True, "audit_notes": "All good."})
        return GraphState(config=cfg, final_plan=plan)

    def test_markdown_file_is_created(self, cfg):
        from marathon_planner.output import save_markdown
        state = self._state_with_full_plan(cfg)

        with tempfile.TemporaryDirectory() as tmp:
            path = save_markdown(tmp, state)
            assert path.exists()

    def test_markdown_contains_prescribed_paces(self, cfg):
        from marathon_planner.output import save_markdown
        state = self._state_with_full_plan(cfg)

        with tempfile.TemporaryDirectory() as tmp:
            path = save_markdown(tmp, state)
            content = path.read_text()

        assert "Prescribed Training Paces" in content
        assert "Easy" in content

    def test_markdown_contains_runner_vdot(self, cfg):
        from marathon_planner.output import save_markdown
        state = self._state_with_full_plan(cfg)

        with tempfile.TemporaryDirectory() as tmp:
            path = save_markdown(tmp, state)
            content = path.read_text()

        assert str(cfg.vdot) in content

    def test_markdown_contains_race_date(self, cfg):
        from marathon_planner.output import save_markdown
        state = self._state_with_full_plan(cfg)

        with tempfile.TemporaryDirectory() as tmp:
            path = save_markdown(tmp, state)
            content = path.read_text()

        assert str(cfg.race_date) in content

    def test_markdown_contains_all_week_headers(self, cfg):
        from marathon_planner.output import save_markdown
        state = self._state_with_full_plan(cfg)

        with tempfile.TemporaryDirectory() as tmp:
            path = save_markdown(tmp, state)
            content = path.read_text()

        for week_num in range(1, WEEKS + 1):
            assert f"Week {week_num}" in content

    def test_markdown_audit_status_shown(self, cfg):
        from marathon_planner.output import save_markdown
        state = self._state_with_full_plan(cfg)

        with tempfile.TemporaryDirectory() as tmp:
            path = save_markdown(tmp, state)
            content = path.read_text()

        assert "PASSED" in content
