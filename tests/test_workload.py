"""Unit tests for workload / ACWR calculations."""

import pytest

from marathon_planner.tools.workload import (
    add_cutback_weeks,
    build_volume_envelope,
    check_acwr_safety,
    compute_acwr,
    enforce_weekly_increase_limit,
)


class TestComputeACWR:
    def test_stable_load_near_one(self):
        miles = [40.0] * 8
        acwr = compute_acwr(miles)
        # Stable load → ACWR ≈ 1.0 for all weeks with history
        for val in acwr[3:]:
            assert 0.95 < val < 1.05

    def test_big_spike_raises_acwr(self):
        miles = [30.0, 30.0, 30.0, 30.0, 60.0]
        acwr = compute_acwr(miles)
        # Last week jumped from 30→60, ACWR should be well above 1.0
        assert acwr[-1] > 1.2

    def test_output_length_matches_input(self):
        miles = [35.0] * 10
        acwr = compute_acwr(miles)
        assert len(acwr) == len(miles)


class TestCheckACWRSafety:
    def test_safe_plan(self):
        acwr = [1.0, 1.05, 1.08, 1.1, 1.0, 0.95, 0.85]
        passed, _ = check_acwr_safety(acwr, "low")
        assert passed

    def test_unsafe_high_risk(self):
        acwr = [1.0, 1.6, 1.0]
        passed, critique = check_acwr_safety(acwr, "high")
        assert not passed
        assert "Week 2" in critique

    def test_medium_tolerance(self):
        acwr = [1.0, 1.4, 1.0]
        passed, _ = check_acwr_safety(acwr, "medium")
        assert not passed  # 1.4 > 1.35 threshold for medium

    def test_low_tolerance_strict(self):
        acwr = [1.0, 1.25, 1.0]
        passed, _ = check_acwr_safety(acwr, "low")
        assert not passed  # 1.25 > 1.2 threshold for low


class TestBuildVolumeEnvelope:
    def test_correct_length(self):
        envelope = build_volume_envelope(weeks=16, peak_weekly_miles=50)
        assert len(envelope) == 16

    def test_peak_is_reached(self):
        envelope = build_volume_envelope(weeks=16, peak_weekly_miles=50)
        assert max(envelope) == pytest.approx(50.0, abs=1.0)

    def test_taper_decreases_at_end(self):
        envelope = build_volume_envelope(weeks=16, peak_weekly_miles=50, taper_weeks=3)
        # Last 3 weeks should be below peak
        assert all(v < 50 for v in envelope[-3:])

    def test_progression_is_positive(self):
        envelope = build_volume_envelope(weeks=12, peak_weekly_miles=40)
        # First week should be less than the last build week
        assert envelope[0] < envelope[-4]


class TestAddCutbackWeeks:
    def test_every_4th_reduced(self):
        miles = [40.0] * 12
        result = add_cutback_weeks(miles, every_n=4)
        # Weeks 4, 8, 12 (index 3, 7, 11) should be reduced
        assert result[3] == pytest.approx(32.0)
        assert result[7] == pytest.approx(32.0)

    def test_non_cutback_weeks_unchanged(self):
        miles = [40.0] * 8
        result = add_cutback_weeks(miles, every_n=4)
        assert result[0] == 40.0
        assert result[1] == 40.0


class TestEnforceWeeklyIncreaseLimit:
    def test_single_week_returned_unchanged(self):
        # Arrange
        miles = [30.0]
        # Act
        result = enforce_weekly_increase_limit(miles)
        # Assert
        assert result == [30.0]

    def test_increase_within_limit_not_capped(self):
        # Arrange: 10% increase exactly — should pass through
        miles = [30.0, 33.0]
        # Act
        result = enforce_weekly_increase_limit(miles, limit=0.10)
        # Assert
        assert result[1] == pytest.approx(33.0)

    def test_increase_above_limit_is_capped(self):
        # Arrange: 20% jump — should be capped at 10%
        miles = [30.0, 36.0]
        # Act
        result = enforce_weekly_increase_limit(miles, limit=0.10)
        # Assert
        assert result[1] == pytest.approx(33.0)

    def test_decrease_is_never_capped(self):
        # Arrange: down week
        miles = [40.0, 30.0]
        # Act
        result = enforce_weekly_increase_limit(miles)
        # Assert
        assert result[1] == pytest.approx(30.0)

    def test_post_down_week_cap_uses_pre_down_reference(self):
        # Arrange: build, then down week, then big jump up
        # Without exception: cap = 28 * 1.10 = 30.8
        # With exception: cap = 36.3 * 1.10 = 39.9
        miles = [30.0, 33.0, 36.3, 28.0, 50.0]
        # Act
        result = enforce_weekly_increase_limit(miles, limit=0.10)
        # Assert: week 4 capped at 36.3 * 1.10 = 39.9, not 28 * 1.10
        assert result[4] == pytest.approx(39.9)

    def test_post_down_streak_cap_uses_pre_streak_reference(self):
        # Arrange: build, two consecutive down weeks, then big jump
        # Pre-streak reference = 36.3; cap = 36.3 * 1.10 = 39.9
        miles = [30.0, 33.0, 36.3, 28.0, 22.0, 50.0]
        # Act
        result = enforce_weekly_increase_limit(miles, limit=0.10)
        # Assert: week 5 capped at pre-streak 36.3 * 1.10, not 22 * 1.10
        assert result[5] == pytest.approx(39.9)

    def test_normal_build_after_up_week_uses_prev_as_reference(self):
        # Arrange: two consecutive up weeks, second capped relative to first
        miles = [30.0, 33.0, 50.0]
        # Act
        result = enforce_weekly_increase_limit(miles, limit=0.10)
        # Assert: week 2 capped at 33 * 1.10 = 36.3
        assert result[2] == pytest.approx(36.3)

    def test_output_length_matches_input(self):
        # Arrange
        miles = [30.0, 40.0, 25.0, 50.0, 35.0, 60.0]
        # Act
        result = enforce_weekly_increase_limit(miles)
        # Assert
        assert len(result) == len(miles)

    def test_consecutive_down_weeks_second_does_not_change_anchor(self):
        # Arrange: three down weeks; pre-streak anchor set on first drop
        miles = [40.0, 30.0, 20.0, 10.0, 50.0]
        # Act
        result = enforce_weekly_increase_limit(miles, limit=0.10)
        # Assert: after 3 down weeks anchor = 40.0, cap = 40.0 * 1.10 = 44.0
        assert result[4] == pytest.approx(44.0)

    def test_below_half_peak_increase_not_capped(self):
        # Arrange: peak=60, threshold=30; week jumps from 20 to 28 (40% increase)
        # 28 <= 30, so cap should NOT apply
        miles = [20.0, 28.0]
        # Act
        result = enforce_weekly_increase_limit(miles, limit=0.10, peak_weekly_miles=60.0)
        # Assert: 28 passes through uncapped
        assert result[1] == pytest.approx(28.0)

    def test_above_half_peak_increase_is_capped(self):
        # Arrange: peak=60, threshold=30; week jumps from 30 to 45 (50% increase)
        # 45 > 30, so cap applies: 30 * 1.10 = 33
        miles = [30.0, 45.0]
        # Act
        result = enforce_weekly_increase_limit(miles, limit=0.10, peak_weekly_miles=60.0)
        # Assert: capped at 33
        assert result[1] == pytest.approx(33.0)

    def test_exactly_at_half_peak_not_capped(self):
        # Arrange: peak=60, threshold=30; current == 30 exactly (not strictly above)
        miles = [20.0, 30.0]
        # Act
        result = enforce_weekly_increase_limit(miles, limit=0.10, peak_weekly_miles=60.0)
        # Assert: 30 == threshold, cap does NOT apply
        assert result[1] == pytest.approx(30.0)

    def test_no_peak_always_caps(self):
        # Arrange: peak_weekly_miles=None → cap always active
        miles = [30.0, 60.0]
        # Act
        result = enforce_weekly_increase_limit(miles, limit=0.10, peak_weekly_miles=None)
        # Assert: capped at 33
        assert result[1] == pytest.approx(33.0)
