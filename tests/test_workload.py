"""Unit tests for workload / ACWR calculations."""

import pytest

from marathon_planner.tools.workload import (
    add_cutback_weeks,
    build_volume_envelope,
    check_acwr_safety,
    compute_acwr,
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
