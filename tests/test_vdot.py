"""Unit tests for VDOT calculations."""

import pytest

from marathon_planner.tools.vdot import (
    age_grade_vdot,
    interval_pace_from_vdot,
    marathon_pace_from_vdot,
    threshold_pace_from_vdot,
    time_str_to_seconds,
    training_paces,
    vdot_from_race,
)


class TestTimeStrToSeconds:
    def test_hhmmss(self):
        assert time_str_to_seconds("1:30:00") == 5400

    def test_mmss(self):
        assert time_str_to_seconds("25:00") == 1500

    def test_seconds_only(self):
        assert time_str_to_seconds("90") == pytest.approx(90.0)


class TestVdotFromRace:
    def test_marathon_sub3(self):
        # ~2:59 marathon → VDOT ~54
        vdot = vdot_from_race("marathon", "2:59:00")
        assert 50 < vdot < 60

    def test_half_marathon(self):
        # 1:25 HM → VDOT ~58
        vdot = vdot_from_race("half_marathon", "1:25:00")
        assert 52 < vdot < 65

    def test_5k(self):
        vdot = vdot_from_race("5k", "20:00")
        assert 40 < vdot < 50

    def test_invalid_distance(self):
        with pytest.raises(ValueError, match="Unknown distance"):
            vdot_from_race("100m", "0:10:00")


class TestTrainingPaces:
    def test_pace_ordering(self):
        """Interval pace must be faster than threshold, which is faster than easy."""
        from marathon_planner.tools.vdot import (
            easy_pace_from_vdot,
            interval_pace_from_vdot,
            threshold_pace_from_vdot,
        )
        vdot = 50.0
        easy = easy_pace_from_vdot(vdot)
        threshold = threshold_pace_from_vdot(vdot)
        interval = interval_pace_from_vdot(vdot)

        # Faster = fewer seconds/mile
        assert interval < threshold < easy

    def test_training_paces_keys(self):
        paces = training_paces(50.0)
        assert set(paces.keys()) == {"easy", "long_run", "marathon_pace", "threshold", "interval"}

    def test_paces_are_strings(self):
        paces = training_paces(50.0)
        for key, val in paces.items():
            assert isinstance(val, str), f"Pace '{key}' should be a string"
            assert "/mile" in val


class TestAgeGradeVdot:
    def test_young_runner_unchanged(self):
        assert age_grade_vdot(50.0, 25, "male") == 50.0

    def test_older_runner_reduced(self):
        result = age_grade_vdot(50.0, 50, "male")
        assert result < 50.0

    def test_floor_at_half(self):
        result = age_grade_vdot(50.0, 100, "male")
        assert result >= 25.0  # 50% floor
