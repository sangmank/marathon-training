"""VDOT calculations and pace derivation.

Based on Jack Daniels' Running Formula. VDOT is a proxy for VO2max that
accounts for running economy and is derived from race performance.
"""

import math


# ---------------------------------------------------------------------------
# VDOT from race result
# ---------------------------------------------------------------------------

_RACE_DISTANCES_METERS = {
    "1500m": 1500,
    "mile": 1609.34,
    "3k": 3000,
    "5k": 5000,
    "10k": 10000,
    "half_marathon": 21097.5,
    "marathon": 42195,
}


def time_str_to_seconds(time_str: str) -> float:
    """Convert 'H:MM:SS' or 'MM:SS' to total seconds."""
    parts = time_str.strip().split(":")
    if len(parts) == 3:
        return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
    if len(parts) == 2:
        return int(parts[0]) * 60 + float(parts[1])
    return float(parts[0])


def seconds_to_pace_str(seconds_per_mile: float) -> str:
    """Convert seconds/mile to 'M:SS/mile' string."""
    minutes = int(seconds_per_mile // 60)
    secs = int(seconds_per_mile % 60)
    return f"{minutes}:{secs:02d}/mile"


def vdot_from_race(distance: str, time_str: str) -> float:
    """Estimate VDOT from a race result.

    Uses the Daniels/Gilbert equation:
        VO2 = -4.60 + 0.182258*(d/t) + 0.000104*(d/t)^2
        %VO2max = 0.8 + 0.1894393*e^(-0.012778*t) + 0.2989558*e^(-0.1932605*t)
        VDOT = VO2 / %VO2max
    where d = meters, t = minutes.
    """
    meters = _RACE_DISTANCES_METERS.get(distance)
    if meters is None:
        raise ValueError(f"Unknown distance '{distance}'. Choose from: {list(_RACE_DISTANCES_METERS)}")

    t_min = time_str_to_seconds(time_str) / 60.0
    velocity = meters / t_min  # m/min

    vo2 = -4.60 + 0.182258 * velocity + 0.000104 * velocity ** 2
    pct_vo2max = (
        0.8
        + 0.1894393 * math.exp(-0.012778 * t_min)
        + 0.2989558 * math.exp(-0.1932605 * t_min)
    )
    return round(vo2 / pct_vo2max, 2)


# ---------------------------------------------------------------------------
# Training paces from VDOT
# ---------------------------------------------------------------------------

def marathon_pace_from_vdot(vdot: float) -> float:
    """Return marathon pace in seconds/mile for a given VDOT."""
    # Empirical approximation: MP ≈ E-pace with slight effort uplift
    return easy_pace_from_vdot(vdot) * 0.93


def easy_pace_from_vdot(vdot: float) -> float:
    """Return easy run pace in seconds/mile (65–79% VO2max)."""
    # Daniels Easy pace: roughly vdot→velocity at ~70% VO2max
    vo2_target = vdot * 0.70
    velocity = _velocity_from_vo2(vo2_target)  # m/min
    meters_per_mile = 1609.34
    return round(meters_per_mile / velocity * 60, 1)  # seconds/mile


def threshold_pace_from_vdot(vdot: float) -> float:
    """Return threshold (tempo) pace in seconds/mile (~88% VO2max)."""
    vo2_target = vdot * 0.88
    velocity = _velocity_from_vo2(vo2_target)
    return round(1609.34 / velocity * 60, 1)


def interval_pace_from_vdot(vdot: float) -> float:
    """Return interval/repetition pace in seconds/mile (~98% VO2max)."""
    vo2_target = vdot * 0.98
    velocity = _velocity_from_vo2(vo2_target)
    return round(1609.34 / velocity * 60, 1)


def long_run_pace_from_vdot(vdot: float) -> float:
    """Return long run pace in seconds/mile (60–75% VO2max, ~easy+15%)."""
    return easy_pace_from_vdot(vdot) * 1.10


def _velocity_from_vo2(vo2: float) -> float:
    """Invert the Daniels VO2-velocity equation: VO2 = -4.60 + 0.182258*v + 0.000104*v^2."""
    # Quadratic: 0.000104*v^2 + 0.182258*v - (VO2 + 4.60) = 0
    a = 0.000104
    b = 0.182258
    c = -(vo2 + 4.60)
    discriminant = b ** 2 - 4 * a * c
    return (-b + math.sqrt(discriminant)) / (2 * a)


_RACE_DISTANCES_MILES: dict[str, float] = {
    "5k": 3.1,
    "10k": 6.2,
    "half_marathon": 13.1,
    "marathon": 26.2,
}


def target_pace_per_mile(target_pace_str: str, race_type: str) -> str:
    """Convert a goal finish time (H:MM:SS) to per-mile pace for the given race type."""
    total_seconds = time_str_to_seconds(target_pace_str)
    miles = _RACE_DISTANCES_MILES.get(race_type, 26.2)
    return seconds_to_pace_str(total_seconds / miles)


def training_paces(vdot: float) -> dict[str, str]:
    """Return all training paces as human-readable strings."""
    return {
        "easy": seconds_to_pace_str(easy_pace_from_vdot(vdot)),
        "long_run": seconds_to_pace_str(long_run_pace_from_vdot(vdot)),
        "marathon_pace": seconds_to_pace_str(marathon_pace_from_vdot(vdot)),
        "threshold": seconds_to_pace_str(threshold_pace_from_vdot(vdot)),
        "interval": seconds_to_pace_str(interval_pace_from_vdot(vdot)),
    }


def age_grade_vdot(vdot: float, age: int, gender: str) -> float:
    """Apply a simple age-grading correction to VDOT.

    Uses WMA age-grading factors (approximate linear model).
    Peak performance assumed at age 27 for men, 28 for women.
    """
    peak_age = 27 if gender == "male" else 28
    if age <= peak_age:
        return vdot

    # Roughly 1% decline per year after peak (simplified)
    decline_rate = 0.010
    years_past_peak = age - peak_age
    factor = max(0.5, 1.0 - decline_rate * years_past_peak)
    return round(vdot * factor, 2)
