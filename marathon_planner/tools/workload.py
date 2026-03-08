"""Workload math: ACWR calculation and volume progression utilities."""

from __future__ import annotations

import statistics


# ---------------------------------------------------------------------------
# Acute:Chronic Workload Ratio (ACWR)
# ---------------------------------------------------------------------------

def compute_acwr(weekly_miles: list[float], acute_weeks: int = 1, chronic_weeks: int = 4) -> list[float]:
    """Compute ACWR for each week in the training plan.

    ACWR = acute_load / chronic_load
    - Acute load  = average of the last `acute_weeks` weeks
    - Chronic load = average of the last `chronic_weeks` weeks

    A ratio between 0.8–1.3 is considered the "sweet spot."
    >1.5 is high-risk for overuse injury.

    Args:
        weekly_miles: List of weekly mileage values (week 0 = first week).
        acute_weeks:  Rolling window for acute load (default: 1 week).
        chronic_weeks: Rolling window for chronic load (default: 4 weeks).

    Returns:
        List of ACWR values, one per week. Early weeks with insufficient
        history receive a conservative 1.0.
    """
    acwr_values: list[float] = []
    for i, _ in enumerate(weekly_miles):
        if i < chronic_weeks - 1:
            # Not enough history — treat as neutral
            acwr_values.append(1.0)
            continue

        acute_window = weekly_miles[max(0, i - acute_weeks + 1) : i + 1]
        chronic_window = weekly_miles[max(0, i - chronic_weeks + 1) : i + 1]

        acute_load = statistics.mean(acute_window)
        chronic_load = statistics.mean(chronic_window)

        acwr = acute_load / chronic_load if chronic_load > 0 else 1.0
        acwr_values.append(round(acwr, 3))

    return acwr_values


def check_acwr_safety(
    acwr_values: list[float],
    injury_risk_tolerance: str,
) -> tuple[bool, str]:
    """Validate ACWR values against injury risk tolerance.

    Args:
        acwr_values: Precomputed ACWR per week.
        injury_risk_tolerance: "low" | "medium" | "high"

    Returns:
        (passed: bool, critique: str)
    """
    thresholds = {
        "low": 1.2,
        "medium": 1.35,
        "high": 1.5,
    }
    limit = thresholds.get(injury_risk_tolerance, 1.35)

    violations = [
        (week + 1, val)
        for week, val in enumerate(acwr_values)
        if val > limit
    ]

    if not violations:
        return True, "ACWR within safe limits for all weeks."

    details = ", ".join(f"Week {w}: {v:.2f}" for w, v in violations)
    return False, f"ACWR exceeds {limit} (tolerance: {injury_risk_tolerance}) in: {details}"


# ---------------------------------------------------------------------------
# Volume progression helpers
# ---------------------------------------------------------------------------

def build_volume_envelope(
    weeks: int,
    peak_weekly_miles: float,
    taper_weeks: int = 3,
    build_rate: float = 0.10,
    start_miles: float | None = None,
) -> list[float]:
    """Generate a weekly mileage progression curve.

    Follows the classic pyramid model:
      - Build phase: +build_rate% per week until peak
      - Peak week(s): 1 week at full peak
      - Taper: progressive reduction toward race week

    Args:
        weeks: Total number of training weeks.
        peak_weekly_miles: Maximum mileage at peak.
        taper_weeks: Number of weeks to taper.
        build_rate: Week-over-week increase during build (0.10 = 10%).
        start_miles: Starting mileage (defaults to ~50% of peak).

    Returns:
        List of weekly mileage values (length == weeks).
    """
    if start_miles is None:
        start_miles = peak_weekly_miles * 0.50

    build_weeks = weeks - taper_weeks - 1  # -1 for the peak week

    # Build phase: geometric progression toward peak
    miles: list[float] = []
    current = start_miles
    for _ in range(build_weeks):
        miles.append(round(current, 1))
        current = min(current * (1 + build_rate), peak_weekly_miles)

    # Peak week
    miles.append(round(peak_weekly_miles, 1))

    # Taper: reduce by ~20-25% each taper week
    taper_factors = [0.85, 0.70, 0.55][:taper_weeks]
    for factor in taper_factors:
        miles.append(round(peak_weekly_miles * factor, 1))

    # Pad or trim to exact `weeks` length
    miles = miles[:weeks]
    while len(miles) < weeks:
        miles.append(miles[-1] if miles else start_miles)

    return miles


def add_cutback_weeks(weekly_miles: list[float], every_n: int = 4) -> list[float]:
    """Insert cutback weeks (reduce by 20%) every N weeks.

    Standard Pfitzinger approach: every 4th week is a recovery week.
    """
    result = list(weekly_miles)
    for i in range(every_n - 1, len(result), every_n):
        result[i] = round(result[i] * 0.80, 1)
    return result


def enforce_weekly_increase_limit(
    weekly_miles: list[float],
    limit: float = 0.10,
    peak_weekly_miles: float | None = None,
) -> list[float]:
    """Cap week-over-week increases at `limit`.

    The cap only applies once a week's mileage exceeds half of the goal
    `peak_weekly_miles`.  Below that threshold increases are uncapped so the
    early build phase is not artificially slowed.  If `peak_weekly_miles` is
    None the cap applies unconditionally (original behaviour).

    After a down week or streak the cap is relative to the last pre-down-streak
    week so that recovery from a cutback week isn't artificially constrained.

    Args:
        weekly_miles: Input mileage sequence.
        limit: Maximum fractional increase per week (default 0.10 = 10%).
        peak_weekly_miles: Goal peak mileage for the plan. Cap is active only
            above peak_weekly_miles / 2. Pass None to always enforce the cap.

    Returns:
        New list with increases capped; decreases are never modified.
    """
    if len(weekly_miles) <= 1:
        return list(weekly_miles)

    threshold = (peak_weekly_miles / 2.0) if peak_weekly_miles is not None else None

    result = [weekly_miles[0]]
    last_non_down = weekly_miles[0]

    for i in range(1, len(weekly_miles)):
        prev = result[i - 1]
        current = weekly_miles[i]
        prev_was_down = i >= 2 and result[i - 1] < result[i - 2]

        if current < prev:
            # Down week — pass through uncapped; anchor last_non_down on the first drop
            if not prev_was_down:
                last_non_down = prev
            result.append(round(current, 1))
        else:
            # Up or flat week — apply cap only above the threshold
            if threshold is None or current > threshold:
                reference = last_non_down if prev_was_down else prev
                capped = min(current, round(reference * (1 + limit), 1))
            else:
                capped = round(current, 1)
            result.append(capped)
            last_non_down = capped

    return result
