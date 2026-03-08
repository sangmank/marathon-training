## Multi-Agent Marathon Architect

### Pipeline Overview

Six LLM-backed agents run in a sequential, self-correcting pipeline orchestrated by LangGraph. Each agent writes its output to a JSON file; validators can route state back to an earlier node for targeted retries.

```
Strategy Proposer → Philosophy Validator ──(retry loop)──▶ Envelope Architect
    → Biomechanical Validator ──(retry loop)──▶ Detailed Scheduler
        → Golden Thread Validator ──(retry loop)──▶ [END]
```

---

### Agent 1 — Strategy Proposer

* **Role**: Scenario Generator.
* **Responsibility**: Based on `vdot` and `injury_risk_tolerance`, generates three distinct training philosophies:
  1. **Aerobic Monster** — high volume, lower intensity.
  2. **Speed Specialist** — lower volume, high threshold/interval density.
  3. **Balanced Approach** — Pfitzinger / Jack Daniels-style periodization.
* **Output**: A list of `CandidateStrategy` objects, each carrying `peak_weekly_miles`, `taper_weeks`, and an `intensity_distribution` dict.

---

### Agent 2 — Philosophy Validator

* **Role**: Theory Gatekeeper.
* **Responsibility**: Filters strategies using both deterministic rules and an LLM secondary check. A strategy passes only if **both** approve it.

**Deterministic rules (no LLM needed):**

| Rule | Condition | Action |
|---|---|---|
| Intensity cap | `injury_risk_tolerance == "low"` and `threshold + interval > 25%` | Reject |
| Timeline check | `weeks_to_race < 12` and strategy is "Aerobic Monster" | Reject |
| Hour-budget ceiling | `peak_weekly_miles > weekly_max_total_hours × 8` | Reject |

If all strategies are rejected, a `retry_strategy` loop re-runs the Strategy Proposer (up to `max_retries` times).

---

### Agent 3 — Envelope Architect

* **Role**: Volume Modeler.
* **Responsibility**: LLM-based agent that generates a week-by-week mileage curve and strength-hour allocation for each approved strategy. Reads `agent_documents` for context (e.g. post-race recovery need, coach philosophy).

**LLM guidance embedded in system prompt:**
- Build phase: ≤ 10% volume increase per week.
- Cutback weeks: every 4th week at ~80% of the prior week.
- Taper: final `taper_weeks` weeks at 85% → 70% → 55% of peak.
- Recovery start: if context indicates post-race recovery, begin at 25–35% of peak for 2–4 weeks before building.
- Strength hours inversely proportional to run volume (1.5 h/wk at low mileage → 0.5 h at peak).

**Deterministic post-processing (after LLM output):**

`enforce_weekly_increase_limit()` is applied to every envelope's `weekly_miles`:
- Caps week-over-week increases at 10%, **but only once weekly mileage exceeds half of the strategy's `peak_weekly_miles`** — below that threshold the early build phase is uncapped.
- After a down week or streak, the cap is relative to the last pre-down-streak week, so a cutback week does not artificially suppress the next build week.

* **Output**: A list of `VolumeEnvelope` objects.

---

### Agent 4 — Biomechanical Validator

* **Role**: Overuse Prevention (deterministic, no LLM).
* **Responsibility**: Computes the **Acute:Chronic Workload Ratio (ACWR)** for each envelope and checks it against `injury_risk_tolerance`.

| Tolerance | ACWR threshold |
|---|---|
| `low` | 1.20 |
| `medium` | 1.35 |
| `high` | 1.50 |

Envelopes that exceed the threshold are flagged; if none pass, a `retry_envelope` loop re-runs the Envelope Architect. As a soft fallback, the Detailed Scheduler accepts any envelope when all fail.

---

### Agent 5 — Detailed Scheduler

* **Role**: Workout Synthesizer.
* **Responsibility**: Converts the best-surviving envelope into daily workouts. "Best" = biomechanically approved envelope with the highest average weekly mileage.

**LLM scheduling constraints (system prompt rules):**
1. Long Run on `preferred_long_run_day`.
2. **Hard-day spacing**: at least 2 easy days between any two hard days (Threshold / Interval / Tempo / Long Run).
3. **Cross-week boundary**: the previous week's final 2 days are passed as context so spacing is respected across the Monday boundary.
4. At least one full Rest day per week.
5. Strength sessions on Easy or Rest days only.
6. Race week: the race date slot is set to Rest; no hard days in the 2 days before the race.

**Deterministic post-processing:**
- `day_of_week` is always recomputed from the ISO date (never trusted from LLM output).
- Race date is replaced with a `Race` workout entry regardless of what the LLM produced.

**Retry behaviour:**
- Each week is attempted up to 3 times; parse/validation errors are fed back to the LLM.
- Audit feedback from the Golden Thread Validator is injected into the system prompt on retry.
- **Targeted re-planning**: if the Golden Thread Validator returns `failed_dates`, only the weeks containing those dates are regenerated; all other weeks are kept unchanged.

---

### Agent 6 — Golden Thread Validator

* **Role**: Final QA Auditor.
* **Responsibility**: LLM-based audit of the complete training plan against the original config.

**Audit checklist:**
1. Does peak weekly mileage in the plan match the approved envelope peak?
2. Are there at least 2 easy/rest days between any two hard days?
3. Is every Long Run on `preferred_long_run_day`?
4. Is the taper the correct duration and progressively reducing?
5. Do pace targets match the runner's VDOT-derived training paces?

**Output:** `audit_passed` (bool), `audit_notes` (human-readable summary), `failed_dates` (list of ISO date strings for every problematic day).

If the audit fails and `retry_count < max_retries`, state is routed to a `retry_schedule` node which copies `failed_dates` and `audit_notes` into `training_plan` before clearing `final_plan`, then re-runs the Detailed Scheduler for only the affected weeks. If max retries are exhausted the plan is accepted with a `[WARN]` log line.

---

## Technical Architecture

### Tech Stack

| Concern | Technology |
|---|---|
| Orchestration | `LangGraph` — stateful graph with cyclic retry loops |
| LLM Backend | `Google Gemini` via `langchain-google-genai`. Default model: `gemini-3-flash-preview` (override with `GEMINI_MODEL` env var; API key: `GOOGLE_API_KEY`) |
| Data Validation | `Pydantic v2` — all state transitions validated at schema boundaries |
| Dependency Management | `Poetry` |
| Testing | `pytest` — all LLM calls mocked; no API key needed for the test suite |

### Module Structure

```text
marathon_planner/
├── agents/
│   ├── strategy_proposer.py      # Agent 1
│   ├── validators.py             # Agents 2, 4, 6 (Philosophy / Biomechanical / Golden Thread)
│   ├── envelope_architect.py     # Agent 3 (LLM-based volume planner)
│   └── detailed_scheduler.py    # Agent 5
├── schemas/
│   ├── config.py                 # RunnerConfig — validated runner inputs
│   ├── state.py                  # GraphState, CandidateStrategy, VolumeEnvelope,
│   │                             #   DailyWorkout, TrainingPlan
│   └── documents.py              # AgentDocuments — per-agent context injection
├── tools/
│   ├── vdot.py                   # VDOT lookup table → training paces
│   └── workload.py               # ACWR, build_volume_envelope, add_cutback_weeks,
│                                 #   enforce_weekly_increase_limit
├── graph.py                      # LangGraph pipeline: build_graph(), run_pipeline()
└── output.py                     # create_run_dir(), save_json(), save_markdown()

tests/
├── test_vdot.py
├── test_workload.py              # ACWR, volume helpers, increase-limit enforcement
├── test_graph_flow.py            # Agent unit tests (LLM mocked)
└── test_new_features.py          # Race day, targeted re-planning, markdown output, etc.
```

### Loop Detection & Observability

Every LangGraph node is wrapped by `_wrap()` in `graph.py`, which provides:
- **Visit counter**: raises `RuntimeError` if any node is visited more than 10 times (catches infinite loops).
- **Timing**: prints `START`/`DONE` with elapsed seconds for each node.
- **Intermediate saves**: writes the relevant JSON file to the run directory after each substantive node.

### Validation Loop (Self-Correction)

Three independent retry loops exist in the pipeline:

| Loop | Trigger | Re-runs |
|---|---|---|
| `retry_strategy` | Philosophy Validator rejects all strategies | Strategy Proposer |
| `retry_envelope` | Biomechanical Validator rejects all envelopes | Envelope Architect |
| `retry_schedule` | Golden Thread Validator audit fails | Detailed Scheduler (targeted weeks only) |

All loops share a single `retry_count` / `max_retries` counter on the state.

### Key Deterministic Constraints

These constraints are enforced in code regardless of LLM output:

| Constraint | Where enforced |
|---|---|
| `day_of_week` always matches the ISO date | `detailed_scheduler._generate_week()` |
| Race date is always a `Race` workout | `detailed_scheduler._apply_race_day()` |
| Weekly mileage increase capped at 10% (above half-peak threshold) | `workload.enforce_weekly_increase_limit()` |
| Post-down-week recovery not double-penalised | `workload.enforce_weekly_increase_limit()` |
| ACWR within tolerance | `workload.check_acwr_safety()` |
