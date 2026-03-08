# Marathon Training Plan Generator

A multi-agent system that generates personalised marathon (and shorter-race) training plans using [LangGraph](https://github.com/langchain-ai/langgraph) and Google Gemini.

## How it works

Six specialised agents collaborate in a validate-and-refine pipeline:

```
Strategy Proposer → Philosophy Validator → Envelope Architect
    → Biomechanical Validator → Detailed Scheduler → Golden Thread Validator
```

1. **Strategy Proposer** — generates three candidate training philosophies (Aerobic Monster, Speed Specialist, Balanced Approach).
2. **Philosophy Validator** — rejects strategies that are unsafe for the runner's risk tolerance or timeline using deterministic rules plus an LLM check.
3. **Envelope Architect** — LLM-based agent that builds week-by-week mileage curves for surviving strategies, respecting cutback weeks, taper, and any recovery context supplied via documents. A deterministic post-processor caps week-over-week increases at 10% (active only once mileage exceeds half the strategy's peak, so early build phases are uncapped). After a down/cutback week the cap resets to the pre-down reference so recovery isn't double-penalised.
4. **Biomechanical Validator** — rejects envelopes whose Acute:Chronic Workload Ratio (ACWR) exceeds the runner's injury risk tolerance.
5. **Detailed Scheduler** — converts the winning envelope into a daily workout schedule. Enforces hard-day spacing (≥ 2 easy days between hard sessions), respects the week boundary, places long runs on the preferred day, and injects a deterministic Race entry on race day.
6. **Golden Thread Validator** — audits the final plan and returns a list of problem dates. On failure, only the affected weeks are regenerated (targeted re-planning).

Each run creates a timestamped output directory with one JSON file per pipeline stage plus a human-readable `training_plan.md`.

See [AGENTS.md](AGENTS.md) for a detailed description of each agent, the retry loops, and all deterministic constraints.

---

## Installation

```bash
# Requires Python 3.10+
pip install poetry          # if not already installed
poetry install
```

Set your Gemini API key:

```bash
export GOOGLE_API_KEY="your-key-here"
```

Optionally override the Gemini model (default: `gemini-3-flash-preview`):

```bash
export GEMINI_MODEL="gemini-1.5-pro"
```

---

## Usage

### 1. Quick start (built-in example config)

```bash
poetry run marathon-planner
```

Generates a plan for a 35-year-old male, VDOT 50, targeting a 3:30 marathon.

---

### 2. Custom runner config (JSON file)

Create `my_config.json`:

```json
{
  "age": 42,
  "gender": "female",
  "injury_risk_tolerance": "low",
  "race_date": "2026-10-04",
  "target_race_type": "marathon",
  "target_pace": "4:00:00",
  "preferred_long_run_day": "Saturday",
  "weekly_max_total_hours": 8.0,
  "latest_results": [
    {"distance": "half_marathon", "time": "1:58:00"},
    {"distance": "10k", "time": "55:00"}
  ]
}
```

`vdot` is computed automatically from `latest_results` (the best result wins). You can still supply it explicitly if you know your score.

Run:

```bash
poetry run marathon-planner my_config.json
```

---

### 3. Passing extra context files (simple)

Use `--context` to inject any `.md` or `.txt` file as global context for all agents. Repeat the flag to add multiple files.

```bash
# Single context file
poetry run marathon-planner my_config.json --context my_notes.md

# Multiple files
poetry run marathon-planner my_config.json \
  --context injury_history.md \
  --context race_course_profile.md
```

---

### 4. Fine-grained per-agent documents (advanced)

`--docs` takes a JSON file that routes documents to specific agents.

#### Agent document keys

| Key | Agent it feeds |
|---|---|
| `global_docs` | Every agent (same as `--context`) |
| `strategy_proposer` | Strategy Proposer |
| `philosophy_validator` | Philosophy Validator |
| `envelope_architect` | Envelope Architect (volume planner) |
| `detailed_scheduler` | Detailed Scheduler (every week) |
| `golden_thread_validator` | Golden Thread Validator |

#### Example: course-aware strategy + scheduling constraints

`my_docs.json`:
```json
{
  "strategy_proposer": [
    {
      "path": "docs/race_profile.md",
      "description": "Target race course profile"
    }
  ],
  "envelope_architect": [
    {
      "text": "Runner just finished a marathon 3 weeks ago. Start the first 3 weeks at 25–30% of peak mileage for recovery before building.",
      "description": "Post-race recovery context"
    }
  ],
  "detailed_scheduler": [
    {
      "text": "Hard workouts must not be scheduled on Wednesdays (work travel) or Sundays (family).",
      "description": "Weekly scheduling constraints"
    },
    {
      "path": "docs/gym_equipment.md",
      "description": "Available gym equipment for strength sessions"
    }
  ]
}
```

```bash
poetry run marathon-planner my_config.json --docs my_docs.json
```

#### Example: injury history shapes validation + global coach notes

```json
{
  "global_docs": [
    {
      "path": "docs/coach_notes.md",
      "description": "Coach's standing instructions"
    }
  ],
  "philosophy_validator": [
    {
      "text": "Runner has a history of left IT band issues. Reject any strategy that exceeds 10% week-over-week mileage increase.",
      "description": "Injury constraint"
    }
  ],
  "golden_thread_validator": [
    {
      "text": "This is a hilly course. Verify the plan includes at least 2 hill sessions in the final 6 weeks.",
      "description": "Race-specific audit rule"
    }
  ]
}
```

#### Example: inline text only, no files needed

```json
{
  "strategy_proposer": [
    {
      "text": "The runner responds better to lower-intensity, higher-volume training. Prefer the aerobic base approach.",
      "description": "Training preference"
    }
  ],
  "detailed_scheduler": [
    {
      "text": "Long runs must be on Saturday, not Sunday. Track sessions on Tuesday only.",
      "description": "Scheduling constraints"
    }
  ]
}
```

```bash
poetry run marathon-planner my_config.json --docs my_docs.json
```

`--context` and `--docs` can be combined; `--context` files are merged into `global_docs` on top of whatever `--docs` provides. All injected file contents are embedded verbatim in `00_input_documents.json` for auditing.

---

### 5. Python API

```python
from marathon_planner.graph import run_pipeline

config = {
    "age": 28,
    "gender": "male",
    "vdot": 58.0,
    "injury_risk_tolerance": "high",
    "race_date": "2026-11-01",
    "target_race_type": "marathon",
    "target_pace": "2:55:00",
    "preferred_long_run_day": "Sunday",
    "weekly_max_total_hours": 14.0,
}

state = run_pipeline(config)
plan = state.final_plan
print(f"Strategy: {plan.strategy_name}, Weeks: {plan.weeks}")
for workout in plan.workouts[:7]:
    print(workout.date, workout.workout_type, workout.description)
```

---

### 6. Python API with documents

```python
from marathon_planner.graph import run_pipeline

config = { ... }  # same as above

documents = {
    "global_docs": [
        {"path": "docs/pfitzinger_notes.md", "description": "Pfitzinger training philosophy"}
    ],
    "envelope_architect": [
        {"text": "Runner completed Boston 4 weeks ago. Begin with a 3-week recovery block at 25% of peak."}
    ],
    "strategy_proposer": [
        {"text": "The runner has completed 3 marathons. Prioritise race-specific fitness over base building."}
    ],
    "detailed_scheduler": [
        {"path": "docs/strength_program.md", "description": "Preferred strength exercises"}
    ],
}

state = run_pipeline(config, documents_dict=documents)
```

---

### 7. Inspecting intermediate outputs

Every run produces a directory under `output/run_YYYYMMDD_HHMMSS/`:

```
output/run_20260307_143022/
├── 00_input_config.json          # Runner config (validated)
├── 00_input_documents.json       # Documents with file contents embedded (if provided)
├── 01_candidate_strategies.json  # 3 strategies from Strategy Proposer
├── 02_validated_strategies.json  # After Philosophy Validator (approved flag set)
├── 03_volume_envelopes.json      # Weekly mileage curves (10% cap enforced)
├── 04_approved_envelopes.json    # After Biomechanical Validator (ACWR values added)
├── 05_training_plan.json         # Day-by-day schedule
├── 06_final_plan.json            # Audited plan with audit_passed, audit_notes, failed_dates
├── 99_full_state.json            # Complete pipeline state snapshot
└── training_plan.md              # Human-readable plan (paces, weekly tables, audit status)
```

---

## Running tests

```bash
poetry run pytest
```

Tests mock all LLM calls — no API key required.

---

## Configuration reference

| Field | Type | Default | Description |
|---|---|---|---|
| `age` | int | required | Runner age (18–80) |
| `gender` | string | `"male"` | `"male"` / `"female"` / `"other"` |
| `vdot` | float | auto | VDOT fitness score (30–85). Auto-computed from `latest_results` if omitted. |
| `injury_risk_tolerance` | string | `"medium"` | `"low"` / `"medium"` / `"high"` |
| `race_date` | date | required | Target race date (`YYYY-MM-DD`) |
| `target_race_type` | string | `"marathon"` | `"5k"` / `"10k"` / `"half_marathon"` / `"marathon"` |
| `target_pace` | string | required | Goal finish time (`H:MM:SS`) |
| `preferred_long_run_day` | string | `"Sunday"` | Day of week for long run |
| `weekly_max_total_hours` | float | `10.0` | Max weekly training hours including strength |
| `plan_start_date` | date | today | First day of the training plan |
| `latest_results` | list | `[]` | Recent races: `[{"distance": "half_marathon", "time": "1:45:00"}]`. Required when `vdot` is not set. Valid distances: `1500m`, `mile`, `3k`, `5k`, `10k`, `half_marathon`, `marathon`. |

---

## Document injection reference

The `AgentDocuments` schema accepts the following keys. Each value is a list of document objects.

| Key | Agent it feeds |
|---|---|
| `global_docs` | All LLM-backed agents |
| `strategy_proposer` | Strategy Proposer |
| `philosophy_validator` | Philosophy Validator |
| `envelope_architect` | Envelope Architect |
| `detailed_scheduler` | Detailed Scheduler (injected every week) |
| `golden_thread_validator` | Golden Thread Validator |

Each document object requires exactly one of:

| Field | Description |
|---|---|
| `"path"` | Path to a `.md` or `.txt` file on disk (content is read and embedded) |
| `"text"` | Inline string content |

Optional: `"description"` — a label shown as a heading in the agent's prompt.
