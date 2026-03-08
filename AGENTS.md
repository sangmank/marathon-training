## Multi-Agent Marathon Architect (v2.0)

### 1. The Strategy Proposer (Researcher & Physiologist Hybrid)

* **Role**: Scenario Generator.
* **Responsibility**: Based on the `vdot` and `injury_risk_tolerance`, it generates **three distinct training paths**:
1. **The Aerobic Monster**: Higher volume, lower intensity (Base-heavy).
2. **The Speed Specialist**: Lower volume, higher frequency of threshold work.
3. **The Balanced Approach**: A standard Pfitzinger or Jack Daniels-style periodization.


* **Output**: A list of `Candidate_Strategies`.

### 2. The Philosophy Validator (The Logic Filter)

* **Role**: Theory Gatekeeper.
* **Responsibility**: Checks if the proposed strategies align with the user’s `long_term_goal_date`.
* **Critique**: If a "Speed Specialist" plan is proposed for someone with high injury risk, this validator flags it for revision before it ever reaches the calendar.

### 3. The Envelope Architect (Macro/Meso Planner)

* **Role**: Volume Modeler.
* **Responsibility**: Takes the approved strategies and maps out the "Stress Curve" (Weekly Mileage + Strength Load).
* **Output**: Multiple "Volume Envelopes."

### 4. The Biomechanical Validator (The Safety Filter)

* **Role**: Overuse Prevention.
* **Responsibility**: Analyzes the "Volume Envelopes" specifically for the **Acute:Chronic Workload Ratio (ACWR)**.
* **Logic**: If any week-to-week jump in mileage or strength intensity exceeds a safe threshold based on the `injury_risk_tolerance`, it rejects that specific candidate.

### 5. The Detailed Scheduler (Micro Planner)

* **Role**: Workout Synthesizer.
* **Responsibility**: Converts the best-surviving Envelope into daily workouts. It must place the "Preferred Long Run Day" and ensure adequate recovery between "Hard" days.

### 6. The "Golden Thread" Validator (Final Auditor)

* **Role**: Final QA.
* **Responsibility**: The final check before the user sees the plan. It compares the daily workouts back to the **original Config file**.
* **Checklist**:
* Does the Tuesday workout + Strength session fit in the `weekly_max_total_hours`?
* Are the paces for "Intervals" exactly calculated from the `target_pace` and `latest_results`?
* Is the taper duration appropriate for the `target_rate_type`?



---

### The Iterative LangGraph Workflow

To narrow down the possibilities, the graph uses a **Parallel Map-Reduce** pattern:

1. **Generate Phase**: The **Strategy Proposer** creates 3 options.
2. **Filter Phase (Gate 1)**: The **Philosophy Validator** kills any option that doesn't fit the user's risk profile.
3. **Expansion Phase**: The **Envelope Architect** builds the mileage curves for the surviving options.
4. **Filter Phase (Gate 2)**: The **Biomechanical Validator** checks the math of the volume increases.
5. **Selection Phase**: A **Decision Node** selects the single "Highest Probability of Success" plan based on a scoring metric (Goal vs. Risk).
6. **Detail Phase**: The **Detailed Scheduler** and **Nutritionist** finalize the chosen plan.
7. **Final Audit**: The **Golden Thread Validator** gives the final thumbs up.

## Technical Architecture & Tools

### 1. The Tech Stack

* **Orchestration**: `LangGraph` for stateful, multi-agent coordination and cyclic error correction.
* **LLM Backend**: `Google Gemini` (via `langchain-google-genai`) as the primary language model for all agents. Model defaults to `gemini-3-flash-preview` and is configurable via `GEMINI_MODEL` env var. API key is read from `GOOGLE_API_KEY`.
* **Data Validation**: `Pydantic v2` for defining the "State" and "Config" schemas (ensuring `age` is an int, `target_pace` is a valid duration, etc.).
* **Dependency Management**: `Poetry` for deterministic builds and virtual environment isolation.
* **Static Analysis**: `pytype` for Google-style inference-based type checking to catch subtle logic errors in training math.
* **Quality Assurance**: `pytest` for unit testing individual agent logic (e.g., verifying the Physiologist’s VDOT calculations).

### 2. The Tool Belt (Agent Capabilities)

Each agent is equipped with specific Python modules or external APIs to perform their duties:

| Agent | Tools / Modules | Purpose |
| --- | --- | --- |
| **Researcher** | `langchain-google-genai` (Gemini), `TavilySearch`, `RAG-Engine` | Scrapes latest marathon studies and training PDFs. |
| **Physiologist** | `langchain-google-genai` (Gemini), `vdot-calculator`, `scipy.stats` | Models decay in performance over distance and age-grading. |
| **Envelope Planner** | `langchain-google-genai` (Gemini), `pandas`, `numpy` | Generates weekly mileage arrays and strength volume metrics. |
| **Detailed Planner** | `langchain-google-genai` (Gemini), `python-dateutil` | Maps workouts to specific calendar dates based on the "Start Date." |

### 3. Modular System Design

The project is structured to separate "Thinking" (Agents) from "Doing" (Tools) and "Data" (Schemas):

```text
marathon_planner/
├── agents/             # Node functions for LangGraph
│   ├── researcher.py
│   ├── physiologist.py
│   └── validators.py   # Modularized validation logic
├── schemas/            # Pydantic models (The "Source of Truth")
│   ├── config.py       # Inputs (Age, Gender, Race Date)
│   └── state.py        # Graph State (Candidates, Critiques)
├── tools/              # Pure functions (Math, Search, APIs)
│   ├── vdot.py
│   └── workload.py     # ACWR calculations
└── tests/              # Pytest suite
    ├── test_vdot.py
    └── test_graph_flow.py

```

---

### 4. The Validation Loop (The "Self-Correction" Logic)

The power of using **LangGraph** here is the ability to "Narrow Down" possibilities through recursion. If a **Validator** rejects a plan, it doesn't just stop; it sends a `critique` back to the previous node.

**Example Validation Logic:**

1. **Physiologist** proposes a "Sub-3 Hour" intensity.
2. **Biomechanical Validator** runs a `pytest`-style check: `if weekly_increase > 10% and injury_risk == "Low": raise ValidationExemption`.
3. **LangGraph** catches this, routes the state back to the **Physiologist** with the instruction: *"Intensity too high for injury tolerance. Reduce peak mileage by 15%."*

---

### 5. Type Safety & Testing Strategy

* **Pytype Integration**: We use `pytype` to ensure that when the `Detailed Planner` receives a `TrainingEnvelope`, it isn't accidentally receiving a raw string or a malformed list.
* **Pytest Mocking**: We mock the `Researcher` (external search) during testing to ensure the **Validator** logic works even without an internet connection.

