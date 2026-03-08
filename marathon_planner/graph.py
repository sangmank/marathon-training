"""LangGraph workflow: wires all agents into a stateful multi-agent pipeline."""

from __future__ import annotations

import time
from datetime import datetime

from langgraph.graph import END, START, StateGraph

from marathon_planner.agents.detailed_scheduler import detailed_scheduler
from marathon_planner.agents.envelope_architect import envelope_architect
from marathon_planner.agents.strategy_proposer import strategy_proposer
from marathon_planner.agents.validators import (
    biomechanical_validator,
    golden_thread_validator,
    philosophy_validator,
)
from marathon_planner.output import save_json
from marathon_planner.schemas.state import GraphState


# ---------------------------------------------------------------------------
# Files written after each node (step prefix keeps them in order)
# ---------------------------------------------------------------------------

_NODE_OUTPUT_FILES: dict[str, str] = {
    "strategy_proposer":       "01_candidate_strategies.json",
    "philosophy_validator":    "02_validated_strategies.json",
    "envelope_architect":      "03_volume_envelopes.json",
    "biomechanical_validator": "04_approved_envelopes.json",
    "detailed_scheduler":      "05_training_plan.json",
    "golden_thread_validator": "06_final_plan.json",
}

_NODE_OUTPUT_FIELDS: dict[str, str] = {
    "strategy_proposer":       "candidate_strategies",
    "philosophy_validator":    "validated_strategies",
    "envelope_architect":      "volume_envelopes",
    "biomechanical_validator": "approved_envelopes",
    "detailed_scheduler":      "training_plan",
    "golden_thread_validator": "final_plan",
}


# ---------------------------------------------------------------------------
# Decision / routing nodes
# ---------------------------------------------------------------------------

def _check_validated_strategies(state: GraphState) -> str:
    approved = [s for s in state.validated_strategies if s.approved]
    if approved:
        return "envelope_architect"
    if state.retry_count < state.max_retries:
        return "retry_strategy"
    return "fail"


def _check_approved_envelopes(state: GraphState) -> str:
    passed = [e for e in state.approved_envelopes if e.passed_biomechanical_check]
    if passed:
        return "detailed_scheduler"
    if state.retry_count < state.max_retries:
        return "retry_envelope"
    return "detailed_scheduler"  # soft fallback


def _check_audit(state: GraphState) -> str:
    plan = state.final_plan
    if plan and plan.audit_passed:
        return END
    if state.retry_count < state.max_retries:
        return "retry_schedule"
    # Max retries exhausted — accept the best attempt but warn loudly
    notes = plan.audit_notes if plan else "no plan"
    print(
        f"[WARN] Audit FAILED after {state.max_retries} retries — accepting plan with issues.\n"
        f"       Audit notes: {notes}",
        flush=True,
    )
    return END


def _retry_strategy(state: GraphState) -> GraphState:
    return state.model_copy(update={
        "retry_count": state.retry_count + 1,
        "error_messages": state.error_messages
        + [f"All strategies rejected by philosophy validator. Retry {state.retry_count + 1}."],
    })


def _retry_envelope(state: GraphState) -> GraphState:
    return state.model_copy(update={
        "retry_count": state.retry_count + 1,
        "error_messages": state.error_messages
        + [f"All envelopes failed biomechanical check. Retry {state.retry_count + 1}."],
    })


def _retry_schedule(state: GraphState) -> GraphState:
    # failed_dates live in final_plan (set by golden_thread_validator).
    # We must copy them into training_plan before clearing final_plan,
    # otherwise detailed_scheduler won't know which weeks to re-plan.
    failed = state.final_plan.failed_dates if state.final_plan else []
    notes = state.final_plan.audit_notes if state.final_plan else ""

    updated_training_plan = state.training_plan
    if state.training_plan and failed:
        updated_training_plan = state.training_plan.model_copy(
            update={"failed_dates": failed, "audit_notes": notes}
        )

    return state.model_copy(update={
        "retry_count": state.retry_count + 1,
        "training_plan": updated_training_plan,
        "final_plan": None,
        "error_messages": state.error_messages
        + [f"Golden thread audit failed (retry {state.retry_count + 1}): {notes}. Re-planning {len(failed)} date(s)."],
    })


def _fail(state: GraphState) -> GraphState:
    return state.model_copy(update={
        "error_messages": state.error_messages
        + ["Pipeline failed: no valid strategy survived validation after max retries."]
    })


# ---------------------------------------------------------------------------
# Build the graph
# ---------------------------------------------------------------------------

def build_graph() -> StateGraph:
    """Construct and compile the LangGraph pipeline."""

    # Per-graph-build visit counter for loop detection
    _visit_counts: dict[str, int] = {}
    _MAX_NODE_VISITS = 10  # anything beyond this is almost certainly a bug

    def _ts() -> str:
        return datetime.now().strftime("%H:%M:%S")

    def _wrap(fn):
        """Wrap a GraphState→GraphState function for LangGraph's dict interface.

        After each substantive node runs, the relevant output field is written
        to a JSON file inside the run's output directory.
        """
        node_name = fn.__name__

        def wrapped(state_dict: dict) -> dict:
            visits = _visit_counts.get(node_name, 0) + 1
            _visit_counts[node_name] = visits

            if visits > _MAX_NODE_VISITS:
                print(
                    f"[{_ts()}] LOOP DETECTED: '{node_name}' visited {visits} times "
                    f"(limit={_MAX_NODE_VISITS}) — forcing abort",
                    flush=True,
                )
                raise RuntimeError(
                    f"Infinite loop detected: node '{node_name}' has been visited {visits} times."
                )
            elif visits > 1:
                print(f"[{_ts()}] RETRY: '{node_name}' (visit #{visits})", flush=True)

            state = GraphState(**state_dict)
            retry_info = f"retry={state.retry_count}/{state.max_retries}"
            t0 = time.monotonic()
            print(f"[{_ts()}] START  {node_name}  [{retry_info}]", flush=True)

            result = fn(state)
            result_dict = result.model_dump()

            elapsed = time.monotonic() - t0
            print(f"[{_ts()}] DONE   {node_name}  [{elapsed:.1f}s]", flush=True)

            # Persist intermediate result if this node has a designated file
            if result.run_dir and node_name in _NODE_OUTPUT_FILES:
                field = _NODE_OUTPUT_FIELDS[node_name]
                save_json(result.run_dir, _NODE_OUTPUT_FILES[node_name], result_dict[field])
                print(f"          → saved {_NODE_OUTPUT_FILES[node_name]}", flush=True)

            return result_dict

        wrapped.__name__ = node_name
        return wrapped

    graph = StateGraph(dict)

    graph.add_node("strategy_proposer",       _wrap(strategy_proposer))
    graph.add_node("philosophy_validator",     _wrap(philosophy_validator))
    graph.add_node("envelope_architect",       _wrap(envelope_architect))
    graph.add_node("biomechanical_validator",  _wrap(biomechanical_validator))
    graph.add_node("detailed_scheduler",       _wrap(detailed_scheduler))
    graph.add_node("golden_thread_validator",  _wrap(golden_thread_validator))
    graph.add_node("retry_strategy",           _wrap(_retry_strategy))
    graph.add_node("retry_envelope",           _wrap(_retry_envelope))
    graph.add_node("retry_schedule",           _wrap(_retry_schedule))
    graph.add_node("fail",                     _wrap(_fail))

    graph.add_edge(START, "strategy_proposer")
    graph.add_edge("strategy_proposer", "philosophy_validator")

    graph.add_conditional_edges(
        "philosophy_validator",
        lambda d: _check_validated_strategies(GraphState(**d)),
        {"envelope_architect": "envelope_architect", "retry_strategy": "retry_strategy", "fail": "fail"},
    )

    graph.add_edge("retry_strategy", "strategy_proposer")
    graph.add_edge("envelope_architect", "biomechanical_validator")

    graph.add_conditional_edges(
        "biomechanical_validator",
        lambda d: _check_approved_envelopes(GraphState(**d)),
        {"detailed_scheduler": "detailed_scheduler", "retry_envelope": "retry_envelope"},
    )

    graph.add_edge("retry_envelope", "envelope_architect")
    graph.add_edge("detailed_scheduler", "golden_thread_validator")

    graph.add_conditional_edges(
        "golden_thread_validator",
        lambda d: _check_audit(GraphState(**d)),
        {END: END, "retry_schedule": "retry_schedule"},
    )

    graph.add_edge("retry_schedule", "detailed_scheduler")
    graph.add_edge("fail", END)

    return graph.compile()


# ---------------------------------------------------------------------------
# Public entrypoint
# ---------------------------------------------------------------------------

def run_pipeline(
    config_dict: dict,
    documents_dict: dict | None = None,
) -> GraphState:
    """Run the full pipeline from a raw config dict.

    Creates a timestamped output directory, saves the input config and each
    intermediate result, then returns the final GraphState.

    Args:
        config_dict:     Dictionary matching RunnerConfig fields.
        documents_dict:  Optional dict matching AgentDocuments fields, e.g.::

            {
              "global_docs": [{"path": "docs/my_notes.md"}],
              "strategy_proposer": [{"text": "Prefer aerobic base building."}],
              "detailed_scheduler": [{"path": "docs/workout_library.md",
                                      "description": "Workout Library"}]
            }
    """
    from marathon_planner.output import create_run_dir
    from marathon_planner.schemas.config import RunnerConfig
    from marathon_planner.schemas.documents import AgentDocuments

    cfg = RunnerConfig(**config_dict)
    agent_docs = AgentDocuments(**documents_dict) if documents_dict else None
    run_dir = create_run_dir()

    # Save inputs immediately
    save_json(run_dir, "00_input_config.json", cfg.model_dump())
    if agent_docs:
        # Embed file content so the saved JSON shows exactly what was injected,
        # not just the path reference.
        docs_snapshot = agent_docs.model_dump()
        for field_name, doc_dicts in docs_snapshot.items():
            if not isinstance(doc_dicts, list):
                continue
            sources = getattr(agent_docs, field_name, [])
            for doc_dict, source in zip(doc_dicts, sources):
                if doc_dict.get("path") and doc_dict.get("text") is None:
                    try:
                        doc_dict["text"] = source.load()
                    except OSError as exc:
                        doc_dict["text"] = f"[could not read: {exc}]"
        save_json(run_dir, "00_input_documents.json", docs_snapshot)
    print(f"Run output directory: {run_dir}")

    initial_state = GraphState(
        config=cfg,
        run_dir=str(run_dir),
        agent_documents=agent_docs,
    ).model_dump()

    compiled = build_graph()
    final_dict = compiled.invoke(initial_state)
    final_state = GraphState(**final_dict)

    # Save complete final state as a convenience snapshot
    save_json(run_dir, "99_full_state.json", final_dict)

    # Save human-readable markdown plan
    from marathon_planner.output import save_markdown
    md_path = save_markdown(run_dir, final_state)
    print(f"Markdown plan: {md_path}")

    return final_state
