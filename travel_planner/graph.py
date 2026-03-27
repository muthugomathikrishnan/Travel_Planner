"""
graph.py — LangGraph StateGraph builder for the AI Travel Planner.

Graph structure (matches architecture diagram):

  START
    │
    ▼
  parse_input                             [Gemini node]
    │
    ▼
  validate_input ─────────────────────── [Validation node]
    │                  ▲
    │ fields_ok        │ fields_missing (retry loop)
    │                  │
    ▼                 ask_user ──────────[Control node]
  generate_itinerary                     [Gemini node]
    │
    ├──────────────────────────────────┐  ← parallel fork
    ▼                                  ▼
  budget_check [mock]           weather_check [OpenWeatherMap]
    │                                  │
    └──────────────┬───────────────────┘  ← parallel join
                   ▼
             combine_results              [Decision/combine]
                   │
                   ▼
             decision_node                [Decision/combine]
                   │
          ┌────────┼────────┐
          │        │        │
     budget_fail  all_ok  weather_fail
          │        │        │
          └────►   ▼   ◄────┘
             refine_itinerary  ◄──── yes (regen loop)
                   │
                   ▼
            user_refinement              [Control/user]
                   │
             yes ──┤──► back to refine_itinerary
                   │
                  no
                   │
                   ▼
             final_output               [Gemini node]
                   │
                   ▼
                  END

Conditional edges:
  - after validate_input : "ok" → generate_itinerary | "missing" → ask_user
  - after ask_user       : always → validate_input (loop)
  - after decision_node  : "all_ok" → user_refinement |
                            "budget_fail"/"weather_fail"/"both_fail" → refine_itinerary
  - after refine_itinerary: if refinement_count < MAX_REFINEMENTS → user_refinement
                             else (safety) → final_output
  - after user_refinement: wants_refinement → refine_itinerary | else → final_output

Parallel execution:
  generate_itinerary fans out to budget_check AND weather_check simultaneously.
  Both converge at combine_results (LangGraph Send API).
"""

from langgraph.graph import StateGraph, START, END

from travel_planner.state import TravelState
from travel_planner.nodes import (
    parse_input,
    validate_input,
    ask_user,
    generate_itinerary,
    budget_check,
    weather_check,
    combine_results,
    decision_node,
    refine_itinerary,
    user_refinement,
    final_output,
)

# Maximum allowed automatic refinement passes before we force final output
MAX_REFINEMENTS = 3
MAX_ASK_USER    = 5
MAX_USER_REFINE = 3


# ── Conditional edge router functions ─────────────────────────────────────── #

def route_validate(state: TravelState) -> str:
    """After validate_input: go to ask_user if fields are missing, else proceed."""
    if state.get("validation_status") == "ok":
        return "generate_itinerary"
    if state.get("ask_user_count", 0) >= MAX_ASK_USER:
        # Safety: stop infinite ask-user loops
        print(
            f"\n  ⚠️  Max ask_user retries ({MAX_ASK_USER}) reached. "
            f"Proceeding with available data."
        )
        return "generate_itinerary"
    return "ask_user"


def route_decision(state: TravelState) -> str:
    """
    After decision_node:
      - any failure → refine_itinerary  (regen loop)
      - all_ok      → user_refinement
    Cycle guard: if refinement_count already at max, skip straight to final_output.
    """
    if state.get("refinement_count", 0) >= MAX_REFINEMENTS:
        print(
            f"\n  ⚠️  Max refinements ({MAX_REFINEMENTS}) reached. "
            f"Routing to final_output."
        )
        return "final_output"

    decision = state.get("decision", "all_ok")
    if decision == "all_ok":
        return "user_refinement"
    return "refine_itinerary"


def route_user_refinement(state: TravelState) -> str:
    """
    After user_refinement:
      - user wants changes → refine_itinerary  (refinement loop)
      - user satisfied     → final_output
    """
    if state.get("user_refinement_count", 0) >= MAX_USER_REFINE:
        print(
            f"\n  ⚠️  Max user refinements ({MAX_USER_REFINE}) reached. "
            f"Routing to final_output."
        )
        return "final_output"

    if state.get("user_wants_refinement"):
        return "refine_itinerary"
    return "final_output"


def route_after_refine(state: TravelState) -> str:
    """
    After refine_itinerary:
      Always go to user_refinement so the user can review the adjusted plan.
      Cycle guard is enforced at route_decision / route_user_refinement.
    """
    return "user_refinement"


# ── Graph builder ─────────────────────────────────────────────────────────── #

def build_graph() -> StateGraph:
    """
    Construct and compile the full LangGraph StateGraph.

    Returns:
        A compiled LangGraph app ready for .invoke() / .stream().
    """
    builder = StateGraph(TravelState)

    # ── Register all nodes ──────────────────────────────────────────────── #
    builder.add_node("parse_input",        parse_input)
    builder.add_node("validate_input",     validate_input)
    builder.add_node("ask_user",           ask_user)
    builder.add_node("generate_itinerary", generate_itinerary)
    builder.add_node("budget_check",       budget_check)
    builder.add_node("weather_check",      weather_check)
    builder.add_node("combine_results",    combine_results)
    builder.add_node("decision_node",      decision_node)
    builder.add_node("refine_itinerary",   refine_itinerary)
    builder.add_node("user_refinement",    user_refinement)
    builder.add_node("final_output",       final_output)

    # ── Entry point ─────────────────────────────────────────────────────── #
    builder.add_edge(START, "parse_input")

    # ── Linear edges ────────────────────────────────────────────────────── #
    builder.add_edge("parse_input", "validate_input")

    # ask_user → validate_input (loop back)
    builder.add_edge("ask_user", "validate_input")

    # ── Conditional: validate_input → ask_user | generate_itinerary ─────── #
    builder.add_conditional_edges(
        "validate_input",
        route_validate,
        {
            "ask_user":           "ask_user",
            "generate_itinerary": "generate_itinerary",
        },
    )

    # ── Parallel fan-out: generate_itinerary → budget_check + weather_check #
    builder.add_edge("generate_itinerary", "budget_check")
    builder.add_edge("generate_itinerary", "weather_check")

    # ── Parallel join: both branches → combine_results ─────────────────── #
    builder.add_edge("budget_check",  "combine_results")
    builder.add_edge("weather_check", "combine_results")

    # ── Linear: combine → decision ──────────────────────────────────────── #
    builder.add_edge("combine_results", "decision_node")

    # ── Conditional: decision_node → refine | user_refinement | final ───── #
    builder.add_conditional_edges(
        "decision_node",
        route_decision,
        {
            "refine_itinerary": "refine_itinerary",
            "user_refinement":  "user_refinement",
            "final_output":     "final_output",
        },
    )

    # ── Conditional: refine_itinerary → user_refinement ─────────────────── #
    builder.add_conditional_edges(
        "refine_itinerary",
        route_after_refine,
        {
            "user_refinement": "user_refinement",
        },
    )

    # ── Conditional: user_refinement → refine_itinerary | final_output ──── #
    builder.add_conditional_edges(
        "user_refinement",
        route_user_refinement,
        {
            "refine_itinerary": "refine_itinerary",
            "final_output":     "final_output",
        },
    )

    # ── Terminal ─────────────────────────────────────────────────────────── #
    builder.add_edge("final_output", END)

    return builder.compile()
