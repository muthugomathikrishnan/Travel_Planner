"""
state.py — TravelState definition
All nodes read from and write to this shared state object.
"""
from typing import TypedDict, Optional


class TravelState(TypedDict):
    # Core user input
    user_query: str                  # Raw user travel request

    # Parsed structured data extracted by Gemini
    parsed_data: dict                # {destination, days, budget, preferences}

    # Validation gate
    validation_status: str           # "ok" | "missing_fields"

    # Itinerary produced by Gemini
    itinerary: str

    # Constraint check results
    budget_ok: bool
    weather_ok: bool
    weather_data: dict               # {temperature, condition}

    # Decision routing
    decision: str                    # "all_ok" | "budget_fail" | "weather_fail"

    # Final assembled plan
    final_plan: str

    # Loop counters — prevent runaway cycles
    refinement_count: int            # Regeneration retries (budget/weather loop)
    ask_user_count: int              # Missing-field ask loops
    user_refinement_count: int       # User "modify plan?" loops

    # Carry user's refinement choice across nodes
    user_wants_refinement: Optional[bool]

    # Accumulate constraint messages for Gemini context during refinement
    constraint_notes: str
