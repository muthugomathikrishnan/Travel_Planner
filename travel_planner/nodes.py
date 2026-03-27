"""
nodes.py — All LangGraph node functions for the Travel Planner workflow.

Each node:
  1. Receives the full TravelState
  2. Prints observability header showing node name + key state values
  3. Performs its logic (Gemini, API, mock, or user I/O)
  4. Returns a PARTIAL state dict (only changed keys)

Node catalogue:
  parse_input       — Gemini: raw query → structured parsed_data
  validate_input    — check required fields in parsed_data
  ask_user          — prompt user for missing fields interactively
  generate_itinerary — Gemini: build day-by-day itinerary
  budget_check      — mock: budget threshold → budget_ok
  weather_check     — OpenWeatherMap: real weather → weather_ok / weather_data
  combine_results   — merge budget_ok + weather_ok → decision
  decision_node     — evaluate decision (routing handled in graph)
  refine_itinerary  — Gemini: revise itinerary given constraints
  user_refinement   — ask user "modify plan?" → user_wants_refinement
  final_output      — assemble & print final_plan
"""

import json
import re

from travel_planner.services import call_gemini, get_weather
from travel_planner.state import TravelState

# ── Formatting helpers ────────────────────────────────────────────────────── #

_SEPARATOR = "-" * 65


def _log_node(name: str, label: str = "") -> None:
    print(f"\n{_SEPARATOR}")
    print(f"  NODE: {name}  {label}")
    print(_SEPARATOR)


def _log_state_snapshot(label: str, data: dict) -> None:
    """Print a compact key-value view of relevant state data."""
    print(f"  [{label}]")
    for k, v in data.items():
        val_str = str(v)
        if len(val_str) > 120:
            val_str = val_str[:120] + "..."
        print(f"    {k}: {val_str}")


# ── Budget threshold (mock logic) ─────────────────────────────────────────── #
BUDGET_THRESHOLD_INR = 5_000   # Daily per-person budget floor (INR)
ACCEPTABLE_WEATHER   = {"rain", "storm", "snow", "thunderstorm", "tornado"}


# ═══════════════════════════════════════════════════════════════════════════ #
#  NODE 1 — parse_input
# ═══════════════════════════════════════════════════════════════════════════ #

def parse_input(state: TravelState) -> dict:
    """
    Use Gemini to extract structured data from the raw user query.
    Output: parsed_data dict with keys: destination, days, budget, preferences.
    """
    _log_node("parse_input", "Gemini → structured data")
    _log_state_snapshot("INPUT", {"user_query": state.get("user_query", "")})

    prompt = f"""
You are a travel data parser. Extract structured information from the user query below.
Return ONLY valid JSON with these exact keys (use null if a field cannot be determined):
{{
  "destination": <string | null>,
  "days": <integer | null>,
  "budget": <integer in INR per day per person | null>,
  "preferences": <list of strings | []>
}}

User query: "{state['user_query']}"

Rules:
- If budget is mentioned as "budget trip" with no number, set budget to 2000 (low budget).
- If budget is mentioned as "luxury", set budget to 15000.
- Extract any preferences like beaches, mountains, food, culture, adventure, etc.
- Return ONLY the JSON object, no explanation, no markdown fences.
"""

    raw = call_gemini(prompt)

    # Strip markdown code fences if Gemini wraps in ```json … ```
    cleaned = re.sub(r"```(?:json)?", "", raw).strip().strip("`").strip()

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        # Attempt to extract the first JSON object from the response
        match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if match:
            try:
                parsed = json.loads(match.group())
            except json.JSONDecodeError:
                parsed = {}
        else:
            parsed = {}

    # Ensure required keys exist (even as None)
    for key in ("destination", "days", "budget", "preferences"):
        parsed.setdefault(key, None)
    if not isinstance(parsed.get("preferences"), list):
        parsed["preferences"] = []

    _log_state_snapshot("OUTPUT", {"parsed_data": parsed})
    return {"parsed_data": parsed}


# ═══════════════════════════════════════════════════════════════════════════ #
#  NODE 2 — validate_input
# ═══════════════════════════════════════════════════════════════════════════ #

def validate_input(state: TravelState) -> dict:
    """
    Check that all required fields are present in parsed_data.
    Sets validation_status = 'ok' | 'missing_fields'.
    """
    _log_node("validate_input", "Check required fields")
    pd = state.get("parsed_data", {})

    missing = [
        field for field in ("destination", "days", "budget")
        if not pd.get(field)
    ]

    status = "missing_fields" if missing else "ok"

    _log_state_snapshot("INPUT", {"parsed_data": pd})
    _log_state_snapshot(
        "OUTPUT",
        {"validation_status": status, "missing_fields": missing or "none"},
    )
    return {"validation_status": status}


# ═══════════════════════════════════════════════════════════════════════════ #
#  NODE 3 — ask_user
# ═══════════════════════════════════════════════════════════════════════════ #

def ask_user(state: TravelState) -> dict:
    """
    Interactively ask the user to fill in missing fields.
    Updates parsed_data with the supplied values so validate_input
    can re-run and eventually pass.
    """
    _log_node("ask_user", "Request missing info from user")

    pd = dict(state.get("parsed_data", {}))
    count = state.get("ask_user_count", 0) + 1

    print("\n  !  Some required travel details are missing. Please provide them:\n")

    if not pd.get("destination"):
        pd["destination"] = input("    -> Destination city/region: ").strip() or "Goa"

    if not pd.get("days"):
        raw_days = input("    -> Number of days: ").strip()
        try:
            pd["days"] = int(raw_days)
        except ValueError:
            pd["days"] = 3

    if not pd.get("budget"):
        raw_budget = input(
            "    -> Daily budget per person (INR, e.g. 2000): "
        ).strip()
        try:
            pd["budget"] = int(raw_budget)
        except ValueError:
            pd["budget"] = 2000

    _log_state_snapshot(
        "OUTPUT",
        {"parsed_data": pd, "ask_user_count": count},
    )
    return {"parsed_data": pd, "ask_user_count": count}


# ═══════════════════════════════════════════════════════════════════════════ #
#  NODE 4 — generate_itinerary
# ═══════════════════════════════════════════════════════════════════════════ #

def generate_itinerary(state: TravelState) -> dict:
    """
    Use Gemini to generate a detailed day-by-day travel itinerary.
    """
    _log_node("generate_itinerary", "Gemini → full itinerary plan")

    pd = state.get("parsed_data", {})
    destination  = pd.get("destination", "the destination")
    days         = pd.get("days", 3)
    budget       = pd.get("budget", 2000)
    preferences  = ", ".join(pd.get("preferences", [])) or "general sightseeing"

    _log_state_snapshot(
        "INPUT",
        {
            "destination": destination,
            "days": days,
            "budget_per_day_INR": budget,
            "preferences": preferences,
        },
    )

    prompt = f"""
You are an expert travel planner. Create a detailed {days}-day travel itinerary for {destination}.

Constraints:
- Daily budget per person: ₹{budget} INR
- Traveller preferences: {preferences}

Format:
- Day-by-day plan (Day 1, Day 2, …)
- Morning / Afternoon / Evening breakdown
- Include: attractions, meals, transport options, estimated costs
- Keep it realistic and within the budget
- Be specific with place names

Start the itinerary directly without preamble.
"""

    itinerary = call_gemini(prompt)

    _log_state_snapshot("OUTPUT", {"itinerary_length_chars": len(itinerary)})
    print(f"\n  !  Itinerary generated ({len(itinerary)} chars)")
    return {"itinerary": itinerary}


# ═══════════════════════════════════════════════════════════════════════════ #
#  NODE 5 — budget_check  (PARALLEL branch A)
# ═══════════════════════════════════════════════════════════════════════════ #

def budget_check(state: TravelState) -> dict:
    """
    Mock budget validation.
    budget_ok = True  if daily budget >= BUDGET_THRESHOLD_INR.
    budget_ok = False if budget is too low to cover basic costs.
    """
    _log_node("budget_check", "Mock logic → budget_ok")

    pd     = state.get("parsed_data", {})
    budget = pd.get("budget", 0) or 0

    budget_ok = int(budget) >= BUDGET_THRESHOLD_INR

    _log_state_snapshot(
        "INPUT+OUTPUT",
        {
            "budget_per_day_INR": budget,
            "threshold_INR": BUDGET_THRESHOLD_INR,
            "budget_ok": budget_ok,
        },
    )
    return {"budget_ok": budget_ok}


# ═══════════════════════════════════════════════════════════════════════════ #
#  NODE 6 — weather_check  (PARALLEL branch B)
# ═══════════════════════════════════════════════════════════════════════════ #

def weather_check(state: TravelState) -> dict:
    """
    Call real OpenWeatherMap API for the destination city.
    weather_ok = False if severe weather is detected.
    """
    _log_node("weather_check", "OpenWeatherMap API → weather_ok")

    destination = state.get("parsed_data", {}).get("destination", "Goa")
    _log_state_snapshot("INPUT", {"destination": destination})

    weather_data = get_weather(destination)

    condition_lower = weather_data.get("condition", "").lower()
    # Flag as not OK if any severe-weather keyword appears in the description
    weather_ok = not any(bad in condition_lower for bad in ACCEPTABLE_WEATHER)

    _log_state_snapshot(
        "OUTPUT",
        {
            "weather_data": weather_data,
            "weather_ok": weather_ok,
        },
    )
    return {"weather_data": weather_data, "weather_ok": weather_ok}


# ═══════════════════════════════════════════════════════════════════════════ #
#  NODE 7 — combine_results  (PARALLEL join)
# ═══════════════════════════════════════════════════════════════════════════ #

def combine_results(state: TravelState) -> dict:
    """
    Merge the parallel budget_ok and weather_ok flags into a single decision string.
    decision: "all_ok" | "budget_fail" | "weather_fail" | "both_fail"
    """
    _log_node("combine_results", "Merge budget_ok + weather_ok → decision")

    budget_ok  = state.get("budget_ok", True)
    weather_ok = state.get("weather_ok", True)

    if budget_ok and weather_ok:
        decision = "all_ok"
    elif not budget_ok and not weather_ok:
        decision = "both_fail"
    elif not budget_ok:
        decision = "budget_fail"
    else:
        decision = "weather_fail"

    _log_state_snapshot(
        "INPUT+OUTPUT",
        {
            "budget_ok": budget_ok,
            "weather_ok": weather_ok,
            "decision": decision,
        },
    )
    return {"decision": decision}


# ═══════════════════════════════════════════════════════════════════════════ #
#  NODE 8 — decision_node
# ═══════════════════════════════════════════════════════════════════════════ #

def decision_node(state: TravelState) -> dict:
    """
    Evaluate the decision. The actual routing is done by a conditional edge
    in graph.py that reads state['decision'].  This node just logs and
    optionally builds a constraint note for the refiner.
    """
    _log_node("decision_node", "Evaluate constraints → route")

    decision     = state.get("decision", "all_ok")
    weather_data = state.get("weather_data", {})
    pd           = state.get("parsed_data", {})

    notes = ""
    if decision in ("budget_fail", "both_fail"):
        budget = pd.get("budget", 0)
        notes += (
            f"Budget constraint: ₹{budget}/day is below the recommended "
            f"₹{BUDGET_THRESHOLD_INR}/day. Adjust itinerary to use cheaper "
            f"accommodation, local transport, and street food. "
        )
    if decision in ("weather_fail", "both_fail"):
        cond = weather_data.get("condition", "unknown")
        temp = weather_data.get("temperature", "?")
        notes += (
            f"Weather constraint: current weather at destination is '{cond}' "
            f"({temp}°C). Avoid outdoor-heavy activities; suggest indoor "
            f"alternatives and weather-appropriate clothing. "
        )

    _log_state_snapshot(
        "OUTPUT",
        {"decision": decision, "constraint_notes": notes or "none"},
    )
    return {"constraint_notes": notes}


# ═══════════════════════════════════════════════════════════════════════════ #
#  NODE 9 — refine_itinerary
# ═══════════════════════════════════════════════════════════════════════════ #

def refine_itinerary(state: TravelState) -> dict:
    """
    Use Gemini to revise the itinerary given the constraint notes.
    Increments refinement_count; graph will force exit after max retries.
    """
    _log_node("refine_itinerary", "Gemini → adjusted plan")

    count  = state.get("refinement_count", 0) + 1
    notes  = state.get("constraint_notes", "")
    old_it = state.get("itinerary", "")
    pd     = state.get("parsed_data", {})

    _log_state_snapshot(
        "INPUT",
        {
            "refinement_count": count,
            "constraint_notes": notes[:200] + ("…" if len(notes) > 200 else ""),
        },
    )

    prompt = f"""
You are an expert travel planner. Revise the existing itinerary below based on the
constraints provided. Keep the same destination and number of days.

--- EXISTING ITINERARY ---
{old_it}

--- CONSTRAINTS TO ADDRESS ---
{notes}

--- TRAVELLER PROFILE ---
Destination : {pd.get('destination', 'the destination')}
Days        : {pd.get('days', 3)}
Budget/day  : ₹{pd.get('budget', 2000)} INR
Preferences : {', '.join(pd.get('preferences', [])) or 'general sightseeing'}

Provide the FULL revised itinerary directly (no preamble, no explanations).
"""

    refined = call_gemini(prompt)

    _log_state_snapshot(
        "OUTPUT",
        {
            "refinement_count": count,
            "refined_itinerary_chars": len(refined),
        },
    )
    return {
        "itinerary": refined,
        "refinement_count": count,
        # Reset decision to all_ok so the next pass through decision_node
        # doesn't loop forever (budget threshold override: Gemini has adjusted)
        "decision": "all_ok",
        "budget_ok": True,
        "weather_ok": True,
    }


# ═══════════════════════════════════════════════════════════════════════════ #
#  NODE 10 — user_refinement
# ═══════════════════════════════════════════════════════════════════════════ #

def user_refinement(state: TravelState) -> dict:
    """
    Ask the user whether they want to modify the current plan.
    Sets user_wants_refinement = True | False.
    If yes, also reads a modification request and stores it in constraint_notes.
    """
    _log_node("user_refinement", '"Modify the plan?" — user prompt')

    itinerary = state.get("itinerary", "")
    count     = state.get("user_refinement_count", 0) + 1

    print("\n" + "=" * 65)
    print("  #  CURRENT ITINERARY DRAFT")
    print("=" * 65)
    print(itinerary)
    print("=" * 65)

    answer = input(
        "\n  Do you want to modify this plan? (yes/no): "
    ).strip().lower()

    wants = answer in ("yes", "y", "1", "true")

    notes = ""
    if wants:
        notes = input(
            "  Describe your modification request: "
        ).strip()

    _log_state_snapshot(
        "OUTPUT",
        {
            "user_wants_refinement": wants,
            "user_refinement_count": count,
            "modification_request": notes or "n/a",
        },
    )
    return {
        "user_wants_refinement": wants,
        "user_refinement_count": count,
        "constraint_notes": notes,
    }


# ═══════════════════════════════════════════════════════════════════════════ #
#  NODE 11 — final_output
# ═══════════════════════════════════════════════════════════════════════════ #

def final_output(state: TravelState) -> dict:
    """
    Assemble and display the final travel plan.
    """
    _log_node("final_output", "Emit final_plan to user")

    pd           = state.get("parsed_data", {})
    itinerary    = state.get("itinerary", "No itinerary generated.")
    weather_data = state.get("weather_data", {})
    budget_ok    = state.get("budget_ok", True)
    weather_ok   = state.get("weather_ok", True)

    final_plan = f"""
{'=' * 65}
    FINAL AI TRAVEL PLAN
{'=' * 65}
Destination      : {pd.get('destination', '—')}
Duration         : {pd.get('days', '—')} days
Daily Budget     : ₹{pd.get('budget', '—')} INR/person
Preferences      : {', '.join(pd.get('preferences', [])) or '—'}
Budget Check     : {'OK' if budget_ok else 'Adjusted'}
Weather          : {weather_data.get('condition', '—')} | {weather_data.get('temperature', '—')}°C  {'OK' if weather_ok else 'Adjusted'}
{'-' * 65}

{itinerary}

{'=' * 65}
    Plan finalised. Have a great trip!
{'=' * 65}
"""

    print(final_plan)
    _log_state_snapshot(
        "OUTPUT",
        {"final_plan_chars": len(final_plan)},
    )
    return {"final_plan": final_plan}
