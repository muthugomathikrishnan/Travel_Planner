"""
main.py — Entry point for the AI Travel Planner POC.

Usage:
    python main.py

Reads GEMINI_API_KEY and WEATHER_API_KEY from a .env file (or system env).
Runs the LangGraph workflow with a sample travel request.
"""

import sys
from dotenv import load_dotenv

# Load environment variables from .env file (if present)
load_dotenv()

from travel_planner.graph import build_graph
from travel_planner.state import TravelState


# ── Sample input ─────────────────────────────────────────────────────────── #

SAMPLE_QUERY = "Plan a 4-day budget trip to Goa with beaches"


def main() -> None:
    print(
        "\n"
        "=================================================================\n"
        "          🌍  AI TRAVEL PLANNER  —  LangGraph POC            \n"
        "  Powered by Google Gemini + OpenWeatherMap + LangGraph       \n"
        "================================================================="
    )

    # Accept optional CLI arg for custom query
    query = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else SAMPLE_QUERY

    print(f"\n  🗺️  User request : \"{query}\"\n")

    # Build the compiled StateGraph
    app = build_graph()

    # Save the workflow graph as an image
    try:
        with open("graph.png", "wb") as f:
            f.write(app.get_graph().draw_mermaid_png())
        print("  📸  Saved workflow graph to 'graph.png'\n")
    except Exception as e:
        print(f"  ⚠️  Could not save graph image: {e}\n")

    # Initial state — all optional fields use safe defaults
    initial_state: TravelState = {
        "user_query":           query,
        "parsed_data":          {},
        "validation_status":    "",
        "itinerary":            "",
        "budget_ok":            True,
        "weather_ok":           True,
        "weather_data":         {},
        "decision":             "all_ok",
        "final_plan":           "",
        "refinement_count":     0,
        "ask_user_count":       0,
        "user_refinement_count": 0,
        "user_wants_refinement": None,
        "constraint_notes":     "",
    }

    # Run the graph — blocking call; graph handles all I/O internally
    try:
        final_state = app.invoke(initial_state)
    except Exception as exc:
        print(f"\n  ❌  Workflow error: {exc}")
        raise


if __name__ == "__main__":
    main()
