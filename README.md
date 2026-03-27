# 🌍 AI Travel Planner — LangGraph POC

A production-quality, stateful AI Travel Planner built with **LangGraph**, **Google Gemini**, and **OpenWeatherMap**.

---

## Architecture

```
START → parse_input → validate_input ─→ ask_user (loop)
                            │
                        generate_itinerary
                       /                  \
                budget_check          weather_check   ← parallel
                       \                  /
                     combine_results
                            │
                       decision_node
                      /      |       \
               budget_fail  all_ok  weather_fail
                      \      |       /
                    refine_itinerary  ← regen loop
                            │
                     user_refinement ← user loop
                            │
                       final_output → END
```

### Nodes by type

| Colour (diagram) | Nodes |
|---|---|
| 🟦 Gemini | `parse_input`, `generate_itinerary`, `refine_itinerary` |
| 🟩 Validation | `validate_input` |
| 🟧 External API | `weather_check` (OpenWeatherMap) |
| ⬜ Control/User | `ask_user`, `user_refinement` |
| 🟥 Decision/Combine | `budget_check`, `combine_results`, `decision_node`, `final_output` |

---

## Setup

### 1. Clone / navigate to project

```powershell
cd e:\Office_works\Langraph\Travelplanner
```

### 2. Install dependencies

```powershell
pip install -r requirements.txt
```

### 3. Configure API keys

Copy `.env.example` to `.env` and fill in your keys:

```powershell
Copy-Item .env.example .env
```

```env
GEMINI_API_KEY=your_gemini_api_key_here
WEATHER_API_KEY=your_openweathermap_api_key_here
```

- **Gemini key**: https://aistudio.google.com/
- **OpenWeatherMap key**: https://openweathermap.org/api (free tier works)

### 4. Run

```powershell
# Sample query (built-in)
python main.py

# Custom query
python main.py "Plan a 7-day luxury trip to Paris with museums and fine dining"
```

---

## Graph Features

| Feature | Implementation |
|---|---|
| **Branching** | `validate_input` → `ask_user` or `generate_itinerary` |
| **Parallel execution** | `generate_itinerary` fans out to `budget_check` AND `weather_check` |
| **Parallel join** | Both branches converge at `combine_results` |
| **Regen loop** | `decision_node` → `refine_itinerary` on budget/weather fail |
| **User loop** | `user_refinement` → `refine_itinerary` if user wants changes |
| **Cycle guards** | `MAX_REFINEMENTS=3`, `MAX_ASK_USER=5`, `MAX_USER_REFINE=3` |
| **Weather fallback** | Mock response if API key missing/invalid/timeout |
| **Observability** | Every node prints `NODE: <name>` + state snapshot |

---

## Project Structure

```
travel_planner/
├── __init__.py
├── state.py      # TravelState TypedDict
├── services.py   # call_gemini() + get_weather()
├── nodes.py      # All 11 node functions
└── graph.py      # StateGraph builder
main.py           # Entry point / runner
requirements.txt
.env.example
README.md
```

---

## Budget Logic

| Budget (₹/day) | Result |
|---|---|
| ≥ 5,000 | `budget_ok = True` |
| < 5,000 | `budget_ok = False` → triggers `refine_itinerary` |

> Threshold is configurable via `BUDGET_THRESHOLD_INR` in `nodes.py`.

---

## Weather Logic

- Conditions containing: `rain`, `storm`, `snow`, `thunderstorm`, `tornado` → `weather_ok = False`
- All other conditions → `weather_ok = True`
- API unavailable → mock fallback with `condition = "unknown (API fallback)"`
