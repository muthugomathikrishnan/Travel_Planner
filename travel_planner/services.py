"""
services.py — External service integrations
  - call_gemini(prompt)  : Google Gemini API via google-generativeai SDK
  - get_weather(city)    : OpenWeatherMap Current Weather API with fallback
"""

import os
import time
import requests
import tenacity
from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# Gemini setup (Direct HTTP via requests to bypass flaky SDK versioning)
# ---------------------------------------------------------------------------
_GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
_GEMINI_MODEL   = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")  # flash-lite has higher free-tier RPM
_GEMINI_URL     = f"https://generativelanguage.googleapis.com/v1beta/models/{_GEMINI_MODEL}:generateContent?key={_GEMINI_API_KEY}"


class _QuotaError(Exception):
    """Raised on 429 so tenacity can intercept and re-raise after sleeping."""
    def __init__(self, retry_after: int):
        super().__init__(f"Gemini quota exceeded — retry after {retry_after}s")
        self.retry_after = retry_after


def _before_sleep(retry_state):
    exc = retry_state.outcome.exception()
    if isinstance(exc, _QuotaError):
        wait = exc.retry_after
        print(
            f"  [GeminiService] Rate-limited (429), "
            f"waiting {wait}s before retry... "
            f"(Attempt {retry_state.attempt_number})"
        )
        time.sleep(wait)
    else:
        wait = retry_state.next_action.sleep
        print(
            f"  [GeminiService] Network error, "
            f"retrying in {wait:.1f}s... "
            f"(Attempt {retry_state.attempt_number})"
        )


@tenacity.retry(
    wait=tenacity.wait_none(),           # sleep is handled manually in _before_sleep
    stop=tenacity.stop_after_attempt(8),
    retry=tenacity.retry_if_exception_type((_QuotaError, requests.exceptions.RequestException)),
    before_sleep=_before_sleep,
    reraise=True,
)
def call_gemini(prompt: str) -> str:
    """
    Send a prompt to Google Gemini via direct HTTP POST (v1 stable).
    Retries automatically on 429, honouring the Retry-After header.
    """
    if not _GEMINI_API_KEY:
        raise RuntimeError("GEMINI_API_KEY not set in .env")

    payload = {
        "contents": [{
            "parts": [{"text": prompt}]
        }],
        "generationConfig": {
            "temperature": 0.7,
            "topP": 0.95,
            "topK": 40,
            "maxOutputTokens": 2048,
        }
    }

    try:
        response = requests.post(_GEMINI_URL, json=payload, timeout=30)

        if response.status_code == 429:
            # Honour Retry-After header; default 60s if absent
            retry_after = int(response.headers.get("Retry-After", 60))
            raise _QuotaError(retry_after)

        response.raise_for_status()
        data = response.json()
        return data["candidates"][0]["content"]["parts"][0]["text"].strip()

    except (_QuotaError, requests.exceptions.RequestException):
        raise
    except Exception as exc:
        raise RuntimeError(f"Gemini HTTP call failed: {exc}") from exc


# ---------------------------------------------------------------------------
# OpenWeatherMap setup
# ---------------------------------------------------------------------------
_WEATHER_API_KEY = os.getenv("WEATHER_API_KEY", "")
_WEATHER_BASE_URL = os.getenv(
    "WEATHER_API_URL",
    "http://api.openweathermap.org/data/2.5/weather",
)
_WEATHER_TIMEOUT_SECONDS = 10

_WEATHER_MOCK_FALLBACK = {
    "temperature": 25.0,
    "condition": "unknown (API fallback — check WEATHER_API_KEY)",
}


def get_weather(city: str) -> dict:
    """
    Fetch current weather for *city* from OpenWeatherMap.

    Returns:
        dict with keys:
          - temperature (float) — degrees Celsius
          - condition   (str)   — human-readable weather description

    Falls back to _WEATHER_MOCK_FALLBACK on any error (missing key,
    invalid city, network failure, timeout, unexpected response shape).
    """
    if not _WEATHER_API_KEY:
        print(
            f"  [WeatherService] WEATHER_API_KEY not set — "
            f"using mock fallback for '{city}'."
        )
        return dict(_WEATHER_MOCK_FALLBACK)

    try:
        params = {
            "q": city,
            "appid": _WEATHER_API_KEY,
            "units": "metric",  # Celsius
        }
        resp = requests.get(
            _WEATHER_BASE_URL,
            params=params,
            timeout=_WEATHER_TIMEOUT_SECONDS,
        )

        if resp.status_code == 401:
            print(f"  [WeatherService] Invalid API key — using mock fallback for '{city}'.")
            return dict(_WEATHER_MOCK_FALLBACK)

        if resp.status_code == 404:
            print(f"  [WeatherService] City '{city}' not found — using mock fallback.")
            return dict(_WEATHER_MOCK_FALLBACK)

        resp.raise_for_status()
        data = resp.json()

        temperature = float(data["main"]["temp"])
        condition = data["weather"][0]["description"]

        return {
            "temperature": round(temperature, 1),
            "condition": condition,
        }

    except requests.exceptions.Timeout:
        print(
            f"  [WeatherService] Request timed out for '{city}' — "
            f"using mock fallback."
        )
        return dict(_WEATHER_MOCK_FALLBACK)

    except requests.exceptions.ConnectionError:
        print(
            f"  [WeatherService] Network unreachable for '{city}' — "
            f"using mock fallback."
        )
        return dict(_WEATHER_MOCK_FALLBACK)

    except (KeyError, TypeError, ValueError) as exc:
        print(
            f"  [WeatherService] Unexpected response format ({exc}) — "
            f"using mock fallback."
        )
        return dict(_WEATHER_MOCK_FALLBACK)

    except Exception as exc:  # noqa: BLE001 — broad catch for safety
        print(
            f"  [WeatherService] Unhandled error ({exc}) — "
            f"using mock fallback."
        )
        return dict(_WEATHER_MOCK_FALLBACK)
