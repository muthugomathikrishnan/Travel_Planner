import os
from google import genai
from dotenv import load_dotenv
import json
import re

load_dotenv()

client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
model_name = "gemini-2.0-flash"

user_query = "Plan a 5-day trip to Manali"

prompt = f"""
You are a travel data parser. Extract structured information from the user query below.
Return ONLY valid JSON with these exact keys (use null if a field cannot be determined):
{{
  "destination": <string | null>,
  "days": <integer | null>,
  "budget": <integer in INR per day per person | null>,
  "preferences": <list of strings | []>
}}

User query: "{user_query}"

Rules:
- If budget is mentioned as "budget trip" with no number, set budget to 2000 (low budget).
- If budget is mentioned as "luxury", set budget to 15000.
- Extract any preferences like beaches, mountains, food, culture, adventure, etc.
- Return ONLY the JSON object, no explanation, no markdown fences.
"""

print(f"--- Debugging parse_input with {model_name} ---")
try:
    print("Calling Gemini...")
    response = client.models.generate_content(
        model=model_name,
        contents=prompt,
    )
    print("Raw text response:")
    print("-" * 30)
    print(response.text)
    print("-" * 30)
    
    # Try parsing
    raw = response.text.strip()
    cleaned = re.sub(r"```(?:json)?", "", raw).strip().strip("`").strip()
    parsed = json.loads(cleaned)
    print(f"Successfully parsed JSON: {parsed}")
    
except Exception as e:
    print(f"Error: {e}")
