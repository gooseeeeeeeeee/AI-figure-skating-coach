import os
import json
import re
from typing import Dict, Any

from google import genai
from dotenv import load_dotenv

load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))


def generate_coaching_advice(analysis_result: Dict[str, Any]) -> Dict[str, Any]:
    """Call Gemini and return structured coaching advice as JSON (English)."""
    features = analysis_result.get("features", {}) or {}
    torso_angle = features.get("torso_angle")
    left_knee_angle = features.get("left_knee_angle")
    right_knee_angle = features.get("right_knee_angle")
    score = analysis_result.get("score", 0) or 0.0

    prompt = f"""You are a professional jump technique coach. Analysis results:
- Torso lean angle: {torso_angle}° (ideal <15°)
- Left knee angle: {left_knee_angle}° (ideal landing range 90–120°)
- Right knee angle: {right_knee_angle}° (ideal landing range 90–120°)
- Confidence: {score:.0%}

Respond in English only. Return strictly this JSON, no other text:
{{
  "summary": "One short encouraging summary of this performance (under 15 words)",
  "main_issue": "Single main issue to improve (under 12 words)",
  "action_task": "Concrete next training task (under 25 words, actionable)",
  "detail_advice": "Detailed coaching advice (2–4 sentences)",
  "score_comment": "Brief interpretation of the confidence score (under 15 words)"
}}"""

    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=prompt,
    )

    text = (response.text or "").strip()
    text = re.sub(r"^```json\s*|\s*```$", "", text, flags=re.MULTILINE)

    try:
        data = json.loads(text)
        if isinstance(data, dict):
            return data
        if isinstance(data, list) and data and isinstance(data[0], dict):
            return data[0]
    except Exception:
        pass

    return {
        "summary": "Analysis complete.",
        "main_issue": "See detail below.",
        "action_task": "Keep practicing.",
        "detail_advice": text or "Unable to generate advice; please try again.",
        "score_comment": f"Confidence about {score:.0%}.",
    }


if __name__ == "__main__":
    fake_result = {
        "score": 0.75,
        "features": {
            "torso_angle": 32.0,
            "left_knee_angle": 135.0,
            "right_knee_angle": 118.0,
        },
    }
    print(generate_coaching_advice(fake_result))
