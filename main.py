
import os
import json
from datetime import datetime, timezone
from pathlib import Path
from google import genai
from arbotts.synthesizer import ArboTTS

MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")

CHARACTER = """
Kai si Ilmuwan:
A young male anime scientist, black hair,
white laboratory coat, purple accents,
curious eyes, intelligent and friendly personality.
Keep his appearance consistent in every scene.
"""

def generate_story():
    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise RuntimeError("GEMINI_API_KEY belum dipasang!")

    client = genai.Client(api_key=api_key)

    prompt = f"""
You are the creative director of KAI SI ILMUWAN,
an Indonesian educational anime storytelling channel.

MAIN CHARACTER:
{CHARACTER}

CHANNEL THEME:
Explore fascinating questions that make people curious.

Possible topics:
- Space and the universe
- Science and technology
- Human body and psychology
- Ancient history and civilization
- Strange natural phenomena
- Unsolved mysteries
- Everyday things with surprising explanations

STORY RULES:
1. Choose one fascinating topic per video.
2. Start with a powerful curiosity hook.
3. Explain the topic in simple Indonesian.
4. Use scientifically accurate information.
5. Never present speculation as established fact.
6. Do not invent scientific evidence.
7. End with a memorable conclusion.
8. Kai must appear as the main character.
9. Original anime cinematic visual style.
10. No copyrighted characters or franchises.

VIDEO FORMAT:
- Exactly 45 seconds.
- Exactly 5 scenes.
- Approximately 9 seconds per scene.
- Indonesian narration.
- Engaging storytelling.
- Suitable for YouTube Shorts.

Return ONLY valid JSON:

{{
  "title": "Curiosity-driven title",
  "description": "Video description in Indonesian",
  "hashtags": ["#shorts", "#sains"],
  "topic": "Main topic",
  "narration": "Complete Indonesian narration",
  "fact_check_notes": [
    "Important factual claims to verify"
  ],
  "character": "{CHARACTER}",
  "scenes": [
    {{
      "scene_number": 1,
      "duration_seconds": 9,
      "visual_prompt": "Detailed anime scene with Kai",
      "subtitle": "Indonesian subtitle"
    }}
  ]
}}

Create exactly 5 scenes.
Maintain Kai's visual identity throughout.
Make the first scene especially intriguing.
"""

    response = client.models.generate_content(
        model=MODEL,
        contents=prompt
    )

    raw = response.text.strip()

    if raw.startswith("```"):
        raw = raw.split("\n", 1)[1]
        raw = raw.rsplit("```", 1)[0].strip()

    story = json.loads(raw)

    required = [
        "title", "description", "hashtags",
        "topic", "narration", "scenes"
    ]

    for field in required:
        if field not in story:
            raise ValueError(f"Missing field: {field}")

    if len(story["scenes"]) != 5:
        raise ValueError("Harus tepat 5 adegan!")

    output = Path("output")
    output.mkdir(exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime(
        "%Y%m%d_%H%M%S"
    )

    filename = output / f"kai_{timestamp}.json"

    filename.write_text(
        json.dumps(story, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    print("KAI SI ILMUWAN: STORY GENERATED")
    print("Topic:", story["topic"])
    print("Title:", story["title"])
    print("Scenes:", len(story["scenes"]))
    print("Saved:", filename)

    audio_file = output / f"kai_{timestamp}.wav"

    print("Membuat suara Kai dengan Omar INT8...")

    tts = ArboTTS(tier="omar-int8")

    tts.speak(
        text=story["narration"],
        output_file=str(audio_file),
        lang="id",
        speed=0.85
    )

    print("Audio saved:", audio_file)


if __name__ == "__main__":
    generate_story()
    
