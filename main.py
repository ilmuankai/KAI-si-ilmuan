
import os
import json
import base64
import urllib.request
import urllib.error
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

    return story, timestamp


def generate_images(story, timestamp):
    account_id = os.getenv("CLOUDFLARE_ACCOUNT_ID")
    api_token = os.getenv("CLOUDFLARE_API_TOKEN")

    if not account_id or not api_token:
        raise RuntimeError(
            "Cloudflare Account ID atau API Token belum dipasang!"
        )

    image_dir = Path("output") / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    endpoint = (
        "https://api.cloudflare.com/client/v4/accounts/"
        + account_id
        + "/ai/run/@cf/black-forest-labs/flux-1-schnell"
    )

    for scene in story["scenes"]:
        number = scene["scene_number"]

        full_prompt = f"""
Create a cinematic anime illustration for a vertical
YouTube Shorts educational video.

MAIN CHARACTER:
{CHARACTER}

SCENE:
{scene["visual_prompt"]}

VISUAL RULES:
- Keep Kai's black hair and white laboratory coat.
- Keep purple accents in his outfit.
- Maintain the same character design.
- Detailed anime illustration.
- Cinematic lighting and composition.
- No text, no subtitles, no watermark.
- Portrait composition suitable for 9:16 video.
"""

        if len(full_prompt) > 2048:
            full_prompt = full_prompt[:2048]

        payload = json.dumps({
            "prompt": full_prompt,
            "steps": 4
        }).encode("utf-8")

        request = urllib.request.Request(
            endpoint,
            data=payload,
            headers={
                "Authorization": f"Bearer {api_token}",
                "Content-Type": "application/json"
            },
            method="POST"
        )

        print(f"Membuat gambar adegan {number}/5...")

        try:
            with urllib.request.urlopen(
                request,
                timeout=180
            ) as response:
                result = json.loads(
                    response.read().decode("utf-8")
                )

        except urllib.error.HTTPError as error:
            detail = error.read().decode(
                "utf-8", errors="replace"
            )
            raise RuntimeError(
                f"Cloudflare gagal pada adegan {number}: "
                f"HTTP {error.code} - {detail[:1000]}"
            )

        if not result.get("success", False):
            raise RuntimeError(
                f"Cloudflare error adegan {number}: "
                f"{result.get('errors', result)}"
            )

        image_data = result.get("result", {})
        if isinstance(image_data, dict):
            image_data = image_data.get("image")

        if not image_data:
            raise RuntimeError(
                f"Data gambar adegan {number} tidak ditemukan."
            )

        image_bytes = base64.b64decode(image_data)

        if image_bytes.startswith(b"\x89PNG"):
            extension = "png"
        elif image_bytes.startswith(b"\xff\xd8"):
            extension = "jpg"
        else:
            raise RuntimeError(
                f"Format gambar adegan {number} tidak dikenali."
            )

        image_file = image_dir / (
            f"kai_{timestamp}_scene_{number}.{extension}"
        )

        image_file.write_bytes(image_bytes)

        print("Gambar tersimpan:", image_file)

    print("SEMUA 5 GAMBAR BERHASIL DIBUAT!")


def generate_audio(story, timestamp):
    audio_file = Path("output") / f"kai_{timestamp}.wav"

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
    story, timestamp = generate_story()
    generate_audio(story, timestamp)
    generate_images(story, timestamp)
