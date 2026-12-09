import os
import json
import base64
import time
import urllib.request
import urllib.error
import subprocess

from datetime import datetime, timezone
from pathlib import Path

from google import genai
from google.genai import errors
from arbotts.synthesizer import ArboTTS


MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
FALLBACK_MODEL = os.getenv(
    "GEMINI_FALLBACK_MODEL",
    "gemini-3.5-flash-lite"
)

# 5 percobaan per model. Jeda hanya dilakukan jika percobaan gagal.
RETRY_DELAYS = [15, 30, 60, 120]
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}

CHARACTER = """
Kai si Ilmuwan:
A young male anime scientist, black hair,
white laboratory coat, purple accents,
curious eyes, intelligent and friendly personality.
Keep his appearance consistent in every scene.
"""

VIDEO_WIDTH = 1080
VIDEO_HEIGHT = 1920
FPS = 30
SCENE_FRAMES = 287
FADE = 0.7
VIDEO_DURATION = 45


def generate_with_retry(client, model_name, prompt):
    """
    Memanggil satu model maksimal 5 kali.
    Gangguan sementara seperti 429/5xx akan dicoba ulang
    dengan jeda bertahap. Error permanen langsung dihentikan.
    """
    for attempt in range(len(RETRY_DELAYS) + 1):
        try:
            print(
                f"Menghubungi {model_name}... "
                f"percobaan {attempt + 1}/5"
            )

            return client.models.generate_content(
                model=model_name,
                contents=prompt
            )

        except errors.APIError as error:
            status_code = getattr(error, "code", None)

            if status_code is None:
                status_code = getattr(error, "status_code", None)

            if status_code not in RETRYABLE_STATUS_CODES:
                raise

            if attempt == len(RETRY_DELAYS):
                print(
                    f"{model_name} gagal setelah 5 percobaan "
                    f"(HTTP {status_code})."
                )
                return None

            delay = RETRY_DELAYS[attempt]
            print(f"{model_name} sedang bermasalah: {error}")
            print(f"Mencoba lagi dalam {delay} detik...")
            time.sleep(delay)

    return None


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
11. Make the title specific, intriguing, and honest; do not use misleading clickbait.
12. The description must open with 1-2 compelling Indonesian sentences that naturally include the main search phrase/topic.
13. End the description with one natural question that invites viewers to comment.
14. Add only 3-5 highly relevant hashtags. Do not add unrelated trend hashtags such as #fyp or #viral just for reach.
15. Provide 8-15 relevant YouTube search tags (short keyword phrases), including topic-specific terms and a few channel/topic category terms. Avoid duplicates and unrelated keywords.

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
  "description": "Caption/deskripsi Indonesia: hook singkat, kata kunci topik secara natural, lalu pertanyaan untuk komentar",
  "hashtags": ["#shorts", "#sains", "#edukasi"],
  "tags": ["kata kunci topik", "fakta sains", "edukasi singkat"],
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

    # Coba model utama terlebih dahulu.
    response = generate_with_retry(client, MODEL, prompt)

    # Jika model utama terus mengalami gangguan sementara,
    # lanjutkan ke model cadangan.
    if response is None:
        if FALLBACK_MODEL == MODEL:
            raise RuntimeError(
                "Model utama gagal dan model cadangan sama dengan model utama."
            )

        print(
            f"Model utama gagal. Beralih ke model cadangan: "
            f"{FALLBACK_MODEL}"
        )
        response = generate_with_retry(
            client,
            FALLBACK_MODEL,
            prompt
        )

    if response is None or not response.text:
        raise RuntimeError(
            "Gemini utama dan cadangan gagal memberikan respons."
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

    # Tags dipakai oleh uploader sebagai metadata YouTube.
    if not isinstance(story.get("tags", []), list):
        story["tags"] = []
    story["tags"] = [
        str(tag).strip() for tag in story.get("tags", [])
        if str(tag).strip()
    ][:15]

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

    print("STORY GENERATED:", story["title"])

    return story, timestamp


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


def generate_images(story, timestamp):
    account_id = os.getenv("CLOUDFLARE_ACCOUNT_ID")
    api_token = os.getenv("CLOUDFLARE_API_TOKEN")

    if not account_id or not api_token:
        raise RuntimeError("Cloudflare secrets belum lengkap!")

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
- No text, subtitles or watermark.
- Portrait composition.
"""

        payload = json.dumps({
            "prompt": full_prompt[:2048],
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
                request, timeout=180
            ) as response:
                result = json.loads(
                    response.read().decode("utf-8")
                )

        except urllib.error.HTTPError as error:
            detail = error.read().decode(
                "utf-8", errors="replace"
            )
            raise RuntimeError(
                f"Cloudflare HTTP {error.code}: {detail[:1000]}"
            )

        if not result.get("success", False):
            raise RuntimeError(
                f"Cloudflare error: {result.get('errors', result)}"
            )

        image_data = result.get("result", {})
        if isinstance(image_data, dict):
            image_data = image_data.get("image")

        if not image_data:
            raise RuntimeError("Data gambar tidak ditemukan!")

        image_bytes = base64.b64decode(image_data)

        if image_bytes.startswith(b"\x89PNG"):
            extension = "png"
        elif image_bytes.startswith(b"\xff\xd8"):
            extension = "jpg"
        else:
            raise RuntimeError("Format gambar tidak dikenali!")

        image_file = image_dir / (
            f"kai_{timestamp}_scene_{number}.{extension}"
        )

        image_file.write_bytes(image_bytes)

        print("Gambar tersimpan:", image_file)

    print("SEMUA GAMBAR SELESAI!")


def create_video(story, timestamp):
    video_dir = Path("output") / "videos"
    video_dir.mkdir(parents=True, exist_ok=True)

    image_dir = Path("output") / "images"
    image_files = []

    for scene in story["scenes"]:
        number = scene["scene_number"]

        png = image_dir / f"kai_{timestamp}_scene_{number}.png"
        jpg = image_dir / f"kai_{timestamp}_scene_{number}.jpg"

        if png.exists():
            image_files.append(png)
        elif jpg.exists():
            image_files.append(jpg)
        else:
            raise FileNotFoundError(
                f"Gambar adegan {number} tidak ditemukan!"
            )

    audio_file = Path("output") / f"kai_{timestamp}.wav"

    if not audio_file.exists():
        raise FileNotFoundError("File audio tidak ditemukan!")

    command = ["ffmpeg", "-y"]

    for image_file in image_files:
        command.extend([
            "-loop", "1",
            "-framerate", str(FPS),
            "-i", str(image_file)
        ])

    command.extend(["-i", str(audio_file)])

    filters = []

    for index in range(5):
        filters.append(
            f"[{index}:v]"
            f"scale={VIDEO_WIDTH}:{VIDEO_HEIGHT}:"
            "force_original_aspect_ratio=increase,"
            f"crop={VIDEO_WIDTH}:{VIDEO_HEIGHT},"
            "zoompan="
            "z='min(zoom+0.0005,1.12)':"
            "x='iw/2-(iw/zoom/2)':"
            "y='ih/2-(ih/zoom/2)':"
            f"d={SCENE_FRAMES}:"
            f"s={VIDEO_WIDTH}x{VIDEO_HEIGHT}:"
            f"fps={FPS},"
            "setsar=1,format=yuv420p,"
            "settb=AVTB,setpts=PTS-STARTPTS"
            f"[v{index}]"
        )

    current = "v0"

    for index in range(1, 5):
        output_label = f"mix{index}"
        offset = index * (SCENE_FRAMES / FPS - FADE)

        filters.append(
            f"[{current}][v{index}]"
            f"xfade=transition=fade:"
            f"duration={FADE}:"
            f"offset={offset:.6f}"
            f"[{output_label}]"
        )

        current = output_label

    # Video tanpa subtitle
    filters.append(
        f"[{current}]format=yuv420p[vout]"
    )

    # Audio narasi Kai
    filters.append(
        "[5:a]apad,atrim=duration=45,"
        "asetpts=PTS-STARTPTS[aout]"
    )

    command.extend([
        "-filter_complex", ";".join(filters),
        "-map", "[vout]",
        "-map", "[aout]",
        "-t", str(VIDEO_DURATION),
        "-r", str(FPS),
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "23",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", "192k",
        "-movflags", "+faststart",
        str(video_dir / f"kai_{timestamp}.mp4")
    ])

    print("Merangkai video sinematik tanpa subtitle...")

    subprocess.run(command, check=True)

    print("VIDEO BERHASIL DIBUAT!")
    print("Lokasi:", video_dir / f"kai_{timestamp}.mp4")


if __name__ == "__main__":
    story, timestamp = generate_story()
    generate_audio(story, timestamp)
    generate_images(story, timestamp)
    create_video(story, timestamp)
