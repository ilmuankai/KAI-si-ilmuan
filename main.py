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

RETRY_DELAYS = [15, 30, 60, 120]
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}

CHARACTER = """
Kai si Ilmuwan:
A young male anime scientist, black hair, same recognizable face,
same eye shape, white laboratory coat with purple accents,
same body proportions and original anime art style.
Friendly, curious, intelligent expression.
Do not redesign Kai or create a different character.
"""

VIDEO_WIDTH = 1080
VIDEO_HEIGHT = 1920
FPS = 25
VIDEO_DURATION = 45

# Total 8 keyframes for the whole video:
# two images for scenes 1-3, then one image for scenes 4-5.
# This is 8 images per video, NOT 8 images per scene.
KEYFRAMES = [
    (1, "opening", "beginning of the action, clear readable composition"),
    (1, "ending", "later moment of the same action, visibly changed pose"),
    (2, "opening", "beginning of the scene action, clear readable composition"),
    (2, "ending", "later moment of the same action, visibly changed pose"),
    (3, "opening", "beginning of the scene action, clear readable composition"),
    (3, "ending", "later moment of the same action, visibly changed pose"),
    (4, "key", "the most expressive and informative moment of the scene"),
    (5, "key", "the final memorable moment of the story"),
]

TOTAL_IMAGES = len(KEYFRAMES)
FADE = 0.25
CLIP_DURATION = (
    VIDEO_DURATION + (TOTAL_IMAGES - 1) * FADE
) / TOTAL_IMAGES

OUTPUT_DIR = Path("output")
IMAGE_DIR = OUTPUT_DIR / "images"
VIDEO_DIR = OUTPUT_DIR / "videos"


def timestamp_for_video(index):
    """
    GitHub reruns keep the same GITHUB_RUN_ID, so each batch slot
    reuses its original filename and can resume without duplicating work.
    """
    run_id = os.getenv("GITHUB_RUN_ID")
    if run_id:
        return f"{run_id}_{index:02d}"

    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")


def generate_with_retry(client, model_name, prompt):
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


def load_existing_story(timestamp):
    story_file = OUTPUT_DIR / f"kai_{timestamp}.json"
    if not story_file.exists():
        return None

    try:
        story = json.loads(story_file.read_text(encoding="utf-8"))
        if isinstance(story, dict) and len(story.get("scenes", [])) == 5:
            print("Story sudah ada, melanjutkan batch:", story_file)
            return story
    except (json.JSONDecodeError, OSError):
        pass

    return None


def generate_story(timestamp):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    existing_story = load_existing_story(timestamp)
    if existing_story is not None:
        return existing_story, timestamp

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
11. Make the title specific, intriguing, and honest.
12. Description opens with 1-2 compelling Indonesian sentences.
13. End description with one natural question.
14. Add only 3-5 relevant hashtags.
15. Provide 8-15 relevant YouTube search tags.

VIDEO FORMAT:
- Exactly 45 seconds.
- Exactly 5 scenes.
- Approximately 9 seconds per scene.
- Indonesian narration.
- Engaging storytelling.
- Suitable for YouTube Shorts.

For each visual_prompt, describe a clear physical action that can be
shown in consecutive keyframes. Avoid vague abstract actions.
Return ONLY valid JSON:

{{
  "title": "Curiosity-driven title",
  "description": "Caption/deskripsi Indonesia",
  "hashtags": ["#shorts", "#sains", "#edukasi"],
  "tags": ["kata kunci topik", "fakta sains", "edukasi singkat"],
  "topic": "Main topic",
  "narration": "Complete Indonesian narration",
  "fact_check_notes": ["Important factual claims to verify"],
  "character": "{CHARACTER}",
  "scenes": [
    {{
      "scene_number": 1,
      "duration_seconds": 9,
      "visual_prompt": "Kai performs a specific visible action",
      "subtitle": "Indonesian subtitle"
    }}
  ]
}}

Create exactly 5 scenes. Maintain Kai's identity throughout.
Make the first scene especially intriguing.
"""

    response = generate_with_retry(client, MODEL, prompt)

    if response is None:
        if FALLBACK_MODEL == MODEL:
            raise RuntimeError(
                "Model utama gagal dan model cadangan sama dengan model utama."
            )
        print(f"Beralih ke model cadangan: {FALLBACK_MODEL}")
        response = generate_with_retry(client, FALLBACK_MODEL, prompt)

    if response is None or not response.text:
        raise RuntimeError("Gemini utama dan cadangan gagal memberikan respons.")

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

    if not isinstance(story.get("tags", []), list):
        story["tags"] = []
    story["tags"] = [
        str(tag).strip() for tag in story.get("tags", [])
        if str(tag).strip()
    ][:15]

    story_file = OUTPUT_DIR / f"kai_{timestamp}.json"
    story_file.write_text(
        json.dumps(story, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    print("STORY GENERATED:", story["title"])
    return story, timestamp


def generate_audio(story, timestamp):
    audio_file = OUTPUT_DIR / f"kai_{timestamp}.wav"
    if audio_file.exists() and audio_file.stat().st_size > 0:
        print("Audio sudah ada, dilewati:", audio_file)
        return

    print("Membuat suara Kai dengan Omar INT8...")
    tts = ArboTTS(tier="omar-int8")
    tts.speak(
        text=story["narration"],
        output_file=str(audio_file),
        lang="id",
        speed=0.85
    )

    if not audio_file.exists() or audio_file.stat().st_size == 0:
        raise RuntimeError("ArboTTS tidak menghasilkan file audio!")

    print("Audio saved:", audio_file)


def find_existing_image(image_dir, timestamp, scene_number, keyframe_name):
    stem = f"kai_{timestamp}_scene_{scene_number}_{keyframe_name}"
    for extension in ("png", "jpg", "jpeg"):
        candidate = image_dir / f"{stem}.{extension}"
        if candidate.exists() and candidate.stat().st_size > 0:
            return candidate
    return None


def generate_images(story, timestamp):
    account_id = os.getenv("CLOUDFLARE_ACCOUNT_ID")
    api_token = os.getenv("CLOUDFLARE_API_TOKEN")

    if not account_id or not api_token:
        raise RuntimeError("Cloudflare secrets belum lengkap!")

    IMAGE_DIR.mkdir(parents=True, exist_ok=True)

    endpoint = (
        "https://api.cloudflare.com/client/v4/accounts/"
        + account_id
        + "/ai/run/@cf/black-forest-labs/flux-1-schnell"
    )

    scene_lookup = {
        int(scene["scene_number"]): scene
        for scene in story["scenes"]
    }

    for image_index, (scene_number, keyframe_name, pose_description) in enumerate(
        KEYFRAMES, start=1
    ):
        existing_image = find_existing_image(
            IMAGE_DIR, timestamp, scene_number, keyframe_name
        )
        if existing_image:
            print(
                f"Gambar {image_index}/{TOTAL_IMAGES} sudah ada, "
                f"dilewati: {existing_image.name}"
            )
            continue

        scene = scene_lookup.get(scene_number)
        if scene is None:
            raise ValueError(f"Adegan {scene_number} tidak ditemukan!")

        full_prompt = f"""
Create one cinematic anime keyframe for a vertical educational video.

CHARACTER IDENTITY:
{CHARACTER}

ACTION / SCENE:
{scene["visual_prompt"]}

MOMENT IN THE SCENE:
{pose_description}

CONSISTENCY RULES:
- This is the same Kai character in every image.
- Same face, hairstyle, black hair, eyes and facial proportions.
- Same white laboratory coat and purple accents.
- Same body proportions and original anime art style.
- Do not add another main character.
- Do not redesign, age, or change Kai.
- Show a clear, expressive pose.
- Keep the camera angle and environment coherent where possible.
- No text, subtitles, logo or watermark.
- Portrait 9:16 composition.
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

        print(
            f"Membuat gambar {image_index}/{TOTAL_IMAGES}: "
            f"adegan {scene_number}, {keyframe_name}..."
        )

        try:
            with urllib.request.urlopen(request, timeout=180) as response:
                result = json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")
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

        image_file = IMAGE_DIR / (
            f"kai_{timestamp}_scene_{scene_number}_{keyframe_name}.{extension}"
        )
        image_file.write_bytes(image_bytes)
        print("Gambar tersimpan:", image_file)

    print(f"SELESAI: {TOTAL_IMAGES} gambar keyframe tersedia.")


def create_video(story, timestamp):
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    output_file = VIDEO_DIR / f"kai_{timestamp}.mp4"

    if output_file.exists() and output_file.stat().st_size > 0:
        print("Video sudah ada, dilewati:", output_file)
        return

    image_files = []
    for scene_number, keyframe_name, _ in KEYFRAMES:
        image_file = find_existing_image(
            IMAGE_DIR, timestamp, scene_number, keyframe_name
        )
        if image_file is None:
            raise FileNotFoundError(
                f"Gambar tidak ditemukan: adegan {scene_number}, {keyframe_name}"
            )
        image_files.append(image_file)

    if len(image_files) != TOTAL_IMAGES:
        raise RuntimeError(
            f"Seharusnya ada {TOTAL_IMAGES} gambar, "
            f"ditemukan {len(image_files)}."
        )

    audio_file = OUTPUT_DIR / f"kai_{timestamp}.wav"
    if not audio_file.exists():
        raise FileNotFoundError("File audio tidak ditemukan!")

    command = ["ffmpeg", "-y"]
    for image_file in image_files:
        command.extend([
            "-loop", "1",
            "-framerate", str(FPS),
            "-t", f"{CLIP_DURATION:.6f}",
            "-i", str(image_file)
        ])

    command.extend(["-i", str(audio_file)])

    filters = []
    frames_per_clip = int(round(CLIP_DURATION * FPS))

    for index in range(TOTAL_IMAGES):
        zoom_expression = (
            "min(1.0+0.0007*on,1.06)"
            if index % 2 == 0
            else "max(1.06-0.0007*on,1.0)"
        )

        filters.append(
            f"[{index}:v]"
            f"scale={VIDEO_WIDTH}:{VIDEO_HEIGHT}:"
            "force_original_aspect_ratio=increase,"
            f"crop={VIDEO_WIDTH}:{VIDEO_HEIGHT},"
            "zoompan="
            f"z='{zoom_expression}':"
            "x='iw/2-(iw/zoom/2)':"
            "y='ih/2-(ih/zoom/2)':"
            f"d={frames_per_clip}:"
            f"s={VIDEO_WIDTH}x{VIDEO_HEIGHT}:"
            f"fps={FPS},"
            "setsar=1,format=yuv420p,"
            "settb=AVTB,setpts=PTS-STARTPTS"
            f"[v{index}]"
        )

    current = "v0"
    for index in range(1, TOTAL_IMAGES):
        output_label = f"mix{index}"
        offset = index * (CLIP_DURATION - FADE)
        filters.append(
            f"[{current}][v{index}]"
            f"xfade=transition=fade:"
            f"duration={FADE}:"
            f"offset={offset:.6f}"
            f"[{output_label}]"
        )
        current = output_label

    filters.append(f"[{current}]fps={FPS},format=yuv420p[vout]")
    audio_input_index = TOTAL_IMAGES
    filters.append(
        f"[{audio_input_index}:a]apad,atrim=duration={VIDEO_DURATION},"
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
        str(output_file)
    ])

    print("Merangkai video dari 8 keyframe dengan transisi pose...")
    print(f"Target: {VIDEO_DURATION}s, {FPS} FPS, {TOTAL_IMAGES} keyframe.")
    subprocess.run(command, check=True)

    if not output_file.exists() or output_file.stat().st_size == 0:
        raise RuntimeError("FFmpeg tidak menghasilkan video!")

    print("VIDEO BERHASIL DIBUAT!")
    print("Lokasi:", output_file)


def generate_one_video(index):
    timestamp = timestamp_for_video(index)
    print("\n" + "=" * 60)
    print(f"MEMPROSES VIDEO BATCH {index}")
    print("ID:", timestamp)
    print("=" * 60)

    story, timestamp = generate_story(timestamp)
    generate_audio(story, timestamp)
    generate_images(story, timestamp)
    create_video(story, timestamp)


if __name__ == "__main__":
    try:
        videos_per_run = int(os.getenv("VIDEOS_PER_RUN", "1"))
    except ValueError:
        raise RuntimeError("VIDEOS_PER_RUN harus berupa angka!")

    if videos_per_run < 1 or videos_per_run > 16:
        raise RuntimeError("VIDEOS_PER_RUN harus antara 1 sampai 16.")

    print(f"Target batch: {videos_per_run} video.")
    for video_index in range(1, videos_per_run + 1):
        generate_one_video(video_index)

    print("\nSEMUA VIDEO DALAM BATCH SELESAI.")
