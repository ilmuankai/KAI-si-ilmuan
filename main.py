
import os
import json
import base64
import time
import urllib.request
import urllib.error
import subprocess
import re

from datetime import datetime, timezone
from pathlib import Path

from google import genai
from google.genai import errors, types
from arbotts.synthesizer import ArboTTS


# ==================================================
# KONFIGURASI MODEL DAN RETRY
# ==================================================

MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
RETRY_DELAYS = [15, 30, 60, 120]
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}

ALLOWED_TOPICS = """
Fokus hanya pada sains yang dekat dengan kehidupan sehari-hari:
1. Fenomena pada tubuh manusia.
2. Fisika sederhana dalam kehidupan sehari-hari.
3. Kimia pada makanan, minuman, dan benda sekitar.
4. Biologi, hewan, tumbuhan, dan alam.
5. Cahaya, suara, suhu, air, udara, dan cuaca.
6. Fenomena alam yang dapat dijelaskan secara ilmiah.

Hindari sejarah, konspirasi, misteri yang tidak teruji,
teknologi umum, dan psikologi umum yang tidak berkaitan
dengan fenomena sains sehari-hari.
"""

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

TOTAL_SCENES = 5
TOTAL_IMAGES = 5
TRANSITION_DURATION = 0.5

CLIP_DURATION = (
    VIDEO_DURATION
    + (TOTAL_IMAGES - 1) * TRANSITION_DURATION
) / TOTAL_IMAGES

OUTPUT_DIR = Path("output")
IMAGE_DIR = OUTPUT_DIR / "images"
VIDEO_DIR = OUTPUT_DIR / "videos"


# ==================================================
# IDENTITAS DAN NAMA FILE VIDEO
# ==================================================

def timestamp_for_video(index):
    run_id = os.getenv("GITHUB_RUN_ID")

    if run_id:
        return f"{run_id}_{index:02d}"

    return datetime.now(timezone.utc).strftime(
        "%Y%m%d_%H%M%S_%f"
    )


# ==================================================
# GEMINI: RETRY DAN PEMBACAAN RESPONS
# ==================================================

def generate_with_retry(client, model_name, prompt, config=None):
    for attempt in range(len(RETRY_DELAYS) + 1):
        try:
            print(
                f"Menghubungi {model_name}... "
                f"percobaan {attempt + 1}/5"
            )

            kwargs = {
                "model": model_name,
                "contents": prompt
            }

            if config is not None:
                kwargs["config"] = config

            return client.models.generate_content(**kwargs)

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
            print(f"Gemini bermasalah: {error}")
            print(f"Mencoba lagi dalam {delay} detik...")
            time.sleep(delay)

    return None


def response_text(response):
    text = getattr(response, "text", None)

    if text:
        return text.strip()

    return ""


def parse_json_response(raw):
    if not raw:
        raise ValueError("Respons AI kosong.")

    raw = raw.strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw, flags=re.IGNORECASE)
    raw = re.sub(r"\s*```$", "", raw)

    decoder = json.JSONDecoder()
    start = raw.find("{")
    if start < 0:
        raise ValueError("Respons AI tidak mengandung objek JSON.")

    try:
        parsed, _ = decoder.raw_decode(raw[start:])
    except json.JSONDecodeError as error:
        raise ValueError(f"JSON dari AI tidak valid: {error}") from error

    if not isinstance(parsed, dict):
        raise ValueError("JSON cerita harus berupa object.")
    return parsed


def generate_with_openrouter(prompt):
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY belum dipasang.")

    url = "https://openrouter.ai/api/v1/chat/completions"
    payload = {
        "model": "openrouter/free",
        "messages": [
            {
                "role": "system",
                "content": (
                    "Kamu adalah penulis naskah Kai si Ilmuwan. "
                    "Ikuti instruksi dan keluarkan hanya satu objek JSON valid."
                )
            },
            {"role": "user", "content": prompt}
        ],
        "temperature": 0.7,
        "max_tokens": 5000
    }

    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
            "HTTP-Referer": "https://github.com/ilmuankai/KAI-si-ilmuan",
            "X-Title": "Kai si Ilmuwan"
        },
        method="POST"
    )

    retry_delays = [10, 20, 40]
    for attempt in range(len(retry_delays) + 1):
        print(
            f"Menghubungi OpenRouter (cadangan)... "
            f"percobaan {attempt + 1}/{len(retry_delays) + 1}"
        )
        try:
            with urllib.request.urlopen(request, timeout=180) as response:
                result = json.loads(response.read().decode("utf-8"))

            choices = result.get("choices") or []
            if not choices:
                raise RuntimeError(
                    "OpenRouter tidak mengembalikan pilihan jawaban."
                )

            message = choices[0].get("message") or {}
            content = message.get("content")
            if isinstance(content, list):
                content = "".join(
                    block.get("text", "")
                    for block in content
                    if isinstance(block, dict)
                )

            if not isinstance(content, str) or not content.strip():
                raise RuntimeError("OpenRouter memberikan respons kosong.")
            return content.strip()

        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")
            if error.code in RETRYABLE_STATUS_CODES and attempt < len(retry_delays):
                delay = retry_delays[attempt]
                print(
                    f"OpenRouter HTTP {error.code}; coba lagi dalam {delay} detik."
                )
                time.sleep(delay)
                continue
            raise RuntimeError(
                f"OpenRouter HTTP {error.code}: {detail[:1000]}"
            ) from error

        except urllib.error.URLError as error:
            if attempt < len(retry_delays):
                delay = retry_delays[attempt]
                print(
                    f"Koneksi OpenRouter bermasalah; coba lagi dalam {delay} detik: "
                    f"{error}"
                )
                time.sleep(delay)
                continue
            raise RuntimeError(
                f"Koneksi OpenRouter gagal setelah beberapa percobaan: {error}"
            ) from error

    raise RuntimeError("OpenRouter gagal setelah seluruh percobaan.")



# ==================================================
# ANTREAN IDE TELEGRAM
# ==================================================

IDE_DIR = OUTPUT_DIR / "ideas"


def save_idea_file(path, idea):
    temp_path = path.with_suffix(".tmp")
    temp_path.write_text(
        json.dumps(idea, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )
    temp_path.replace(path)


def recover_processing_ideas():
    """Pulihkan ide yang tertinggal berstatus processing setelah runner mati."""
    if not IDE_DIR.exists():
        return

    for path in sorted(IDE_DIR.glob("idea_*.json")):
        try:
            idea = json.loads(path.read_text(encoding="utf-8"))
            if idea.get("status") == "processing":
                idea["status"] = "pending"
                idea["last_error"] = "Runner sebelumnya berhenti sebelum selesai."
                save_idea_file(path, idea)
                print("Ide dipulihkan menjadi pending:", path.name)
        except (OSError, json.JSONDecodeError) as error:
            print("Gagal memeriksa file ide", path.name, error)


def take_next_idea():
    IDE_DIR.mkdir(parents=True, exist_ok=True)
    recover_processing_ideas()

    candidates = []
    for path in IDE_DIR.glob("idea_*.json"):
        try:
            idea = json.loads(path.read_text(encoding="utf-8"))
            if idea.get("status") == "pending" and str(idea.get("text", "")).strip():
                candidates.append((str(idea.get("received_at", "")), path, idea))
        except (OSError, json.JSONDecodeError) as error:
            print("File ide dilewati karena rusak:", path.name, error)

    if not candidates:
        return None

    candidates.sort(key=lambda item: (item[0], item[1].name))
    _, path, idea = candidates[0]
    idea["status"] = "processing"
    idea["started_at"] = datetime.now(timezone.utc).isoformat()
    idea.pop("last_error", None)
    save_idea_file(path, idea)
    print("Memproses ide Telegram:", path.name)
    return {"path": path, "data": idea}


def finish_idea(idea_record, success, error=None, video_path=None):
    if not idea_record:
        return

    path = idea_record["path"]
    try:
        idea = json.loads(path.read_text(encoding="utf-8"))
        idea["status"] = "completed" if success else "pending"
        idea["finished_at"] = datetime.now(timezone.utc).isoformat()
        if success and video_path:
            idea["video_path"] = str(video_path)
        if error:
            idea["last_error"] = str(error)[:1000]
        else:
            idea.pop("last_error", None)
        save_idea_file(path, idea)
        print("Status ide:", idea["status"], path.name)
    except (OSError, json.JSONDecodeError) as save_error:
        print("Gagal memperbarui status ide:", save_error)


# ==================================================
# VALIDASI CERITA
# ==================================================

def validate_story(story):
    if not isinstance(story, dict):
        raise ValueError("Format cerita harus berupa JSON object.")

    required = [
        "title", "description", "hashtags", "tags",
        "topic", "narration", "scenes"
    ]
    for field in required:
        if field not in story:
            raise ValueError(f"Field wajib tidak ditemukan: {field}")

    narration = str(story.get("narration", "")).strip()
    if not narration:
        raise ValueError("Narasi AI kosong.")
    story["narration"] = narration

    scenes = story.get("scenes")
    if not isinstance(scenes, list) or len(scenes) != TOTAL_SCENES:
        raise ValueError(f"Harus tepat {TOTAL_SCENES} adegan.")

    for index, scene in enumerate(scenes, start=1):
        if not isinstance(scene, dict):
            raise ValueError(f"Adegan {index} tidak valid.")
        if not str(scene.get("visual_prompt", "")).strip():
            raise ValueError(f"Visual prompt adegan {index} kosong.")
        if not str(scene.get("subtitle", "")).strip():
            raise ValueError(f"Subtitle adegan {index} kosong.")
        scene["scene_number"] = index
        scene["duration_seconds"] = 9

    hashtags = story.get("hashtags", [])
    if not isinstance(hashtags, list):
        raise ValueError("Hashtags harus berupa list.")
    clean_hashtags = []
    for tag in hashtags:
        tag = str(tag).strip()
        if tag:
            if not tag.startswith("#"):
                tag = "#" + tag.replace(" ", "")
            if tag not in clean_hashtags:
                clean_hashtags.append(tag)
    story["hashtags"] = clean_hashtags[:5]
    if len(story["hashtags"]) < 3:
        raise ValueError("Minimal harus ada 3 hashtag.")

    tags = story.get("tags", [])
    if not isinstance(tags, list):
        raise ValueError("YouTube tags harus berupa list.")
    story["tags"] = [
        str(tag).strip() for tag in tags if str(tag).strip()
    ][:15]
    if len(story["tags"]) < 8:
        raise ValueError("Minimal harus ada 8 YouTube search tags.")

    notes = story.get("fact_check_notes", [])
    if not isinstance(notes, list):
        raise ValueError("Fact check notes harus berupa list.")
    return story


# ==================================================
# GENERASI CERITA: GEMINI UTAMA, OPENROUTER CADANGAN
# ==================================================

def generate_story(timestamp, idea_text=None):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    story_file = OUTPUT_DIR / f"kai_{timestamp}.json"

    if story_file.exists():
        try:
            existing = json.loads(story_file.read_text(encoding="utf-8"))
            return validate_story(existing), timestamp
        except (OSError, json.JSONDecodeError, ValueError, TypeError) as error:
            print("Story lama tidak valid, dibuat ulang:", error)

    idea_instruction = (
        f"IDE DARI TELEGRAM (jadikan dasar utama, boleh improvisasi):\n{idea_text}"
        if idea_text else
        "Pilih sendiri satu topik paling menarik dari ruang lingkup yang diizinkan."
    )

    prompt = f"""
Kamu adalah penulis naskah utama kanal edukasi Indonesia KAI SI ILMUWAN.

KARAKTER:
{CHARACTER}

RUANG LINGKUP TOPIK:
{ALLOWED_TOPICS}

{idea_instruction}

Jika ada ide Telegram, jadikan ide tersebut sebagai dasar utama naskah.
Jika tidak ada ide Telegram yang sedang berstatus pending, pilih ide/topik sendiri
secara otomatis dari ruang lingkup yang diizinkan. Jangan berhenti untuk meminta
persetujuan pengguna.

ATURAN KONTEN:
- Buat konten berdasarkan pengetahuan sains yang mapan dan masuk akal.
- Jangan mengarang angka, jurnal, penelitian, nama ilmuwan, atau kutipan.
- Jika detail ilmiah tidak pasti, gunakan kalimat hati-hati atau jangan masukkan.
- Periksa konsistensi fakta secara internal; tidak perlu mencari sumber eksternal.
- Jangan membuat klaim sensasional yang menyesatkan.

GAYA NARASI:
- Bahasa Indonesia percakapan sehari-hari, gunakan gua dan lu secara natural.
- Santai, ramah, mudah dipahami, boleh sedikit humor.
- Kalimat pendek dan tidak kaku.
- Buat pembuka yang menarik dan alami sesuai topik; variasikan gaya pembuka.
- Tidak ada kalimat pembuka wajib dan jangan memaksakan frasa tertentu.
- Kenalkan Kai secara natural bila cocok, tetapi jangan harus selalu memakai kalimat yang sama.

FORMAT VIDEO:
- Durasi 45 detik, tepat 5 adegan, sekitar 9 detik per adegan.
- Cerita mengalir dari pertanyaan hingga kesimpulan.
- Kai menjadi karakter utama dan identitasnya konsisten.
- Visual anime sinematik vertikal, orisinal, tanpa teks di gambar.

METADATA:
- Judul spesifik, menarik, dan jujur.
- Deskripsi menarik dan diakhiri pertanyaan alami.
- 3 sampai 5 hashtag relevan.
- 8 sampai 15 YouTube search tags.

KELUARKAN HANYA JSON VALID:
{{
  "title": "Judul video",
  "description": "Deskripsi bahasa Indonesia",
  "hashtags": ["#shorts", "#sains", "#edukasi"],
  "tags": ["kata kunci satu", "kata kunci dua", "kata kunci tiga", "kata kunci empat", "kata kunci lima", "kata kunci enam", "kata kunci tujuh", "kata kunci delapan"],
  "topic": "Topik utama",
  "narration": "Narasi lengkap dengan pembuka menarik yang alami",
  "fact_check_notes": ["Catatan klaim dan batas kepastiannya"],
  "character": "Kai si Ilmuwan",
  "scenes": [
    {{"scene_number": 1, "duration_seconds": 9, "visual_prompt": "Aksi fisik Kai yang jelas, tanpa teks", "subtitle": "Subtitle bahasa Indonesia"}}
  ]
}}
Pastikan tepat 5 adegan dan semua adegan memiliki visual_prompt serta subtitle.
"""

    gemini_error = None
    story = None
    provider_used = None
    gemini_key = os.getenv("GEMINI_API_KEY")

    # Gemini adalah provider utama. Parsing JSON DAN seluruh validasi
    # dilakukan di dalam try agar hasil yang tidak valid memicu fallback.
    if gemini_key:
        try:
            client = genai.Client(api_key=gemini_key)
            response = generate_with_retry(client, MODEL, prompt)
            if response is None:
                raise RuntimeError("Gemini gagal setelah seluruh percobaan ulang.")

            raw = response_text(response)
            if not raw:
                raise ValueError("Respons AI kosong.")

            story = validate_story(parse_json_response(raw))
            provider_used = "Gemini"
            print("Provider yang digunakan: Gemini")

        except Exception as error:
            gemini_error = error
            story = None
            print("Gemini gagal atau hasilnya tidak valid:", error)
            print("Mencoba fallback ke OpenRouter...")
    else:
        print("GEMINI_API_KEY tidak tersedia; langsung memakai OpenRouter.")

    # OpenRouter juga divalidasi sebelum dianggap berhasil.
    if story is None:
        try:
            raw = generate_with_openrouter(prompt)
            story = validate_story(parse_json_response(raw))
            provider_used = "OpenRouter"
            print("Provider yang digunakan: OpenRouter")
        except Exception as error:
            print("OpenRouter gagal atau hasilnya tidak valid:", error)
            if gemini_error is not None:
                raise RuntimeError(
                    "Gemini dan OpenRouter sama-sama gagal. "
                    f"Gemini: {gemini_error}. OpenRouter: {error}"
                ) from error
            raise

    story["research_summary"] = ""
    story["research_sources"] = []
    story["research_source_count"] = 0
    story["ai_provider"] = provider_used

    story_file.write_text(
        json.dumps(story, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )
    print("STORY GENERATED:", story["title"])
    return story, timestamp


# GENERATE AUDIO DENGAN ARBOTTS
# ==================================================

def generate_audio(story, timestamp):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    audio_path = OUTPUT_DIR / f"kai_{timestamp}.wav"

    if audio_path.exists() and audio_path.stat().st_size > 1000:
        print("Audio sudah ada, melanjutkan:", audio_path)
        return audio_path

    print("Membuat narasi suara...")

    synthesizer = ArboTTS(tier="omar-int8")

    synthesizer.synthesize(
        text=story["narration"],
        output_path=str(audio_path),
        language="id",
        speed=0.85
    )

    if not audio_path.exists() or audio_path.stat().st_size < 1000:
        raise RuntimeError(
            "Audio gagal dibuat atau ukuran file terlalu kecil."
        )

    return audio_path


# ==================================================
# MEMBACA HASIL GAMBAR CLOUDFLARE
# ==================================================

def extract_image_bytes(response_data):
    # Cloudflare dapat mengembalikan PNG secara langsung.
    if response_data.startswith(b"\x89PNG\r\n\x1a\n"):
        return response_data

    # Beberapa respons mengembalikan JSON berisi base64.
    try:
        result = json.loads(
            response_data.decode("utf-8")
        )

        image_base64 = result.get("result", {}).get("image")

        if not image_base64:
            image_base64 = result.get("image")

        if image_base64:
            image_data = base64.b64decode(image_base64)

            if image_data.startswith(b"\x89PNG\r\n\x1a\n"):
                return image_data

    except (
        json.JSONDecodeError,
        UnicodeDecodeError,
        ValueError,
        TypeError
    ):
        pass

    raise RuntimeError(
        "Respons Cloudflare bukan PNG atau JSON gambar yang valid."
    )


# ==================================================
# GENERATE 5 GAMBAR UNTUK 5 ADEGAN
# ==================================================

def generate_images(story, timestamp):
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)

    account_id = os.getenv("CLOUDFLARE_ACCOUNT_ID")
    api_token = os.getenv("CLOUDFLARE_API_TOKEN")

    if not account_id:
        raise RuntimeError(
            "CLOUDFLARE_ACCOUNT_ID belum diatur."
        )

    if not api_token:
        raise RuntimeError(
            "CLOUDFLARE_API_TOKEN belum diatur."
        )

    image_paths = []

    url = (
        "https://api.cloudflare.com/client/v4/accounts/"
        f"{account_id}/ai/run/"
        "@cf/black-forest-labs/flux-1-schnell"
    )

    for index, scene in enumerate(story["scenes"]):
        image_path = IMAGE_DIR / (
            f"kai_{timestamp}_{index + 1}.png"
        )

        if image_path.exists() and image_path.stat().st_size > 1000:
            print(
                f"Gambar {index + 1}/{TOTAL_IMAGES} sudah ada."
            )
            image_paths.append(image_path)
            continue

        prompt = (
            f"{CHARACTER}\n\n"
            f"Scene description: {scene['visual_prompt']}\n\n"
            "Vertical 9:16 composition, cinematic anime illustration, "
            "high detail, consistent character design, "
            "clear subject, expressive pose, "
            "no text, no watermark."
        )

        payload = json.dumps({
            "prompt": prompt[:2048]
        }).encode("utf-8")

        request = urllib.request.Request(
            url,
            data=payload,
            headers={
                "Authorization": f"Bearer {api_token}",
                "Content-Type": "application/json"
            },
            method="POST"
        )

        last_error = None

        for attempt in range(len(RETRY_DELAYS) + 1):
            try:
                print(
                    f"Membuat gambar {index + 1}/{TOTAL_IMAGES}..."
                )

                with urllib.request.urlopen(
                    request,
                    timeout=180
                ) as response:
                    response_data = response.read()

                image_data = extract_image_bytes(response_data)

                if len(image_data) < 1000:
                    raise RuntimeError(
                        "Hasil gambar terlalu kecil."
                    )

                image_path.write_bytes(image_data)

                last_error = None
                break

            except urllib.error.HTTPError as error:
                error_body = error.read().decode(
                    "utf-8",
                    errors="replace"
                )

                last_error = RuntimeError(
                    f"Cloudflare HTTP {error.code}: "
                    f"{error_body[:500]}"
                )

                print(last_error)

                if error.code not in RETRYABLE_STATUS_CODES:
                    raise last_error

            except Exception as error:
                last_error = error
                print("Gagal membuat gambar:", error)

            if attempt < len(RETRY_DELAYS):
                delay = RETRY_DELAYS[attempt]
                print(f"Mencoba ulang dalam {delay} detik...")
                time.sleep(delay)

        if last_error:
            raise RuntimeError(
                f"Gagal membuat gambar {index + 1}: {last_error}"
            )

        image_paths.append(image_path)

    if len(image_paths) != TOTAL_IMAGES:
        raise RuntimeError(
            f"Jumlah gambar salah: {len(image_paths)}."
        )

    return image_paths

# ==================================================
# MERENDER VIDEO DENGAN FFMPEG
# ==================================================

def create_video(story, timestamp, audio_path, image_paths):
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)

    output_path = VIDEO_DIR / f"kai_{timestamp}.mp4"

    if output_path.exists() and output_path.stat().st_size > 10000:
        print("Video sudah ada, proses rendering dilewati.")
        return output_path

    if len(image_paths) != TOTAL_IMAGES:
        raise ValueError(
            f"Video membutuhkan {TOTAL_IMAGES} gambar."
        )

    if not audio_path.exists():
        raise FileNotFoundError(
            f"File audio tidak ditemukan: {audio_path}"
        )

    print("Mulai merender video...")

    width = VIDEO_WIDTH
    height = VIDEO_HEIGHT
    fps = FPS
    duration = VIDEO_DURATION

    command = [
        "ffmpeg",
        "-y",
        "-filter_complex_threads",
        "1"
    ]

    # Masukkan lima gambar sebagai input video.
    for image_path in image_paths:
        command.extend([
            "-loop", "1",
            "-framerate", str(fps),
            "-t", str(CLIP_DURATION + TRANSITION_DURATION),
            "-i", str(image_path)
        ])

    # Input audio berada pada indeks 5.
    command.extend([
        "-i", str(audio_path)
    ])

    filter_parts = []

    # Persiapan masing-masing gambar.
    for index in range(TOTAL_IMAGES):
        filter_parts.append(
            f"[{index}:v]"
            f"scale={width}:{height}:"
            "force_original_aspect_ratio=increase,"
            f"crop={width}:{height},"
            f"zoompan="
            "z='min(zoom+0.0008,1.12)':"
            "x='iw/2-(iw/zoom/2)':"
            "y='ih/2-(ih/zoom/2)':"
            "d=1:"
            f"s={width}x{height}:"
            f"fps={fps},"
            "setsar=1,"
            "format=yuv420p,"
            "settb=AVTB,"
            "setpts=PTS-STARTPTS"
            f"[v{index}]"
        )

    # Gabungkan lima gambar dengan transisi.
    previous = "[v0]"

    for index in range(1, TOTAL_IMAGES):
        output_label = f"[x{index}]"

        offset = (
            CLIP_DURATION * index
            - TRANSITION_DURATION * index
        )

        filter_parts.append(
            f"{previous}[v{index}]"
            "xfade=transition=fade:"
            f"duration={TRANSITION_DURATION}:"
            f"offset={offset}"
            f"{output_label}"
        )

        previous = output_label

    # Pastikan durasi video tepat 45 detik.
    filter_parts.append(
        f"{previous}"
        f"trim=duration={duration},"
        "setpts=PTS-STARTPTS"
        "[vout]"
    )

    # Sesuaikan audio agar tidak lebih atau kurang dari video.
    filter_parts.append(
        "[5:a]"
        "aresample=async=1:first_pts=0,"
        "apad,"
        f"atrim=duration={duration},"
        "asetpts=PTS-STARTPTS"
        "[aout]"
    )

    filter_complex = ";".join(filter_parts)

    command.extend([
        "-filter_complex",
        filter_complex,

        "-map", "[vout]",
        "-map", "[aout]",

        "-t", str(duration),

        "-r", str(fps),
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "23",
        "-pix_fmt", "yuv420p",

        "-c:a", "aac",
        "-b:a", "192k",

        "-movflags", "+faststart",

        str(output_path)
    ])

    try:
        subprocess.run(
            command,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )

    except subprocess.CalledProcessError as error:
        error_message = (
            error.stderr[-5000:]
            if error.stderr
            else str(error)
        )

        print("FFmpeg gagal merender video:")
        print(error_message)

        if output_path.exists():
            output_path.unlink()

        raise RuntimeError(
            "Proses rendering FFmpeg gagal."
        ) from error

    if (
        not output_path.exists()
        or output_path.stat().st_size < 10000
    ):
        raise RuntimeError(
            "Video gagal dibuat atau ukuran file terlalu kecil."
        )

    print("Video selesai:", output_path)

    return output_path


# ==================================================
# PRODUKSI SATU VIDEO KAI
# ==================================================

def generate_one_video(index):
    print("=" * 50)
    print(f"MEMULAI VIDEO KAI KE-{index + 1}")
    print("=" * 50)

    idea_record = take_next_idea()
    idea_text = idea_record["data"].get("text") if idea_record else None
    timestamp = timestamp_for_video(index)

    try:
        if idea_text:
            print("Ide sumber: Telegram")
        else:
            print("Tidak ada ide Telegram; AI memilih topik sendiri.")

        story, timestamp = generate_story(timestamp, idea_text=idea_text)
        audio_path = generate_audio(story, timestamp)
        image_paths = generate_images(story, timestamp)
        video_path = create_video(story, timestamp, audio_path, image_paths)

        print("=" * 50)
        print("VIDEO KAI BERHASIL DIPRODUKSI")
        print("Judul:", story["title"])
        print("Topik:", story["topic"])
        print("File:", video_path)
        print("=" * 50)

        finish_idea(idea_record, True, video_path=video_path)
        return video_path

    except Exception as error:
        finish_idea(idea_record, False, error=error)
        raise


# ==================================================
# PROGRAM UTAMA
# ==================================================

if __name__ == "__main__":
    try:
        videos_per_run = int(
            os.getenv("VIDEOS_PER_RUN", "2")
        )

        if videos_per_run < 1 or videos_per_run > 16:
            raise ValueError(
                "VIDEOS_PER_RUN harus antara 1 sampai 16."
            )

        print(
            f"Target produksi: {videos_per_run} video"
        )

        for video_index in range(videos_per_run):
            generate_one_video(video_index)

        print("SEMUA PROSES PRODUKSI SELESAI.")

    except Exception as error:
        print("=" * 50)
        print("PRODUKSI GAGAL")
        print(error)
        print("=" * 50)
        raise
