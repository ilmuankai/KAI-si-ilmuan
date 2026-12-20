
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
VIDEO_DURATION = 27

# 27 detik x 3 gambar AI per detik = 81 gambar per video.
TOTAL_SCENES = 27
IMAGES_PER_SCENE = 3
TOTAL_IMAGES = TOTAL_SCENES * IMAGES_PER_SCENE
TRANSITION_DURATION = 0.12

# Estimasi FLUX.1 Schnell 1024x1024, 4 steps.
# 4 tile x 4.8 Neurons + 4 steps x 9.6 Neurons = 57.6.
# Nilai aktual perlu dicocokkan dengan dashboard Cloudflare.
ESTIMATED_NEURONS_PER_IMAGE = 57.6
DAILY_NEURON_LIMIT = 10000
TARGET_VIDEOS_PER_DAY = 2
ESTIMATED_DAILY_IMAGES = TOTAL_IMAGES * TARGET_VIDEOS_PER_DAY
ESTIMATED_DAILY_NEURONS = ESTIMATED_DAILY_IMAGES * ESTIMATED_NEURONS_PER_IMAGE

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
    """Ambil satu objek JSON dari respons AI, termasuk jika dibungkus markdown."""
    if not raw:
        raise ValueError("Respons AI kosong.")

    raw = str(raw).strip()
    raw = re.sub(r"^```(?:json)?\\s*", "", raw, flags=re.IGNORECASE)
    raw = re.sub(r"\\s*```$", "", raw)

    # Respons model kadang menyisipkan teks sebelum/sesudah JSON.
    decoder = json.JSONDecoder()
    start = raw.find("{")
    if start < 0:
        raise ValueError("Respons AI tidak berisi objek JSON.")

    try:
        parsed, _ = decoder.raw_decode(raw[start:])
    except json.JSONDecodeError as error:
        raise ValueError(f"JSON dari AI tidak valid: {error}") from error

    if not isinstance(parsed, dict):
        raise ValueError("Hasil AI harus berupa objek JSON.")
    return parsed

def generate_with_openrouter(prompt):
    """Provider cadangan. Gemini tetap selalu dicoba lebih dulu."""
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY belum dipasang.")

    url = "https://openrouter.ai/api/v1/chat/completions"
    payload = {
        "model": "openrouter/free",
        "messages": [{"role": "user", "content": prompt}],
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

    delays = [10, 20, 40]
    for attempt in range(len(delays) + 1):
        try:
            print(f"Menghubungi OpenRouter... percobaan {attempt + 1}/4")
            with urllib.request.urlopen(request, timeout=180) as response:
                result = json.loads(response.read().decode("utf-8"))

            choices = result.get("choices") or []
            if not choices:
                raise RuntimeError(f"OpenRouter tidak mengembalikan choices: {str(result)[:500]}")

            content = choices[0].get("message", {}).get("content", "")
            if isinstance(content, list):
                content = "".join(
                    part.get("text", "") for part in content
                    if isinstance(part, dict)
                )
            if not str(content).strip():
                raise RuntimeError("OpenRouter memberikan respons kosong.")
            return str(content).strip()

        except urllib.error.HTTPError as error:
            detail = error.read().decode("utf-8", errors="replace")
            retryable = error.code in RETRYABLE_STATUS_CODES
            message = f"OpenRouter HTTP {error.code}: {detail[:1000]}"
            if not retryable or attempt == len(delays):
                raise RuntimeError(message) from error
            print(message)
        except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
            if attempt == len(delays):
                raise RuntimeError(f"Koneksi OpenRouter gagal: {error}") from error
            print(f"Koneksi OpenRouter bermasalah: {error}")

        delay = delays[attempt]
        print(f"Mencoba OpenRouter lagi dalam {delay} detik...")
        time.sleep(delay)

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

    required = ["title", "description", "hashtags", "tags", "topic", "narration", "scenes"]
    for field in required:
        if field not in story:
            raise ValueError(f"Field wajib tidak ditemukan: {field}")

    # Tidak ada kalimat pembuka wajib. Narasi boleh dimulai dengan hook
    # yang paling cocok untuk topik, selama tetap natural dan jelas.
    if not str(story.get("narration", "")).strip():
        raise ValueError("Narasi tidak boleh kosong.")

    scenes = story.get("scenes")
    if not isinstance(scenes, list) or len(scenes) != TOTAL_SCENES:
        raise ValueError(
            f"Harus tepat {TOTAL_SCENES} adegan untuk video {VIDEO_DURATION} detik."
        )

    for index, scene in enumerate(scenes, start=1):
        if not isinstance(scene, dict):
            raise ValueError(f"Adegan {index} tidak valid.")
        if not str(scene.get("visual_prompt", "")).strip():
            raise ValueError(f"Visual prompt adegan {index} kosong.")
        if not str(scene.get("subtitle", "")).strip():
            raise ValueError(f"Subtitle adegan {index} kosong.")
        scene["scene_number"] = index
        scene["duration_seconds"] = 1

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
    story["tags"] = [str(tag).strip() for tag in tags if str(tag).strip()][:15]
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
- Buat hook pembuka yang kuat, bervariasi, dan relevan dengan topik.
- Tidak ada opening atau kalimat perkenalan yang wajib; jangan memakai pembuka yang sama terus-menerus.
- Kenalkan Kai secara natural bila cocok, tetapi jangan dipaksakan.

FORMAT VIDEO:
- Durasi narasi maksimal sekitar 27 detik (sekitar 55-65 kata; jangan terlalu cepat).
- Buat tepat 27 adegan visual, masing-masing mewakili sekitar 1 detik.
- Setiap adegan menggambarkan perubahan aksi/pose yang berkesinambungan dari adegan sebelumnya.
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
  "narration": "Narasi lengkap dengan hook natural dan bervariasi",
  "fact_check_notes": ["Catatan klaim dan batas kepastiannya"],
  "character": "Kai si Ilmuwan",
  "scenes": [
    {{"scene_number": 1, "duration_seconds": 1, "visual_prompt": "Aksi dan pose Kai pada momen ini, tanpa teks", "subtitle": "Subtitle bahasa Indonesia"}}
  ]
}}
Pastikan tepat 27 adegan dan semua adegan memiliki visual_prompt serta subtitle.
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

    # API ArboTTS v2.x menggunakan speak(), output_file, dan lang.
    synthesizer.speak(
        text=story["narration"],
        output_file=str(audio_path),
        lang="id",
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

def extract_image_bytes(response_data, content_type=""):
    """
    Terima output gambar langsung atau JSON base64 dari Cloudflare.
    Format PNG/JPEG/WebP didukung. Jika respons berisi error JSON,
    tampilkan pesan asli agar penyebabnya tidak tersembunyi.
    """
    if not response_data:
        raise RuntimeError("Cloudflare mengembalikan respons kosong.")

    # Magic bytes untuk format gambar umum.
    image_signatures = (
        b"\x89PNG\r\n\x1a\n",       # PNG
        b"\xff\xd8\xff",             # JPEG
        b"RIFF",                     # WebP (periksa WEBP di bawah)
    )

    if response_data.startswith(image_signatures[0]):
        return response_data
    if response_data.startswith(image_signatures[1]):
        return response_data
    if (
        response_data.startswith(b"RIFF")
        and len(response_data) >= 12
        and response_data[8:12] == b"WEBP"
    ):
        return response_data

    try:
        result = json.loads(response_data.decode("utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError):
        preview = response_data[:300].decode("utf-8", errors="replace")
        raise RuntimeError(
            "Respons Cloudflare bukan format gambar yang dikenali. "
            f"Content-Type={content_type!r}; awal respons={preview!r}"
        )

    # Cloudflare dapat membungkus hasil di dalam properti result.
    if isinstance(result, dict):
        if result.get("success") is False:
            messages = result.get("errors") or result.get("messages") or []
            raise RuntimeError(
                "Cloudflare mengembalikan error JSON: "
                + json.dumps(messages, ensure_ascii=False)[:1200]
            )

        image_value = None
        result_object = result.get("result")
        if isinstance(result_object, dict):
            image_value = (
                result_object.get("image")
                or result_object.get("data")
                or result_object.get("b64_json")
            )

        if not image_value:
            image_value = (
                result.get("image")
                or result.get("data")
                or result.get("b64_json")
            )

        if isinstance(image_value, str) and image_value.strip():
            encoded = image_value.strip()
            if encoded.startswith("data:") and "," in encoded:
                encoded = encoded.split(",", 1)[1]
            try:
                image_data = base64.b64decode(encoded, validate=False)
            except (ValueError, TypeError) as error:
                raise RuntimeError(
                    "Cloudflare mengirim field gambar, tetapi base64 tidak valid."
                ) from error

            if (
                image_data.startswith(image_signatures[0])
                or image_data.startswith(image_signatures[1])
                or (
                    image_data.startswith(b"RIFF")
                    and len(image_data) >= 12
                    and image_data[8:12] == b"WEBP"
                )
            ):
                return image_data

            raise RuntimeError(
                "Field gambar Cloudflare berhasil dibaca, tetapi byte hasilnya "
                "bukan PNG/JPEG/WebP yang dikenali."
            )

    raise RuntimeError(
        "Respons JSON Cloudflare tidak memiliki field gambar yang dikenali. "
        f"Content-Type={content_type!r}; awal respons="
        f"{json.dumps(result, ensure_ascii=False)[:700]}"
    )



# ==================================================
# GENERATE 5 GAMBAR UNTUK 5 ADEGAN
# ==================================================

def generate_images(story, timestamp):
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)

    account_id = os.getenv("CLOUDFLARE_ACCOUNT_ID")
    api_token = os.getenv("CLOUDFLARE_API_TOKEN")
    if not account_id:
        raise RuntimeError("CLOUDFLARE_ACCOUNT_ID belum diatur.")
    if not api_token:
        raise RuntimeError("CLOUDFLARE_API_TOKEN belum diatur.")

    image_paths = []
    url = (
        "https://api.cloudflare.com/client/v4/accounts/"
        f"{account_id}/ai/run/@cf/black-forest-labs/flux-1-schnell"
    )

    motion_phases = [
        "motion phase 1 of 3: anticipation, beginning pose, before the action",
        "motion phase 2 of 3: middle of the action, clearly changed pose and gesture",
        "motion phase 3 of 3: follow-through, ending pose after the action",
    ]

    def make_request(prompt_text):
        payload = json.dumps({"prompt": prompt_text[:2048]}).encode("utf-8")
        return urllib.request.Request(
            url,
            data=payload,
            headers={
                "Authorization": f"Bearer {api_token}",
                "Content-Type": "application/json"
            },
            method="POST"
        )

    for scene_index, scene in enumerate(story["scenes"]):
        for phase_index, phase_text in enumerate(motion_phases):
            image_number = scene_index * IMAGES_PER_SCENE + phase_index + 1
            image_path = IMAGE_DIR / f"kai_{timestamp}_{image_number:03d}.png"

            if image_path.exists() and image_path.stat().st_size > 1000:
                print(f"Gambar {image_number}/{TOTAL_IMAGES} sudah ada; dilewati.")
                image_paths.append(image_path)
                continue

            prompt = (
                f"{CHARACTER}\n\n"
                f"Scene action: {scene['visual_prompt']}\n"
                f"Animation progression: {phase_text}.\n\n"
                "One frame in a continuous 2D anime animation. Keep the exact same "
                "Kai identity, face, hairstyle, eye shape, body proportions, white "
                "lab coat and purple accents. Keep the same camera angle, composition, "
                "lighting and background across these three frames. Change only the "
                "body pose, facial expression, hands or small moving objects according "
                "to the motion phase. Natural anime motion, clean line art, vertical "
                "9:16 composition, no text, no subtitles, no watermark."
            )
            safe_prompt = (
                f"{CHARACTER}\n\nFamily-friendly anime science classroom. "
                f"{scene['visual_prompt']}. {phase_text}. Same recognizable Kai, "
                "black hair, white lab coat with purple accents. Consistent camera "
                "and scene, clear pose progression, vertical composition, "
                "no lettering, no watermark."
            )
            ultra_safe_prompt = (
                "Family-friendly 2D anime illustration of the same friendly young "
                "male scientist Kai, black hair, white laboratory coat with purple "
                "accents, in a bright clean science classroom. "
                f"{phase_text}. Simple clear pose, vertical composition, "
                "no text, no watermark."
            )

            last_error = None
            fallback_level = 0
            attempt = 0

            while attempt <= len(RETRY_DELAYS):
                active_prompt = (
                    prompt if fallback_level == 0
                    else safe_prompt if fallback_level == 1
                    else ultra_safe_prompt
                )
                request = make_request(active_prompt)

                try:
                    print(
                        f"Membuat gambar {image_number}/{TOTAL_IMAGES} "
                        f"(adegan {scene_index + 1}/{TOTAL_SCENES}, "
                        f"fase {phase_index + 1}/{IMAGES_PER_SCENE})..."
                    )
                    with urllib.request.urlopen(request, timeout=180) as response:
                        response_data = response.read()
                        response_content_type = response.headers.get(
                            "Content-Type", ""
                        )

                    image_data = extract_image_bytes(
                        response_data, content_type=response_content_type
                    )
                    if len(image_data) < 1000:
                        raise RuntimeError("Hasil gambar terlalu kecil.")

                    image_path.write_bytes(image_data)
                    last_error = None
                    break

                except urllib.error.HTTPError as error:
                    error_body = error.read().decode("utf-8", errors="replace")
                    is_nsfw_rejection = (
                        error.code == 400
                        and ("8007" in error_body or "NSFW" in error_body.upper())
                    )
                    if is_nsfw_rejection and fallback_level < 2:
                        fallback_level += 1
                        last_error = None
                        print(
                            "Cloudflare menolak prompt gambar (8007). "
                            f"Beralih ke prompt cadangan tingkat {fallback_level}."
                        )
                        continue

                    last_error = RuntimeError(
                        f"Cloudflare HTTP {error.code}: {error_body[:500]}"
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
                attempt += 1

            if last_error:
                raise RuntimeError(
                    f"Gagal membuat gambar {image_number}: {last_error}"
                )
            image_paths.append(image_path)

    if len(image_paths) != TOTAL_IMAGES:
        raise RuntimeError(
            f"Jumlah gambar salah: {len(image_paths)}; seharusnya {TOTAL_IMAGES}."
        )

    estimated_video_neurons = TOTAL_IMAGES * ESTIMATED_NEURONS_PER_IMAGE
    print(
        f"Estimasi Cloudflare untuk video ini: {estimated_video_neurons:,.1f} "
        f"Neurons ({TOTAL_IMAGES} gambar x {ESTIMATED_NEURONS_PER_IMAGE})."
    )
    print(
        f"Estimasi dua video per hari: {ESTIMATED_DAILY_NEURONS:,.1f}/"
        f"{DAILY_NEURON_LIMIT:,} Neurons."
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
            f"Video membutuhkan {TOTAL_IMAGES} gambar, tersedia {len(image_paths)}."
        )
    if not audio_path.exists():
        raise FileNotFoundError(f"File audio tidak ditemukan: {audio_path}")

    print("Mulai merender urutan gambar menjadi animasi...")
    width, height, fps, duration = VIDEO_WIDTH, VIDEO_HEIGHT, FPS, VIDEO_DURATION

    # Satu gambar AI mewakili 1/3 detik. Concat demuxer menghindari
    # membuka 81 input FFmpeg sekaligus sehingga lebih hemat RAM.
    frame_list_path = VIDEO_DIR / f"frames_{timestamp}.txt"
    frame_duration = 1.0 / IMAGES_PER_SCENE

    def concat_quote(path):
        # Nama file yang dibuat program tidak mengandung tanda petik tunggal.
        return "'" + str(Path(path).resolve()).replace("\\", "\\\\") + "'"

    lines = []
    for image_path in image_paths:
        lines.append(f"file {concat_quote(image_path)}")
        lines.append(f"duration {frame_duration:.9f}")

    # Tambahkan dua frame terakhir sebagai look-ahead untuk minterpolate;
    # hasil akhir tetap dipotong tepat 27 detik.
    lines.append(f"file {concat_quote(image_paths[-1])}")
    lines.append(f"file {concat_quote(image_paths[-1])}")
    frame_list_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    command = [
        "ffmpeg", "-y",
        "-f", "concat", "-safe", "0",
        "-i", str(frame_list_path),
        "-i", str(audio_path),
        "-filter_complex_threads", "1",
        "-filter_complex",
        (
            f"[0:v]scale={width}:{height}:"
            "force_original_aspect_ratio=increase,"
            f"crop={width}:{height},"
            "zoompan="
            "z='min(zoom+0.00025,1.06)':"
            "x='iw/2-(iw/zoom/2)':"
            "y='ih/2-(ih/zoom/2)':"
            f"d=1:s={width}x{height}:fps={IMAGES_PER_SCENE},"
            "minterpolate=fps=25:mi_mode=mci:mc_mode=aobmc:"
            "me_mode=bidir:vsbmc=1,"
            "setsar=1,format=yuv420p,settb=AVTB,"
            f"setpts=PTS-STARTPTS,trim=duration={duration}[vout];"
            "[1:a]aresample=async=1:first_pts=0,apad,"
            f"atrim=duration={duration},asetpts=PTS-STARTPTS[aout]"
        ),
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
    ]

    try:
        subprocess.run(
            command, check=True,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        )
    except subprocess.CalledProcessError as error:
        error_message = error.stderr[-5000:] if error.stderr else str(error)
        print("FFmpeg gagal merender video:")
        print(error_message)
        if output_path.exists():
            output_path.unlink()
        raise RuntimeError("Proses rendering FFmpeg gagal.") from error
    finally:
        if frame_list_path.exists():
            frame_list_path.unlink()

    if not output_path.exists() or output_path.stat().st_size < 10000:
        raise RuntimeError("Video gagal dibuat atau ukuran file terlalu kecil.")

    print("Video selesai:", output_path)
    print(
        f"Durasi target: {duration} detik | FPS output: {fps} | "
        f"Gambar AI: {len(image_paths)} | gambar AI per detik: {IMAGES_PER_SCENE}"
    )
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

        if videos_per_run < 1:
            raise ValueError("VIDEOS_PER_RUN minimal 1.")
        if videos_per_run > TARGET_VIDEOS_PER_DAY:
            print(
                f"VIDEOS_PER_RUN={videos_per_run} melebihi target kuota. "
                f"Dibatasi menjadi {TARGET_VIDEOS_PER_DAY} video dalam satu run."
            )
            videos_per_run = TARGET_VIDEOS_PER_DAY

        print(f"Target produksi: {videos_per_run} video")
        print(
            f"Setelan: {VIDEO_DURATION} detik/video, "
            f"{IMAGES_PER_SCENE} gambar AI/detik, {TOTAL_IMAGES} gambar/video, "
            f"output {FPS} FPS."
        )
        print(
            f"Estimasi Neurons batch ini: "
            f"{videos_per_run * TOTAL_IMAGES * ESTIMATED_NEURONS_PER_IMAGE:,.1f}."
        )
        if videos_per_run == TARGET_VIDEOS_PER_DAY:
            print(
                f"Estimasi dua video: {ESTIMATED_DAILY_NEURONS:,.1f} "
                f"dari {DAILY_NEURON_LIMIT:,} Neurons/hari."
            )
        elif videos_per_run > TARGET_VIDEOS_PER_DAY:
            print(
                "PERINGATAN: batch ini melebihi target dua video/hari; "
                "estimasi pemakaian dapat melewati kuota gratis."
            )

        # Jalankan pemulihan sekali saat proses dimulai. Jangan memanggilnya
        # setiap mengambil ide, agar ide video pertama tidak direbut ulang
        # oleh video kedua dalam satu batch.
        IDE_DIR.mkdir(parents=True, exist_ok=True)
        recover_processing_ideas()

        for video_index in range(videos_per_run):
            generate_one_video(video_index)

        print("SEMUA PROSES PRODUKSI SELESAI.")

    except Exception as error:
        print("=" * 50)
        print("PRODUKSI GAGAL")
        print(error)
        print("=" * 50)
        raise
