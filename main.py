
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
FALLBACK_MODEL = os.getenv(
    "GEMINI_FALLBACK_MODEL",
    "gemini-3.5-flash-lite"
)

RETRY_DELAYS = [15, 30, 60, 120]
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}

OPENING_LINE = (
    "kenalin, gua Kai! dan lu pernah nggak sih kepikiran, kenapa"
)

MIN_RESEARCH_SOURCES = 2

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
        raise ValueError("Respons Gemini kosong.")

    raw = raw.strip()

    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)

    return json.loads(raw)

def generate_with_openrouter(prompt):
    api_key = os.getenv("OPENROUTER_API_KEY")

    if not api_key:
        raise RuntimeError(
            "OPENROUTER_API_KEY belum dipasang."
        )

    url = "https://openrouter.ai/api/v1/chat/completions"

    payload = {
        "model": "meta/muse-ember-1.1:free",
        "messages": [
            {
                "role": "user",
                "content": prompt
            }
        ],
        "temperature": 0.7,
        "max_tokens": 5000,
        "reasoning": {
            "effort": "low"
        }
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

    print("Menghubungi OpenRouter...")

    try:
        with urllib.request.urlopen(
            request,
            timeout=180
        ) as response:
            result = json.loads(
                response.read().decode("utf-8")
            )

        content = (
            result["choices"][0]["message"]["content"]
        )

        if not content:
            raise RuntimeError(
                "OpenRouter memberikan respons kosong."
            )

        return content.strip()

    except urllib.error.HTTPError as error:
        detail = error.read().decode(
            "utf-8",
            errors="replace"
        )

        raise RuntimeError(
            f"OpenRouter HTTP {error.code}: {detail[:1000]}"
        ) from error



# ==================================================
# GOOGLE SEARCH GROUNDING: AMBIL SUMBER ASLI
# ==================================================

def extract_grounding_sources(response):
    sources = []
    seen_urls = set()

    try:
        candidates = getattr(response, "candidates", None) or []

        for candidate in candidates:
            metadata = getattr(
                candidate,
                "grounding_metadata",
                None
            )

            if metadata is None:
                continue

            chunks = getattr(
                metadata,
                "grounding_chunks",
                None
            ) or []

            for chunk in chunks:
                web_data = getattr(chunk, "web", None)

                if web_data is None:
                    continue

                url = getattr(web_data, "uri", None)
                title = getattr(web_data, "title", None)

                if not isinstance(url, str):
                    continue

                url = url.strip()

                if not url.startswith(("https://", "http://")):
                    continue

                if url in seen_urls:
                    continue

                seen_urls.add(url)

                sources.append({
                    "title": str(
                        title or "Sumber referensi"
                    ).strip(),
                    "url": url
                })

    except Exception as error:
        print("Gagal membaca metadata sumber:", error)

    return sources


# ==================================================
# RISET TOPIK SEBELUM MENULIS NASKAH
# ==================================================

def research_topic(client):
    research_config = types.GenerateContentConfig(
        tools=[
            types.Tool(
                google_search=types.GoogleSearch()
            )
        ],
        temperature=0.3
    )

    research_prompt = f"""
Kamu adalah peneliti sains untuk kanal edukasi Indonesia
KAI SI ILMUWAN.

PILIH SATU TOPIK DARI RUANG LINGKUP INI:
{ALLOWED_TOPICS}

LAKUKAN RISET GOOGLE SEARCH SEBELUM MENULIS NASKAH.

Cari minimal 2 sumber berbeda dan relevan.
Utamakan jurnal ilmiah, universitas, lembaga penelitian,
organisasi resmi, dan publikasi sains tepercaya.

Bandingkan informasi dari beberapa sumber.
Jangan mengarang sumber, angka, penelitian, atau kutipan.
Bedakan fakta mapan, teori, dan hal yang belum pasti.

Pilih topik yang menarik dan bisa dijelaskan dalam 45 detik.

KELUARKAN DALAM BAHASA INDONESIA:

TOPIK:
Nama topik.

PERTANYAAN UTAMA:
Pertanyaan yang akan dijawab.

RINGKASAN RISET:
Penjelasan ilmiah, mekanisme penyebab, dan konteks penting.

PERBANDINGAN SUMBER:
Bagaimana sumber saling mendukung atau berbeda.

FAKTA YANG BOLEH DIUCAPKAN:
Klaim yang benar-benar didukung hasil pencarian.

HAL YANG BELUM PASTI:
Keterbatasan dan ketidakpastian.

Jangan membuat naskah video dahulu.
Jangan keluar dari ruang lingkup topik yang diberikan.
"""

    response = generate_with_retry(
        client,
        MODEL,
        research_prompt,
        config=research_config
    )

    if response is None and FALLBACK_MODEL != MODEL:
        print("Riset beralih ke model cadangan.")

        response = generate_with_retry(
            client,
            FALLBACK_MODEL,
            research_prompt,
            config=research_config
        )

    if response is None:
        raise RuntimeError(
            "Riset Google Search gagal. Produksi dihentikan."
        )

    research_text = response_text(response)
    sources = extract_grounding_sources(response)

    if len(sources) < MIN_RESEARCH_SOURCES:
        print("Sumber belum cukup. Melakukan pencarian tambahan...")

        followup_prompt = f"""
Lakukan pencarian Google Search tambahan untuk riset berikut:

{research_text}

Cari sumber independen tambahan yang relevan.
Utamakan jurnal, universitas, lembaga penelitian,
dan organisasi resmi.

Bandingkan temuan tambahan dengan riset sebelumnya.
Jangan mengarang URL atau sumber.
Jangan menulis naskah video.
"""

        followup_response = generate_with_retry(
            client,
            MODEL,
            followup_prompt,
            config=research_config
        )

        if followup_response is None and FALLBACK_MODEL != MODEL:
            followup_response = generate_with_retry(
                client,
                FALLBACK_MODEL,
                followup_prompt,
                config=research_config
            )

        if followup_response is not None:
            additional_text = response_text(followup_response)

            if additional_text:
                research_text += (
                    "\n\nHASIL PENCARIAN TAMBAHAN:\n"
                    + additional_text
                )

            known_urls = {
                item["url"] for item in sources
            }

            for source in extract_grounding_sources(
                followup_response
            ):
                if source["url"] not in known_urls:
                    sources.append(source)
                    known_urls.add(source["url"])

    if len(sources) < MIN_RESEARCH_SOURCES:
        raise RuntimeError(
            f"Riset dibatalkan: hanya ditemukan {len(sources)} "
            f"sumber unik. Minimal {MIN_RESEARCH_SOURCES} diperlukan."
        )

    print("\nRISET SELESAI")
    print("Jumlah sumber unik:", len(sources))

    for index, source in enumerate(sources, start=1):
        print(f"{index}. {source['title']}: {source['url']}")

    return {
        "research_summary": research_text,
        "research_sources": sources,
        "research_source_count": len(sources)
    }

# ==================================================
# VALIDASI CERITA DAN RISET
# ==================================================

def validate_story(story):
    if not isinstance(story, dict):
        raise ValueError("Format cerita harus berupa JSON object.")

    required = [
        "title",
        "description",
        "hashtags",
        "tags",
        "topic",
        "narration",
        "scenes"
    ]

    for field in required:
        if field not in story:
            raise ValueError(
                f"Field wajib tidak ditemukan: {field}"
            )

    narration = str(story.get("narration", "")).strip()

    if not narration.lower().startswith(OPENING_LINE):
        raise ValueError(
            "Narasi tidak diawali pembuka wajib Kai."
        )

    scenes = story.get("scenes")

    if not isinstance(scenes, list):
        raise ValueError("Scenes harus berupa list.")

    if len(scenes) != TOTAL_SCENES:
        raise ValueError(
            f"Harus tepat {TOTAL_SCENES} adegan."
        )

    for index, scene in enumerate(scenes, start=1):
        if not isinstance(scene, dict):
            raise ValueError(f"Adegan {index} tidak valid.")

        visual_prompt = str(
            scene.get("visual_prompt", "")
        ).strip()

        subtitle = str(
            scene.get("subtitle", "")
        ).strip()

        if not visual_prompt:
            raise ValueError(
                f"Visual prompt adegan {index} kosong."
            )

        if not subtitle:
            raise ValueError(
                f"Subtitle adegan {index} kosong."
            )

        scene["scene_number"] = index
        scene["duration_seconds"] = 9

    hashtags = story.get("hashtags", [])

    if not isinstance(hashtags, list):
        raise ValueError("Hashtags harus berupa list.")

    clean_hashtags = []

    for tag in hashtags:
        tag = str(tag).strip()

        if not tag:
            continue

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
        str(tag).strip()
        for tag in tags
        if str(tag).strip()
    ][:15]

    if len(story["tags"]) < 8:
        raise ValueError(
            "Minimal harus ada 8 YouTube search tags."
        )

    if not isinstance(
        story.get("fact_check_notes", []),
        list
    ):
        raise ValueError("Fact check notes harus berupa list.")

    return story


def validate_research_sources(sources):
    if not isinstance(sources, list):
        raise ValueError("Data sumber riset tidak valid.")

    unique_sources = []
    seen_urls = set()

    for source in sources:
        if not isinstance(source, dict):
            continue

        url = source.get("url")

        if not isinstance(url, str):
            continue

        url = url.strip()

        if not url.startswith(("https://", "http://")):
            continue

        if url in seen_urls:
            continue

        seen_urls.add(url)

        unique_sources.append({
            "title": str(
                source.get("title", "Sumber referensi")
            ).strip(),
            "url": url
        })

    if len(unique_sources) < MIN_RESEARCH_SOURCES:
        raise ValueError(
            f"Cerita tidak memiliki minimal {MIN_RESEARCH_SOURCES} sumber riset unik."
        )

    return unique_sources


# ==================================================
# MELANJUTKAN CERITA LAMA JIKA BENAR-BENAR VALID
# ==================================================

def load_existing_story(timestamp):
    story_file = OUTPUT_DIR / f"kai_{timestamp}.json"

    if not story_file.exists():
        return None

    try:
        story = json.loads(
            story_file.read_text(encoding="utf-8")
        )

        if not isinstance(story, dict):
            return None

        story["research_sources"] = validate_research_sources(
            story.get("research_sources", [])
        )

        if not str(
            story.get("research_summary", "")
        ).strip():
            raise ValueError("Ringkasan riset tidak ditemukan.")

        story = validate_story(story)

        story["research_source_count"] = len(
            story["research_sources"]
        )

        print(
            "Story lama valid, melanjutkan batch:",
            story_file
        )

        return story

    except (
        json.JSONDecodeError,
        OSError,
        ValueError,
        TypeError
    ) as error:
        print(
            "Story lama tidak valid, akan dibuat ulang:",
            error
        )

        return None


# ==================================================
# MEMBUAT NASKAH BERDASARKAN HASIL RISET
# ==================================================

def generate_story(timestamp):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    existing_story = load_existing_story(timestamp)

    if existing_story is not None:
        return existing_story, timestamp

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        raise RuntimeError("GEMINI_API_KEY belum dipasang!")

    client = genai.Client(api_key=api_key)

    # Tahap 1: Riset Google Search.
    research = research_topic(client)

    # Tahap 2: Penulisan naskah berdasarkan riset.
    prompt = f"""
Kamu adalah penulis naskah utama kanal KAI SI ILMUWAN.

KARAKTER:
{CHARACTER}

RUANG LINGKUP TOPIK:
{ALLOWED_TOPICS}

HASIL RISET YANG WAJIB DIGUNAKAN:
{research["research_summary"]}

SUMBER RISET:
{json.dumps(research["research_sources"], ensure_ascii=False, indent=2)}

ATURAN FAKTA:
1. Gunakan hasil riset sebagai dasar utama.
2. Jangan menambahkan klaim yang tidak didukung riset.
3. Jangan mengarang angka, penelitian, nama ilmuwan, atau kutipan.
4. Bedakan fakta mapan, teori, dan hal yang belum pasti.
5. Jika belum diketahui pasti, katakan secara jujur.
6. Jangan mengubah dugaan menjadi fakta.
7. Jangan membuat klaim sensasional yang menyesatkan.

GAYA NARASI:
- Bahasa Indonesia percakapan sehari-hari.
- Gunakan "gua" dan "lu" secara natural.
- Jangan kaku atau seperti membaca buku pelajaran.
- Boleh sedikit humor jika cocok.
- Tetap jelas, akurat, dan mudah dipahami.
- Hindari kalimat bertele-tele.

KALIMAT PEMBUKA WAJIB:
Narasi HARUS dimulai persis dengan:

"{OPENING_LINE}"

Setelah kata "kenapa", lanjutkan dengan pertanyaan spesifik
yang sesuai dengan topik video.
Jangan menambahkan salam sebelum pembuka.

FORMAT VIDEO:
- Durasi tepat 45 detik.
- Tepat 5 adegan.
- Sekitar 9 detik per adegan.
- Cerita mengalir dari pertanyaan hingga kesimpulan.
- Kai menjadi karakter utama.
- Visual anime sinematik orisinal.
- Tidak menggunakan karakter atau waralaba berhak cipta.

METADATA:
- Judul spesifik, menarik, dan jujur.
- Deskripsi dibuka dengan 1-2 kalimat menarik.
- Akhiri deskripsi dengan satu pertanyaan alami.
- Berikan 3-5 hashtag relevan.
- Berikan 8-15 YouTube search tags relevan.

VISUAL:
Setiap visual_prompt harus menggambarkan aksi fisik yang jelas.
Mudah divisualisasikan dan cocok untuk anime vertikal.
Jaga identitas Kai tetap konsisten.
Adegan pertama harus paling menarik perhatian.

KELUARKAN HANYA JSON VALID DENGAN STRUKTUR:

{{
  "title": "Judul video",
  "description": "Deskripsi bahasa Indonesia",
  "hashtags": ["#shorts", "#sains", "#edukasi"],
  "tags": [
    "kata kunci satu",
    "kata kunci dua",
    "kata kunci tiga",
    "kata kunci empat",
    "kata kunci lima",
    "kata kunci enam",
    "kata kunci tujuh",
    "kata kunci delapan"
  ],
  "topic": "Topik utama",
  "narration": "Narasi lengkap dengan pembuka wajib",
  "fact_check_notes": [
    "Klaim utama dan batas kepastiannya"
  ],
  "character": "Kai si Ilmuwan",
  "scenes": [
    {{
      "scene_number": 1,
      "duration_seconds": 9,
      "visual_prompt": "Aksi fisik Kai yang jelas",
      "subtitle": "Subtitle bahasa Indonesia"
    }}
  ]
}}

Buat tepat 5 adegan.
Pastikan pembuka narasi sesuai aturan.
"""

    response = generate_with_retry(
        client,
        MODEL,
        prompt
    )

    if response is None and FALLBACK_MODEL != MODEL:
        print("Penulisan naskah beralih ke model cadangan.")

        response = generate_with_retry(
            client,
            FALLBACK_MODEL,
            prompt
        )

    if response is None:
        raise RuntimeError(
            "Gemini gagal membuat naskah."
        )

    story = parse_json_response(
        response_text(response)
    )

    story["research_summary"] = research["research_summary"]
    story["research_sources"] = research["research_sources"]
    story["research_source_count"] = research[
        "research_source_count"
    ]

    story = validate_story(story)

    story_file = OUTPUT_DIR / f"kai_{timestamp}.json"

    story_file.write_text(
        json.dumps(
            story,
            ensure_ascii=False,
            indent=2
        ),
        encoding="utf-8"
    )

    print("STORY GENERATED:", story["title"])
    print(
        "Riset tersimpan dengan",
        story["research_source_count"],
        "sumber."
    )

    return story, timestamp


# ==================================================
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

    timestamp = timestamp_for_video(index)

    # Tahap 1: Riset dan pembuatan naskah.
    story, timestamp = generate_story(timestamp)

    # Tahap 2: Membuat audio narasi.
    audio_path = generate_audio(
        story,
        timestamp
    )

    # Tahap 3: Membuat lima gambar.
    image_paths = generate_images(
        story,
        timestamp
    )

    # Tahap 4: Merender video 45 detik.
    video_path = create_video(
        story,
        timestamp,
        audio_path,
        image_paths
    )

    print("=" * 50)
    print("VIDEO KAI BERHASIL DIPRODUKSI")
    print("Judul:", story["title"])
    print("Topik:", story["topic"])
    print("File:", video_path)
    print("=" * 50)

    return video_path


# ==================================================
# PROGRAM UTAMA
# ==================================================

if __name__ == "__main__":
    try:
        videos_per_run = int(
            os.getenv("VIDEOS_PER_RUN", "1")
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
