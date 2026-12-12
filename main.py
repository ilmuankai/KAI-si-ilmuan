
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

ALLOWED_TOPICS = """
1. Sains: fisika, kimia, biologi, astronomi, dan ilmu alam.
2. Psikologi: otak, perilaku, emosi, ingatan, persepsi, dan tidur.
3. Fenomena sehari-hari: kejadian pada tubuh, benda, makanan,
   suara, cahaya, cuaca, dan lingkungan yang dapat dijelaskan secara ilmiah.
"""

MIN_RESEARCH_SOURCES = 3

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

KEYFRAMES = [
    (1, "opening", "beginning of the action, clear readable composition"),
    (1, "ending", "later moment of the same action, visibly changed pose"),
    (2, "key", "the most expressive and informative moment of the scene"),
    (3, "key", "the most expressive and informative moment of the scene"),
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
            print(f"{model_name} sedang bermasalah: {error}")
            print(f"Mencoba lagi dalam {delay} detik...")
            time.sleep(delay)

    return None


def response_text(response):
    """Mengambil teks respons dengan aman."""
    text = getattr(response, "text", None)
    if text:
        return text.strip()

    return ""


def extract_grounding_sources(response):
    """
    Mengambil sumber asli dari metadata Google Search grounding.
    Tidak membuat atau menebak URL sumber.
    """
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

                if not url or not isinstance(url, str):
                    continue

                url = url.strip()

                if not url.startswith(("https://", "http://")):
                    continue

                if url in seen_urls:
                    continue

                seen_urls.add(url)

                sources.append({
                    "title": str(title or "Sumber referensi").strip(),
                    "url": url
                })

    except Exception as error:
        print("Peringatan saat membaca metadata sumber:", error)

    return sources


def parse_json_response(raw):
    """Membersihkan markdown fence dan membaca JSON Gemini."""
    if not raw:
        raise ValueError("Respons Gemini kosong.")

    raw = raw.strip()

    if raw.startswith("```"):
        raw = re.sub(r"^```(?:json)?\s*", "", raw)
        raw = re.sub(r"\s*```$", "", raw)

    return json.loads(raw)


def research_topic(client):
    """
    Melakukan riset dengan Google Search grounding sebelum penulisan.
    Produksi tidak dilanjutkan jika sumber unik kurang dari 3.
    """
    research_config = types.GenerateContentConfig(
        tools=[
            types.Tool(
                google_search=types.GoogleSearch()
            )
        ],
        temperature=0.3
    )

    research_prompt = f"""
Kamu adalah peneliti sains untuk kanal edukasi Indonesia KAI SI ILMUWAN.

PILIH SATU TOPIK MENARIK DARI RUANG LINGKUP INI SAJA:
{ALLOWED_TOPICS}

TUGAS:
Lakukan pencarian Google Search dan riset mendalam sebelum membuat naskah.

Cari setidaknya 3 sumber berbeda yang relevan dan dapat dipercaya.
Utamakan:
- Jurnal ilmiah atau publikasi penelitian.
- Universitas dan lembaga penelitian.
- Organisasi ilmiah atau lembaga resmi.
- Publikasi sains tepercaya.

Jangan mengarang sumber, judul penelitian, angka, atau kutipan.
Bandingkan informasi dari beberapa sumber.
Jika terdapat perbedaan pendapat, jelaskan perbedaannya.
Bedakan fakta yang sudah mapan, teori, dan hal yang belum pasti.

Pilih topik yang bisa dijelaskan dengan menarik dalam video 45 detik.

KELUARKAN HASIL DALAM BAHASA INDONESIA DENGAN STRUKTUR:

TOPIK:
Nama topik yang dipilih.

PERTANYAAN UTAMA:
Pertanyaan menarik yang akan dijawab.

RINGKASAN RISET:
Penjelasan ilmiah berdasarkan sumber yang ditemukan.
Sertakan fakta utama, mekanisme penyebab, dan konteks penting.

PERBANDINGAN SUMBER:
Jelaskan bagaimana sumber-sumber yang ditemukan saling mendukung
atau memiliki perbedaan.

FAKTA YANG BOLEH DIUCAPKAN:
Daftar klaim yang didukung oleh hasil pencarian.

HAL YANG BELUM PASTI:
Daftar keterbatasan, teori, atau ketidakpastian yang perlu dijaga.

Jangan menulis naskah video dahulu.
Jangan memasukkan topik sejarah, misteri yang tidak teruji,
atau teknologi umum yang tidak masuk ruang lingkup.
"""

    response = generate_with_retry(
        client,
        MODEL,
        research_prompt,
        config=research_config
    )

    if response is None:
        if FALLBACK_MODEL == MODEL:
            raise RuntimeError(
                "Riset gagal dan model cadangan sama dengan model utama."
            )

        print("Riset beralih ke model cadangan:", FALLBACK_MODEL)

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
        print(
            f"Sumber riset baru {len(sources)}. "
            "Mencoba pencarian tambahan..."
        )

        followup_prompt = f"""
Lakukan pencarian Google Search tambahan untuk memperdalam riset berikut.

{research_text}

Cari sumber independen tambahan yang membahas topik yang sama.
Utamakan jurnal, universitas, lembaga penelitian, dan organisasi resmi.
Jangan mengulang sumber yang sama jika memungkinkan.
Bandingkan temuan tambahan dengan informasi sebelumnya.
Jangan mengarang URL atau sumber.
Tulis ringkasan tambahan dalam bahasa Indonesia.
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
            additional_sources = extract_grounding_sources(
                followup_response
            )

            if additional_text:
                research_text += (
                    "\n\nHASIL PENCARIAN TAMBAHAN:\n"
                    + additional_text
                )

            known_urls = {item["url"] for item in sources}

            for source in additional_sources:
                if source["url"] not in known_urls:
                    sources.append(source)
                    known_urls.add(source["url"])

    if len(sources) < MIN_RESEARCH_SOURCES:
        raise RuntimeError(
            "Riset dibatalkan: hanya ditemukan "
            f"{len(sources)} sumber unik. "
            f"Minimal {MIN_RESEARCH_SOURCES} sumber diperlukan. "
            "Tidak ada video yang diproduksi."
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


def validate_story(story):
    required = [
        "title",
        "description",
        "hashtags",
        "topic",
        "narration",
        "scenes"
    ]

    for field in required:
        if field not in story:
            raise ValueError(f"Field wajib tidak ditemukan: {field}")

    if not isinstance(story["scenes"], list):
        raise ValueError("Scenes harus berupa list.")

    if len(story["scenes"]) != 5:
        raise ValueError("Harus tepat 5 adegan!")

    narration = str(story.get("narration", "")).strip()

    if not narration.lower().startswith(OPENING_LINE):
        raise ValueError(
            "Narasi tidak diawali kalimat pembuka wajib Kai: "
            + OPENING_LINE
        )

    for index, scene in enumerate(story["scenes"], start=1):
        if not isinstance(scene, dict):
            raise ValueError(f"Adegan {index} tidak valid.")

        scene["scene_number"] = index
        scene["duration_seconds"] = 9

        if not str(scene.get("visual_prompt", "")).strip():
            raise ValueError(
                f"visual_prompt adegan {index} kosong."
            )

        if not str(scene.get("subtitle", "")).strip():
            raise ValueError(
                f"Subtitle adegan {index} kosong."
            )

    if not isinstance(story.get("hashtags"), list):
        story["hashtags"] = []

    hashtags = []
    for tag in story["hashtags"]:
        tag = str(tag).strip()
        if tag:
            if not tag.startswith("#"):
                tag = "#" + tag.replace(" ", "")
            if tag not in hashtags:
                hashtags.append(tag)

    story["hashtags"] = hashtags[:5]

    if len(story["hashtags"]) < 3:
        raise ValueError("Hashtag harus berjumlah minimal 3.")

    if not isinstance(story.get("tags"), list):
        story["tags"] = []

    story["tags"] = [
        str(tag).strip()
        for tag in story["tags"]
        if str(tag).strip()
    ][:15]

    if len(story["tags"]) < 8:
        raise ValueError("YouTube tags harus berjumlah minimal 8.")

    if not isinstance(story.get("fact_check_notes"), list):
        story["fact_check_notes"] = []

    return story


def generate_story(timestamp):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    existing_story = load_existing_story(timestamp)
    if existing_story is not None:
        return existing_story, timestamp

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY belum dipasang!")

    client = genai.Client(api_key=api_key)

    # Tahap 1: Riset harus selesai sebelum naskah dibuat.
    research = research_topic(client)

    # Tahap 2: Penulisan naskah berdasarkan hasil riset.
    prompt = f"""
Kamu adalah penulis naskah utama kanal KAI SI ILMUWAN.

KARAKTER:
{CHARACTER}

RUANG LINGKUP TOPIK YANG DIIZINKAN:
{ALLOWED_TOPICS}

HASIL RISET YANG WAJIB DIGUNAKAN:
{research["research_summary"]}

SUMBER RISET:
{json.dumps(research["research_sources"], ensure_ascii=False, indent=2)}

ATURAN FAKTA:
1. Gunakan hasil riset di atas sebagai dasar utama.
2. Jangan menambahkan klaim ilmiah yang tidak didukung riset.
3. Jangan mengarang angka, penelitian, nama ilmuwan, atau kutipan.
4. Bedakan fakta mapan, teori, dan hal yang belum pasti.
5. Jika suatu hal belum diketahui pasti, katakan secara jujur.
6. Jangan mengubah dugaan menjadi fakta.
7. Jangan membuat klaim sensasional yang menyesatkan.

GAYA NARASI:
- Bahasa Indonesia percakapan sehari-hari.
- Gunakan "gua" dan "lu" secara natural.
- Jangan kaku, formal, atau seperti membaca buku pelajaran.
- Boleh sedikit humor jika cocok.
- Tetap jelas, akurat, dan mudah dipahami.
- Hindari kalimat bertele-tele.

KALIMAT PEMBUKA WAJIB:
Narasi HARUS dimulai persis dengan kalimat:

"{OPENING_LINE}"

Setelah kata "kenapa", lanjutkan dengan pertanyaan spesifik
yang sesuai dengan topik video.
Jangan menambahkan salam atau kalimat lain sebelum pembuka tersebut.

FORMAT VIDEO:
- Durasi tepat 45 detik.
- Tepat 5 adegan.
- Sekitar 9 detik per adegan.
- Narasi bahasa Indonesia.
- Cerita mengalir dari pertanyaan, penjelasan, hingga kesimpulan.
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
Setiap visual_prompt harus menggambarkan aksi fisik yang jelas,
mudah divisualisasikan, dan cocok untuk anime vertikal.
Jaga identitas Kai tetap konsisten.
Scene pertama harus paling menarik perhatian.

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
  "narration": "Narasi lengkap yang dimulai dengan kalimat pembuka wajib",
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
Pastikan narasi dimulai dengan kalimat pembuka wajib.
"""

    response = generate_with_retry(client, MODEL, prompt)

    if response is None:
        if FALLBACK_MODEL == MODEL:
            raise RuntimeError(
                "Model utama gagal dan model cadangan sama dengan model utama."
            )

        print(f"Beralih ke model cadangan: {FALLBACK_MODEL}")
        response = generate_with_retry(
            client,
            FALLBACK_MODEL,
            prompt
        )

    if response is None:
        raise RuntimeError(
            "Gemini utama dan cadangan gagal membuat naskah."
        )

    story = parse_json_response(response_text(response))

    # Simpan data riset asli bersama cerita.
    story["research_summary"] = research["research_summary"]
    story["research_sources"] = research["research_sources"]
    story["research_source_count"] = research["research_source_count"]

    story = validate_story(story)

    story_file = OUTPUT_DIR / f"kai_{timestamp}.json"
    story_file.write_text(
        json.dumps(story, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    print("STORY GENERATED:", story["title"])
    print(
        "Riset tersimpan dengan",
        story["research_source_count"],
        "sumber."
    )

    return story, timestamp


def generate_audio(story, timestamp):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    audio_path = OUTPUT_DIR / f"kai_{timestamp}.wav"

    if audio_path.exists() and audio_path.stat().st_size > 1000:
        print(f"Audio sudah ada, lanjut: {audio_path}")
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
        raise RuntimeError("Audio gagal dibuat atau file terlalu kecil.")

    return audio_path


def find_existing_image(image_path):
    if image_path.exists() and image_path.stat().st_size > 1000:
        return image_path

    return None


def generate_images(story, timestamp):
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)

    if not os.getenv("CLOUDFLARE_ACCOUNT_ID"):
        raise RuntimeError("CLOUDFLARE_ACCOUNT_ID belum diatur.")

    if not os.getenv("CLOUDFLARE_API_TOKEN"):
        raise RuntimeError("CLOUDFLARE_API_TOKEN belum diatur.")

    account_id = os.getenv("CLOUDFLARE_ACCOUNT_ID")
    api_token = os.getenv("CLOUDFLARE_API_TOKEN")

    image_paths = []

    for index, keyframe in enumerate(KEYFRAMES):
        image_path = IMAGE_DIR / f"kai_{timestamp}_{index + 1}.png"

        existing_image = find_existing_image(image_path)

        if existing_image:
            print(f"Gambar {index + 1}/6 sudah ada, dilewati.")
            image_paths.append(existing_image)
            continue

        scene_number = keyframe["scene"]

        scene = story["scenes"][scene_number - 1]

        visual_prompt = scene["visual_prompt"]

        prompt = (
            f"{CHARACTER}\n\n"
            f"Scene description: {visual_prompt}\n\n"
            f"Camera framing: {keyframe['framing']}\n"
            "Vertical 9:16 composition, cinematic anime illustration, "
            "high detail, consistent character design, "
            "clear subject, no text, no watermark."
        )

        prompt = prompt[:2048]

        print(f"Membuat gambar {index + 1}/6...")

        url = (
            "https://api.cloudflare.com/client/v4/accounts/"
            f"{account_id}/ai/run/"
            "@cf/black-forest-labs/flux-1-schnell"
        )

        payload = json.dumps({
            "prompt": prompt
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
                with urllib.request.urlopen(
                    request,
                    timeout=180
                ) as response:
                    image_data = response.read()

                if not image_data:
                    raise RuntimeError("Cloudflare mengembalikan gambar kosong.")

                if image_data[:8] != b"\x89PNG\r\n\x1a\n":
                    raise RuntimeError(
                        "Respons Cloudflare bukan file PNG yang valid."
                    )

                with open(image_path, "wb") as image_file:
                    image_file.write(image_data)

                if image_path.stat().st_size < 1000:
                    raise RuntimeError("File gambar terlalu kecil.")

                last_error = None
                break

            except urllib.error.HTTPError as error:
                last_error = error
                error_body = error.read().decode(
                    "utf-8",
                    errors="replace"
                )

                print(
                    f"Cloudflare error {error.code}: {error_body[:500]}"
                )

                if error.code not in RETRYABLE_STATUS_CODES:
                    raise

            except Exception as error:
                last_error = error
                print(f"Gagal membuat gambar: {error}")

            if attempt < len(RETRY_DELAYS):
                delay = RETRY_DELAYS[attempt]
                print(f"Mencoba ulang dalam {delay} detik...")
                time.sleep(delay)

        if last_error:
            raise RuntimeError(
                f"Gagal membuat gambar {index + 1}: {last_error}"
            )

        image_paths.append(image_path)

    if len(image_paths) != 6:
        raise RuntimeError("Jumlah gambar tidak sesuai: harus 6 gambar.")

    return image_paths


def create_video(story, timestamp, audio_path, image_paths):
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)

    output_path = VIDEO_DIR / f"kai_{timestamp}.mp4"

    if output_path.exists() and output_path.stat().st_size > 10000:
        print("Video sudah ada, proses dilewati.")
        return output_path

    print("Mulai merender video...")

    width = VIDEO_WIDTH
    height = VIDEO_HEIGHT
    fps = FPS
    duration = VIDEO_DURATION

    command = ["ffmpeg", "-y"]

    for image_path in image_paths:
        command.extend([
            "-loop", "1",
            "-t", str(duration / 6 + 2),
            "-i", str(image_path)
        ])

    command.extend([
        "-i", str(audio_path)
    ])

    filter_parts = []

    for index in range(6):
        filter_parts.append(
            f"[{index}:v]"
            f"scale={width}:{height}:"
            "force_original_aspect_ratio=increase,"
            f"crop={width}:{height},"
            f"zoompan=z='min(zoom+0.0008,1.12)':"
            "d=1:"
            f"s={width}x{height}:"
            f"fps={fps},"
            "setsar=1,"
            "format=yuv420p"
            f"[v{index}]"
        )

    transition_duration = 0.5
    scene_duration = duration / 6

    previous = "[v0]"

    for index in range(1, 6):
        output_label = f"[x{index}]"

        offset = (
            scene_duration * index
            - transition_duration * index
        )

        filter_parts.append(
            f"{previous}[v{index}]"
            f"xfade=transition=fade:"
            f"duration={transition_duration}:"
            f"offset={offset}"
            f"{output_label}"
        )

        previous = output_label

    filter_parts.append(
        f"{previous}trim=duration={duration},"
        f"setpts=PTS-STARTPTS[vout]"
    )

    filter_complex = ";".join(filter_parts)

    command.extend([
        "-filter_complex", filter_complex,
        "-map", "[vout]",
        "-map", "6:a",
        "-t", str(duration),
        "-r", str(fps),
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "23",
        "-pix_fmt", "yuv420p",
        "-c:a", "aac",
        "-b:a", "192k",
        "-shortest",
        "-movflags", "+faststart",
        str(output_path)
    ])

    subprocess.run(
        command,
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE
    )

    if not output_path.exists() or output_path.stat().st_size < 10000:
        raise RuntimeError("Video gagal dibuat atau file terlalu kecil.")

    print(f"Video selesai: {output_path}")

    return output_path


def generate_one_video(index):
    print("=" * 50)
    print(f"MEMULAI VIDEO KAI KE-{index + 1}")
    print("=" * 50)

    timestamp = timestamp_for_video(index)

    story, timestamp = generate_story(timestamp)

    audio_path = generate_audio(story, timestamp)

    image_paths = generate_images(story, timestamp)

    video_path = create_video(
        story,
        timestamp,
        audio_path,
        image_paths
    )

    print("=" * 50)
    print(f"VIDEO SELESAI: {video_path}")
    print("=" * 50)

    return video_path


if __name__ == "__main__":
    try:
        videos_per_run = int(os.getenv("VIDEOS_PER_RUN", "1"))

        if videos_per_run < 1 or videos_per_run > 16:
            raise ValueError(
                "VIDEOS_PER_RUN harus antara 1 sampai 16."
            )

        print(f"Target produksi: {videos_per_run} video")

        for video_index in range(videos_per_run):
            generate_one_video(video_index)

        print("SEMUA PROSES PRODUKSI SELESAI.")

    except Exception as error:
        print(f"PRODUKSI GAGAL: {error}")
        raise
