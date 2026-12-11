import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

OUTPUT = Path("output")
VIDEO_DIR = OUTPUT / "videos"
STATE_FILE = OUTPUT / "uploaded.json"

SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]


def natural_sort_key(path):
    """Stable filename ordering; numeric parts are compared as numbers."""
    return [
        int(part) if part.isdigit() else part.casefold()
        for part in re.split(r"(\d+)", path.name)
    ]


def load_upload_state():
    if not STATE_FILE.exists():
        return {"uploaded": {}}

    try:
        with STATE_FILE.open("r", encoding="utf-8") as file:
            state = json.load(file)
    except (json.JSONDecodeError, OSError) as exc:
        raise RuntimeError(
            f"Riwayat upload tidak bisa dibaca ({STATE_FILE}). "
            "Jangan lanjut upload sebelum file ini diperbaiki."
        ) from exc

    if not isinstance(state, dict) or not isinstance(state.get("uploaded", {}), dict):
        raise RuntimeError(f"Format riwayat upload tidak valid: {STATE_FILE}")

    state.setdefault("uploaded", {})
    return state


def save_upload_state(state):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)

    # Atomic replacement prevents a partially-written JSON file.
    fd, temporary_name = tempfile.mkstemp(
        prefix="uploaded_", suffix=".tmp", dir=str(STATE_FILE.parent)
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as file:
            json.dump(state, file, ensure_ascii=False, indent=2)
            file.write("\n")
        os.replace(temporary_name, STATE_FILE)
    finally:
        if os.path.exists(temporary_name):
            os.remove(temporary_name)


def get_next_video(state):
    if not VIDEO_DIR.exists():
        return None

    videos = sorted(VIDEO_DIR.glob("*.mp4"), key=natural_sort_key)
    for video in videos:
        if video.name not in state["uploaded"]:
            return video

    return None


def get_metadata(video_path):
    json_path = OUTPUT / f"{video_path.stem}.json"

    if not json_path.exists():
        raise FileNotFoundError(f"Metadata tidak ditemukan: {json_path}")

    with json_path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    title = str(data.get("title", "Kai si Ilmuwan"))
    description = str(data.get("description", ""))
    hashtags = data.get("hashtags", [])
    tags = data.get("tags", [])

    if isinstance(hashtags, list):
        hashtags = " ".join(str(tag) for tag in hashtags)
    else:
        hashtags = str(hashtags)

    description = f"{description.strip()}\n\n{hashtags.strip()}".strip()

    if not isinstance(tags, list):
        tags = []

    clean_tags = []
    seen = set()
    total_chars = 0

    for tag in tags:
        tag = str(tag).strip()
        normalized = tag.casefold()

        if not tag or normalized in seen:
            continue
        if total_chars + len(tag) > 450:
            continue

        clean_tags.append(tag)
        seen.add(normalized)
        total_chars += len(tag)

    return title[:100], description[:5000], clean_tags


def build_youtube_client():
    required = [
        "YOUTUBE_CLIENT_ID",
        "YOUTUBE_CLIENT_SECRET",
        "YOUTUBE_REFRESH_TOKEN",
    ]
    missing = [name for name in required if not os.environ.get(name)]
    if missing:
        raise RuntimeError("GitHub Secrets belum tersedia: " + ", ".join(missing))

    credentials = Credentials(
        token=None,
        refresh_token=os.environ["YOUTUBE_REFRESH_TOKEN"],
        token_uri="https://oauth2.googleapis.com/token",
        client_id=os.environ["YOUTUBE_CLIENT_ID"],
        client_secret=os.environ["YOUTUBE_CLIENT_SECRET"],
        scopes=SCOPES,
    )

    return build("youtube", "v3", credentials=credentials)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)

    state = load_upload_state()
    video_path = get_next_video(state)

    if video_path is None:
        print("ANTREAN KOSONG: tidak ada video baru yang perlu diupload.")
        return

    title, description, tags = get_metadata(video_path)
    youtube = build_youtube_client()

    body = {
        "snippet": {
            "title": title,
            "description": description,
            "tags": tags,
            "categoryId": "27",
        },
        "status": {
            "privacyStatus": "public",
            "selfDeclaredMadeForKids": False,
        },
    }

    media = MediaFileUpload(
        str(video_path),
        mimetype="video/mp4",
        chunksize=8 * 1024 * 1024,
        resumable=True,
    )

    request = youtube.videos().insert(
        part="snippet,status",
        body=body,
        media_body=media,
    )

    # Only record the video after YouTube confirms a successful upload.
    response = request.execute()
    video_id = response.get("id")

    if not video_id:
        raise RuntimeError(
            "YouTube tidak mengembalikan video ID. "
            "Riwayat tidak ditandai selesai; periksa YouTube Studio sebelum retry."
        )

    state["uploaded"][video_path.name] = {
        "video_id": video_id,
        "title": title,
        "uploaded_at": datetime.now(timezone.utc).isoformat(),
    }
    save_upload_state(state)

    print("UPLOAD BERHASIL!")
    print("File:", video_path.name)
    print("Video ID:", video_id)
    print("Judul:", title)
    print("Jumlah tag:", len(tags))
    print("Status: PUBLIC")
    print("Riwayat tersimpan:", STATE_FILE)


if __name__ == "__main__":
    main()
