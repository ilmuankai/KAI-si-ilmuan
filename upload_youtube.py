import os
import json
from pathlib import Path

from google.oauth2.credentials import Credentials
from googleapiclient.discovery import build
from googleapiclient.http import MediaFileUpload

OUTPUT = Path("output")
VIDEO_DIR = OUTPUT / "videos"

SCOPES = ["https://www.googleapis.com/auth/youtube.upload"]


def get_latest_video():
    videos = list(VIDEO_DIR.glob("*.mp4"))

    if not videos:
        raise FileNotFoundError("Video MP4 tidak ditemukan.")

    return max(videos, key=lambda p: p.stat().st_mtime)


def get_metadata(video_path):
    json_path = OUTPUT / f"{video_path.stem}.json"

    if not json_path.exists():
        raise FileNotFoundError(f"Metadata tidak ditemukan: {json_path}")

    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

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

    # YouTube tags have a combined character limit; keep a safe margin.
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


def main():
    client_id = os.environ["YOUTUBE_CLIENT_ID"]
    client_secret = os.environ["YOUTUBE_CLIENT_SECRET"]
    refresh_token = os.environ["YOUTUBE_REFRESH_TOKEN"]

    credentials = Credentials(
        token=None,
        refresh_token=refresh_token,
        token_uri="https://oauth2.googleapis.com/token",
        client_id=client_id,
        client_secret=client_secret,
        scopes=SCOPES,
    )

    youtube = build("youtube", "v3", credentials=credentials)

    video_path = get_latest_video()
    title, description, tags = get_metadata(video_path)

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

    response = request.execute()

    print("UPLOAD BERHASIL!")
    print("Video ID:", response["id"])
    print("Judul:", title)
    print("Jumlah tag:", len(tags))
    print("Status: PUBLIC")


if __name__ == "__main__":
    main()
