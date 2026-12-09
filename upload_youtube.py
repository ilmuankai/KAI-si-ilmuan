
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

    title = data.get("title", "Kai si Ilmuwan")
    description = data.get("description", "")
    hashtags = data.get("hashtags", [])

    if isinstance(hashtags, list):
        hashtags = " ".join(hashtags)

    description = f"{description}\n\n{hashtags}".strip()

    return title[:100], description[:5000]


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
    title, description = get_metadata(video_path)

    body = {
        "snippet": {
            "title": title,
            "description": description,
            "categoryId": "27",
        },
        "status": {
            "privacyStatus": "private",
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
    "privacyStatus": "public",


if __name__ == "__main__":
    main()
  
