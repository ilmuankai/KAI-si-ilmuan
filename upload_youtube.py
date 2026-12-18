import argparse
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

# ID video lama yang sudah terlanjur ter-upload dua kali.
KNOWN_DUPLICATES = {
    "kai_20261209_091513.mp4": ["VqswvNgqeC4"]
}


def now_utc():
    return datetime.now(timezone.utc).isoformat()


def natural_sort_key(path):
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
            f"Riwayat upload tidak bisa dibaca: {STATE_FILE}"
        ) from exc

    if not isinstance(state, dict) or not isinstance(state.get("uploaded"), dict):
        raise RuntimeError("Format uploaded.json tidak valid.")

    for filename, entry in state["uploaded"].items():
        if not isinstance(entry, dict):
            raise RuntimeError(f"Format riwayat {filename} tidak valid.")

    return state


def save_upload_state(state):
    OUTPUT.mkdir(parents=True, exist_ok=True)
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


def migrate_history(state):
    changed = False
    uploaded = state["uploaded"]

    for filename, video_ids in KNOWN_DUPLICATES.items():
        if filename not in uploaded:
            raise RuntimeError(
                f"Riwayat utama {filename} tidak ditemukan. Periksa uploaded.json."
            )
        entry = uploaded[filename]
        duplicates = entry.setdefault("duplicate_video_ids", [])
        for video_id in video_ids:
            if video_id not in duplicates:
                duplicates.append(video_id)
                changed = True

    for entry in uploaded.values():
        if entry.get("video_id") and entry.get("status") != "uploaded":
            entry["status"] = "uploaded"
            changed = True

    return changed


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
    clean_tags, seen, total_chars = [], set(), 0
    for tag in tags:
        tag = str(tag).strip()
        normalized = tag.casefold()
        if not tag or normalized in seen or total_chars + len(tag) > 450:
            continue
        clean_tags.append(tag)
        seen.add(normalized)
        total_chars += len(tag)

    return title[:100], description[:5000], clean_tags


def build_youtube_client():
    required = [
        "YOUTUBE_CLIENT_ID", "YOUTUBE_CLIENT_SECRET", "YOUTUBE_REFRESH_TOKEN"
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


def reserve_video():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    state = load_upload_state()
    changed = migrate_history(state)

    uploading = [
        name for name, entry in state["uploaded"].items()
        if entry.get("status") == "uploading"
    ]
    if uploading:
        if changed:
            save_upload_state(state)
        raise RuntimeError(
            "ADA VIDEO BERSTATUS UPLOADING: " + ", ".join(uploading)
            + ". Periksa YouTube Studio dan gunakan mode recover hanya setelah "
              "memastikan video benar-benar tidak ada di channel."
        )

    videos = sorted(VIDEO_DIR.glob("*.mp4"), key=natural_sort_key)
    video_path = next(
        (video for video in videos if video.name not in state["uploaded"]), None
    )
    if video_path is None:
        if changed:
            save_upload_state(state)
        print("ANTREAN KOSONG: tidak ada video baru.")
        return 2

    title, _, _ = get_metadata(video_path)
    state["uploaded"][video_path.name] = {
        "status": "uploading",
        "title": title,
        "reserved_at": now_utc(),
    }
    save_upload_state(state)
    print("VIDEO BERHASIL DIKUNCI.")
    print("File:", video_path.name)
    print("Judul:", title)
    print("Status: uploading")
    return 0


def upload_reserved_video():
    state = load_upload_state()
    changed = migrate_history(state)
    uploading = [
        name for name, entry in state["uploaded"].items()
        if entry.get("status") == "uploading"
    ]

    if not uploading:
        if changed:
            save_upload_state(state)
        print("TIDAK ADA VIDEO YANG DIKUNCI. Tidak ada upload.")
        return
    if len(uploading) != 1:
        raise RuntimeError(
            "Ditemukan lebih dari satu video berstatus uploading. Upload dihentikan."
        )

    filename = uploading[0]
    video_path = VIDEO_DIR / filename
    if not video_path.is_file():
        raise FileNotFoundError(f"Video yang sudah dikunci tidak ditemukan: {video_path}")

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
        str(video_path), mimetype="video/mp4", chunksize=8 * 1024 * 1024,
        resumable=True,
    )
    request = youtube.videos().insert(
        part="snippet,status", body=body, media_body=media
    )

    # Jika koneksi terputus setelah YouTube menerima video, status tetap uploading.
    # Jangan reset otomatis: lakukan pemeriksaan manual untuk mencegah duplikasi.
    response = request.execute()
    video_id = response.get("id")
    if not video_id:
        raise RuntimeError(
            "YouTube tidak mengembalikan video ID. Status tetap uploading. "
            "Periksa YouTube Studio sebelum pemulihan."
        )

    entry = state["uploaded"][filename]
    entry.update({
        "status": "uploaded",
        "video_id": video_id,
        "title": title,
        "uploaded_at": now_utc(),
    })
    save_upload_state(state)
    print("UPLOAD BERHASIL!")
    print("File:", filename)
    print("Video ID:", video_id)
    print("Judul:", title)
    print("Status: PUBLIC")


def recover_stuck_video(filename, confirmed_not_found):
    if not confirmed_not_found:
        raise RuntimeError(
            "Pemulihan dibatalkan. Tambahkan --confirm-not-found hanya setelah "
            "memastikan video tidak ada di YouTube Studio, termasuk Private dan Scheduled."
        )
    if Path(filename).name != filename or not filename.lower().endswith(".mp4"):
        raise RuntimeError("Nama file tidak valid.")

    state = load_upload_state()
    entry = state["uploaded"].get(filename)
    if not entry:
        raise RuntimeError(f"Entri {filename} tidak ditemukan di uploaded.json.")
    if entry.get("status") != "uploading":
        raise RuntimeError(
            f"Status {filename} adalah {entry.get('status')!r}, bukan uploading. "
            "Tidak diubah."
        )
    if entry.get("video_id"):
        raise RuntimeError(
            "Entri sudah memiliki video_id. Tidak aman untuk di-reset."
        )
    if not (VIDEO_DIR / filename).is_file():
        raise FileNotFoundError(f"File video tidak ditemukan: {VIDEO_DIR / filename}")

    del state["uploaded"][filename]
    save_upload_state(state)
    print("PEMULIHAN BERHASIL.")
    print("Entri reservasi macet dihapus:", filename)
    print("File MP4 tidak dihapus dan dapat di-reserve ulang.")


def main():
    parser = argparse.ArgumentParser(
        description="Antrean upload YouTube Kai si Ilmuwan"
    )
    subparsers = parser.add_subparsers(dest="mode", required=True)
    subparsers.add_parser("reserve", help="Kunci satu video baru")
    subparsers.add_parser("upload", help="Upload video yang sudah dikunci")
    recover_parser = subparsers.add_parser(
        "recover", help="Pulihkan satu reservasi macet setelah pemeriksaan manual"
    )
    recover_parser.add_argument("--filename", required=True)
    recover_parser.add_argument(
        "--confirm-not-found", action="store_true",
        help="Konfirmasi bahwa video tidak ada di YouTube Studio"
    )

    args = parser.parse_args()
    if args.mode == "reserve":
        raise SystemExit(reserve_video())
    if args.mode == "upload":
        upload_reserved_video()
    elif args.mode == "recover":
        recover_stuck_video(args.filename, args.confirm_not_found)


if __name__ == "__main__":
    main()
