
import os
import json
import urllib.request
import urllib.parse
from pathlib import Path
from datetime import datetime, timezone


BOT_TOKEN = os.environ["TELEGRAM_BOT_TOKEN"]
ALLOWED_CHAT_ID = str(os.environ["TELEGRAM_CHAT_ID"])

IDE_DIR = Path("output/ideas")
OFFSET_FILE = IDE_DIR / "telegram_offset.txt"

API_URL = f"https://api.telegram.org/bot{BOT_TOKEN}"


def telegram_request(method, params=None):
    params = params or {}

    url = f"{API_URL}/{method}"
    data = urllib.parse.urlencode(params).encode()

    request = urllib.request.Request(url, data=data)

    with urllib.request.urlopen(request, timeout=30) as response:
        result = json.loads(response.read().decode())

    if not result.get("ok"):
        raise RuntimeError(f"Telegram API error: {result}")

    return result["result"]


def load_offset():
    if not OFFSET_FILE.exists():
        return 0

    return int(OFFSET_FILE.read_text().strip() or "0")


def save_idea(message):
    text = message.get("text") or message.get("caption") or ""

    if not text.strip():
        print("Pesan tanpa teks dilewati.")
        return

    update_id = message["_update_id"]

    idea = {
        "id": update_id,
        "source": "telegram",
        "chat_id": str(message["chat"]["id"]),
        "message_id": message["message_id"],
        "received_at": datetime.now(timezone.utc).isoformat(),
        "text": text.strip(),
        "status": "pending",
        "type": "idea_or_script"
    }

    filename = IDE_DIR / f"idea_{update_id}.json"

    if filename.exists():
        print(f"Ide {update_id} sudah tersimpan.")
        return

    filename.write_text(
        json.dumps(idea, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    print(f"Ide berhasil disimpan: {filename}")


def main():
    IDE_DIR.mkdir(parents=True, exist_ok=True)

    offset = load_offset()

    print("Mengambil pesan Telegram...")
    print(f"Offset saat ini: {offset}")

    updates = telegram_request(
        "getUpdates",
        {
            "offset": offset,
            "timeout": 0,
            "allowed_updates": json.dumps(["message"])
        }
    )

    if not updates:
        print("Belum ada pesan baru.")
        return

    next_offset = offset

    for update in updates:
        update_id = update["update_id"]
        next_offset = max(next_offset, update_id + 1)

        message = update.get("message")

        if not message:
            continue

        chat_id = str(message.get("chat", {}).get("id", ""))

        if chat_id != ALLOWED_CHAT_ID:
            print("Pesan dari akun tidak diizinkan, dilewati.")
            continue

        message["_update_id"] = update_id
        save_idea(message)

    OFFSET_FILE.write_text(str(next_offset), encoding="utf-8")

    print(f"Selesai. Offset berikutnya: {next_offset}")


if __name__ == "__main__":
    main()
