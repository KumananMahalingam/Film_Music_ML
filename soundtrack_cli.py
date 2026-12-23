"""Download soundtrack audio from YouTube as tagged MP3s and record the labels in Supabase."""

import argparse
import csv
import os
import shutil
import subprocess
import sys
from pathlib import Path

from dotenv import load_dotenv
from supabase import create_client
from yt_dlp import YoutubeDL

TABLE = "tracks"
DOWNLOAD_DIR = Path("downloads")
SEARCH_RESULTS = 5
MAX_DURATION_SECONDS = 15 * 60
COMPOSER_COLUMNS = [
    "composed_by",
    "music_by",
    "written_by",
    "written_performed_by",
    "performed_by",
]


def clean(value):
    if value is None:
        return ""
    value = value.strip()
    if value == "NA":
        return ""
    return value


def pick_composer(row):
    for column in COMPOSER_COLUMNS:
        value = clean(row.get(column))
        if value:
            return value
    return "Unknown"


def get_supabase_client():
    load_dotenv()
    url = os.getenv("SUPABASE_URL")
    key = os.getenv("SUPABASE_SERVICE_KEY")
    if not url or not key:
        print("Missing SUPABASE_URL or SUPABASE_SERVICE_KEY in .env")
        sys.exit(1)
    return create_client(url, key)


def find_video(song, film):
    query = "ytsearch" + str(SEARCH_RESULTS) + ":" + song + " " + film + " soundtrack"
    options = {"quiet": True, "no_warnings": True, "extract_flat": True}
    with YoutubeDL(options) as ydl:
        result = ydl.extract_info(query, download=False)
    entries = result.get("entries")
    if not entries:
        raise RuntimeError("no YouTube results for: " + query)

    # Long results are usually compilations or screensavers, and live streams have no duration.
    for entry in entries:
        duration = entry.get("duration")
        if duration is None:
            continue
        if duration > MAX_DURATION_SECONDS:
            continue
        video_id = entry["id"]
        url = "https://www.youtube.com/watch?v=" + video_id
        return video_id, url
    raise RuntimeError("no YouTube result shorter than 15 minutes for: " + query)


def track_exists(client, video_id):
    response = client.table(TABLE).select("id").eq("id", video_id).execute()
    return len(response.data) > 0


def song_exists(client, title, film):
    response = client.table(TABLE).select("id").eq("title", title).eq("film", film).execute()
    return len(response.data) > 0


def download_audio(url, video_id):
    options = {
        "format": "bestaudio/best",
        "outtmpl": str(DOWNLOAD_DIR / (video_id + ".source.%(ext)s")),
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "noplaylist": True,
        # YouTube downloads need a JavaScript runtime; yt-dlp only enables deno by default.
        "js_runtimes": {"deno": {}, "node": {}},
    }
    with YoutubeDL(options) as ydl:
        info = ydl.extract_info(url, download=True)
    return Path(info["requested_downloads"][0]["filepath"])


def convert_to_mp3(source, destination, title, film, composer):
    partial = destination.with_suffix(".part.mp3")
    command = [
        "ffmpeg",
        "-y",
        "-loglevel", "error",
        "-i", str(source),
        "-vn",
        "-codec:a", "libmp3lame",
        "-b:a", "128k",
        "-metadata", "title=" + title,
        "-metadata", "album=" + film,
        "-metadata", "artist=" + composer,
        str(partial),
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    source.unlink(missing_ok=True)
    if result.returncode != 0:
        partial.unlink(missing_ok=True)
        raise RuntimeError("ffmpeg failed: " + result.stderr.strip())
    partial.replace(destination)


def insert_track(client, video_id, title, film, composer, file_name, url):
    row = {
        "id": video_id,
        "title": title,
        "film": film,
        "composer": composer,
        "file_path": file_name,
        "source_url": url,
    }
    client.table(TABLE).insert(row).execute()


def process_row(client, row, seen_ids, dry_run):
    title = clean(row.get("song_name"))
    film = clean(row.get("name"))
    composer = pick_composer(row)
    if not title or not film:
        raise RuntimeError("row is missing song_name or name")

    # YouTube search results change over time, so the video ID alone can't detect a re-run.
    if song_exists(client, title, film):
        return "skipped (song already in database)"

    video_id, url = find_video(title, film)
    if video_id in seen_ids:
        return "skipped (already processed this run: " + video_id + ")"
    seen_ids.add(video_id)
    if track_exists(client, video_id):
        return "skipped (already in database: " + video_id + ")"

    file_name = video_id + ".mp3"
    mp3_path = DOWNLOAD_DIR / file_name
    if dry_run:
        return "dry-run: would save " + url + " as " + str(mp3_path)

    # An MP3 left over from a run whose insert failed is reused instead of downloaded again.
    if not mp3_path.exists():
        DOWNLOAD_DIR.mkdir(exist_ok=True)
        source_path = download_audio(url, video_id)
        convert_to_mp3(source_path, mp3_path, title, film, composer)

    insert_track(client, video_id, title, film, composer, file_name, url)
    return "saved " + str(mp3_path)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", help="path to the soundtrack CSV")
    parser.add_argument("--dry-run", action="store_true", help="search and check only; no download or insert")
    parser.add_argument("--limit", type=int, help="only process the first N rows")
    return parser.parse_args()


def main():
    args = parse_args()
    # Windows consoles can't print every song title; a crash here would stop the whole run.
    sys.stdout.reconfigure(errors="replace")
    if not args.dry_run and shutil.which("ffmpeg") is None:
        print("ffmpeg was not found on PATH")
        sys.exit(1)

    client = get_supabase_client()
    seen_ids = set()
    failures = []
    saved = 0
    skipped = 0
    processed = 0

    with open(args.csv_path, newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        for index, row in enumerate(reader):
            if args.limit is not None and processed >= args.limit:
                break
            processed += 1
            label = "[" + str(index) + "] " + clean(row.get("song_name")) + " / " + clean(row.get("name"))
            try:
                status = process_row(client, row, seen_ids, args.dry_run)
            except Exception as error:
                failures.append((label, str(error)))
                print(label + ": FAILED: " + str(error))
                continue
            if status.startswith("saved"):
                saved += 1
            if status.startswith("skipped"):
                skipped += 1
            print(label + ": " + status)

    print()
    print("Rows processed: " + str(processed))
    print("Saved: " + str(saved))
    print("Skipped: " + str(skipped))
    print("Failed: " + str(len(failures)))
    for label, error in failures:
        print("  " + label + ": " + error)


if __name__ == "__main__":
    main()
