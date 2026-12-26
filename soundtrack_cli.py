"""Download each film's score album from YouTube Music as tagged MP3s and record the tracks in Supabase."""

import argparse
import csv
import os
import shutil
import subprocess
import sys
import urllib.parse
from pathlib import Path

from dotenv import load_dotenv
from supabase import create_client
from yt_dlp import YoutubeDL

TABLE = "tracks"
DOWNLOAD_DIR = Path("downloads")
ALBUM_CANDIDATES = 5
MIN_ALBUM_TRACKS = 5
MAX_NAME_LENGTH = 100
WINDOWS_RESERVED_NAMES = [
    "CON", "PRN", "AUX", "NUL",
    "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8", "COM9",
    "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9",
]
FLAT_OPTIONS = {"quiet": True, "no_warnings": True, "extract_flat": True}


def clean(value):
    if value is None:
        return ""
    value = value.strip()
    if value == "NA":
        return ""
    return value


def normalize(text):
    result = ""
    for character in text.lower():
        if character.isalnum():
            result += character
        else:
            result += " "
    return " ".join(result.split())


def safe_name(text):
    replacements = {
        ":": " -",
        "/": "-",
        "\\": "-",
        '"': "'",
        "<": "",
        ">": "",
        "|": "",
        "?": "",
        "*": "",
    }
    result = ""
    for character in text:
        if character in replacements:
            result += replacements[character]
        elif ord(character) < 32:
            result += " "
        else:
            result += character

    result = " ".join(result.split())
    result = result[:MAX_NAME_LENGTH]
    # Windows rejects names that end in a dot or space, and device names like CON.
    result = result.rstrip(". ")
    if result.upper() in WINDOWS_RESERVED_NAMES:
        result = result + "_"
    if not result:
        result = "Untitled"
    return result


def read_films(csv_path):
    films = []
    seen = set()
    with open(csv_path, newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        for row in reader:
            film = clean(row.get("name"))
            if film and film not in seen:
                seen.add(film)
                films.append(film)
    return films


def get_supabase_client():
    load_dotenv()
    url = os.getenv("SUPABASE_URL")
    key = os.getenv("SUPABASE_SERVICE_KEY")
    if not url or not key:
        print("Missing SUPABASE_URL or SUPABASE_SERVICE_KEY in .env")
        sys.exit(1)
    return create_client(url, key)


def album_title_from(playlist_title):
    title = playlist_title or ""
    if title.startswith("Album - "):
        title = title[len("Album - "):]
    return title.strip()


def find_score_album(film):
    query = film + " soundtrack"
    url = "https://music.youtube.com/search?q=" + urllib.parse.quote(query) + "#albums"
    wanted = " " + normalize(film) + " "
    with YoutubeDL(FLAT_OPTIONS) as ydl:
        results = ydl.extract_info(url, download=False)
        candidates = results.get("entries")
        if not candidates:
            raise RuntimeError("no YouTube Music albums for: " + query)

        checked = 0
        for candidate in candidates:
            if checked >= ALBUM_CANDIDATES:
                break
            checked += 1
            # Album search results point to a browse page that redirects to the album playlist.
            reference = ydl.extract_info(candidate["url"], download=False, process=False)
            album = ydl.extract_info(reference["url"], download=False)
            title = album_title_from(album.get("title"))
            tracks = list(album.get("entries") or [])
            # Skips one-track covers and albums for other films.
            if wanted not in " " + normalize(title) + " ":
                continue
            if len(tracks) < MIN_ALBUM_TRACKS:
                continue
            return title, tracks
    raise RuntimeError("no soundtrack album found for: " + film)


def artist_name(track):
    name = track.get("channel")
    if not name:
        name = track.get("uploader")
    if not name:
        return ""
    for suffix in [" - Topic", " Official"]:
        if name.endswith(suffix):
            name = name[:-len(suffix)]
    return name.strip()


def pick_composer(tracks):
    counts = {}
    best_name = "Unknown"
    best_count = 0
    for track in tracks:
        name = artist_name(track)
        if not name:
            continue
        counts[name] = counts.get(name, 0) + 1
        if counts[name] > best_count:
            best_name = name
            best_count = counts[name]
    return best_name


def film_scores(client, film):
    response = client.table(TABLE).select("score").eq("film", film).execute()
    scores = set()
    for row in response.data:
        scores.add(row["score"])
    return scores


def track_exists(client, video_id):
    response = client.table(TABLE).select("id").eq("id", video_id).execute()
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


def convert_to_mp3(source, destination, title, score, composer, track_number):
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
        "-metadata", "album=" + score,
        "-metadata", "artist=" + composer,
        "-metadata", "track=" + str(track_number),
        str(partial),
    ]
    result = subprocess.run(command, capture_output=True, text=True)
    source.unlink(missing_ok=True)
    if result.returncode != 0:
        partial.unlink(missing_ok=True)
        raise RuntimeError("ffmpeg failed: " + result.stderr.strip())
    partial.replace(destination)


def insert_track(client, video_id, film, score, track_number, title, composer, relative_path, url):
    row = {
        "id": video_id,
        "film": film,
        "score": score,
        "track_number": track_number,
        "title": title,
        "composer": composer,
        "file_path": relative_path,
        "source_url": url,
    }
    client.table(TABLE).insert(row).execute()


def save_track(client, film, score, composer, track_number, track):
    video_id = track["id"]
    title = clean(track.get("title"))
    if not title:
        title = "Track " + str(track_number)
    url = "https://music.youtube.com/watch?v=" + video_id

    # The MP3 is staged as <video_id>.mp3 so a run whose insert failed can reuse it.
    staged_path = DOWNLOAD_DIR / (video_id + ".mp3")
    if not staged_path.exists():
        DOWNLOAD_DIR.mkdir(exist_ok=True)
        source_path = download_audio(url, video_id)
        convert_to_mp3(source_path, staged_path, title, score, composer, track_number)

    file_name = str(track_number).zfill(2) + " - " + safe_name(title) + ".mp3"
    relative_path = safe_name(film) + "/" + file_name
    insert_track(client, video_id, film, score, track_number, title, composer, relative_path, url)
    final_path = DOWNLOAD_DIR / relative_path
    final_path.parent.mkdir(parents=True, exist_ok=True)
    staged_path.replace(final_path)


def process_film(client, film, dry_run):
    score, tracks = find_score_album(film)
    composer = pick_composer(tracks)
    description = "'" + score + "' by " + composer + " (" + str(len(tracks)) + " tracks)"

    # Search results can change, so a film is never filled from two different albums.
    existing_scores = film_scores(client, film)
    if existing_scores and score not in existing_scores:
        return "skipped (already has tracks from another album)", 0, 0, []

    if dry_run:
        return "dry-run: would save " + description, 0, 0, []

    saved = 0
    skipped = 0
    failures = []
    track_number = 0
    for track in tracks:
        track_number += 1
        if track_exists(client, track["id"]):
            skipped += 1
            continue
        try:
            save_track(client, film, score, composer, track_number, track)
        except Exception as error:
            failures.append("track " + str(track_number) + " (" + clean(track.get("title")) + "): " + str(error))
            continue
        saved += 1
    return "saved " + str(saved) + " of " + description, saved, skipped, failures


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", help="path to the soundtrack CSV (only the film names are used)")
    parser.add_argument("--dry-run", action="store_true", help="find the albums only; no download or insert")
    parser.add_argument("--film", action="append", help="only process this film (can be repeated)")
    parser.add_argument("--limit", type=int, help="only process the first N films")
    return parser.parse_args()


def select_films(all_films, wanted):
    if not wanted:
        return all_films
    by_name = {}
    for film in all_films:
        by_name[film.lower()] = film
    films = []
    for name in wanted:
        film = by_name.get(name.strip().lower())
        if film is None:
            print("Not in the CSV, skipping: " + name)
            continue
        films.append(film)
    return films


def main():
    args = parse_args()
    # Windows consoles can't print every title; a crash here would stop the whole run.
    sys.stdout.reconfigure(errors="replace")
    if not args.dry_run and shutil.which("ffmpeg") is None:
        print("ffmpeg was not found on PATH")
        sys.exit(1)

    client = get_supabase_client()
    films = select_films(read_films(args.csv_path), args.film)
    if args.limit is not None:
        films = films[:args.limit]

    total_saved = 0
    total_skipped = 0
    failures = []
    for film in films:
        try:
            status, saved, skipped, track_failures = process_film(client, film, args.dry_run)
        except Exception as error:
            failures.append(film + ": " + str(error))
            print(film + ": FAILED: " + str(error))
            continue
        total_saved += saved
        total_skipped += skipped
        for failure in track_failures:
            failures.append(film + ", " + failure)
        print(film + ": " + status)

    print()
    print("Films processed: " + str(len(films)))
    print("Tracks saved: " + str(total_saved))
    print("Tracks skipped (already saved): " + str(total_skipped))
    print("Failures: " + str(len(failures)))
    for failure in failures:
        print("  " + failure)


if __name__ == "__main__":
    main()
