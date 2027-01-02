"""Shared paths, settings and helpers for matching soundtrack tracks to screenplays."""

import argparse
import json
import os
import random
import re
from pathlib import Path

from dotenv import load_dotenv

PROJECT_DIR = Path(__file__).resolve().parent.parent
DOWNLOAD_DIR = PROJECT_DIR / "downloads"
SCRIPT_DIR = PROJECT_DIR / "Script Library"
CACHE_DIR = PROJECT_DIR / "cache"
TEXT_CACHE_DIR = CACHE_DIR / "screenplays"
SCREENPLAY_INDEX = CACHE_DIR / "screenplays.json"
FAILED_TRACKS = CACHE_DIR / "failed_tracks.txt"
RESULTS_DIR = PROJECT_DIR / "results"

load_dotenv(PROJECT_DIR / ".env")
# Prompt style for step 2: "original" (default), "palette", "caption", "chain" or "caption_only" (a caption
# without the film-level palette). Each style has its own description cache and result files, so styles can
# be compared without overwriting each other.
DESCRIPTION_STYLE = os.environ.get("DESCRIPTION_STYLE", "original").strip() or "original"
DESCRIPTION_STYLES = ["original", "palette", "caption", "chain", "caption_only"]
PALETTE_STYLES = ["palette", "caption", "chain"]
# Styles that produce short comma-separated captions instead of sentences.
CAPTION_STYLES = ["caption", "chain", "caption_only"]
if DESCRIPTION_STYLE not in DESCRIPTION_STYLES:
    raise SystemExit("Unknown DESCRIPTION_STYLE " + DESCRIPTION_STYLE + ". Styles: " + ", ".join(DESCRIPTION_STYLES))
STYLE_SUFFIX = "" if DESCRIPTION_STYLE == "original" else "_" + DESCRIPTION_STYLE
DESCRIPTION_DIR = CACHE_DIR / ("descriptions" + STYLE_SUFFIX)
# The Hugging Face copy of laion/larger_clap_music maps every text to nearly the same vector, so its sibling is the default.
CLAP_MODEL = os.environ.get("CLAP_MODEL", "laion/larger_clap_music_and_speech")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "qwen2.5:3b")
AUDIO_CACHE_DIR = CACHE_DIR / "audio" / CLAP_MODEL.replace("/", "__")

TEST_FILMS = ["The Godfather", "Schindler's List", "Jurassic Park"]
TEST_DISTRACTORS = 10
TEST_SEED = 7


def device():
    """The GPU when PyTorch can see one, otherwise the CPU."""
    import torch

    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def normalize(text):
    """Lowercase letters and digits only, without a leading "the", for comparing titles."""
    text = text.lower().replace("&", " and ")
    text = re.sub(r"[^a-z0-9 ]", "", text)
    text = re.sub(r"^(the|a|an) ", "", text.strip())
    return re.sub(r"\s+", "", text)


def make_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--film", action="append", help="Only this film (repeatable). Use the downloads folder name.")
    parser.add_argument("--test", action="store_true", help="The 3 test films, with a small pool of distractor films.")
    parser.add_argument("--force", action="store_true", help="Redo work that is already cached.")
    return parser


def load_screenplays():
    """Film name -> {pdf, characters} for every film paired with a readable screenplay."""
    if not SCREENPLAY_INDEX.exists():
        raise SystemExit("No screenplay index yet. Run: python -m matching.screenplays")
    return json.loads(SCREENPLAY_INDEX.read_text(encoding="utf-8"))


def screenplay_text(film):
    return (TEXT_CACHE_DIR / (film + ".txt")).read_text(encoding="utf-8")


def query_films(args, screenplays):
    """Screenplays to describe and evaluate: --film names, the test films, or all of them."""
    names = sorted(screenplays)
    if args.test:
        names = TEST_FILMS
    if args.film:
        names = args.film
    films = []
    for name in names:
        if name in screenplays:
            films.append(name)
        else:
            print("No readable screenplay for " + name + ", skipping")
    return films


def pool_films(args, screenplays):
    """Films whose tracks are ranked: every screenplay film, or in --test the test films plus a few distractors."""
    if not args.test and not args.film:
        return sorted(screenplays)
    films = query_films(args, screenplays)
    if args.test:
        others = []
        for name in sorted(screenplays):
            if name not in films:
                others.append(name)
        chosen = random.Random(TEST_SEED).sample(others, min(TEST_DISTRACTORS, len(others)))
        for name in sorted(chosen):
            films.append(name)
    return films


def film_tracks(film):
    """(track id, title, mp3 path) for each MP3 in the film's downloads folder, in album order."""
    tracks = []
    folder = DOWNLOAD_DIR / film
    if not folder.exists():
        return tracks
    for path in sorted(folder.glob("*.mp3")):
        title = re.sub(r"^\d+\s*-\s*", "", path.stem)
        tracks.append((film + "/" + path.stem, title, path))
    return tracks


def vector_path(film, path):
    return AUDIO_CACHE_DIR / film / (path.stem + ".npy")
