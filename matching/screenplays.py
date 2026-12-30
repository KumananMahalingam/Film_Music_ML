"""Pair each downloaded film with a screenplay PDF, extract its text and collect its character names."""

import json
import re
from collections import Counter

import pymupdf

from matching.common import DOWNLOAD_DIR, SCREENPLAY_INDEX, SCRIPT_DIR, TEXT_CACHE_DIR, make_parser, normalize

TV_EPISODE = re.compile(r"\bS\d{1,2}E\d{1,2}\b|\bepisode\b|\bpilot\b|\s-\s\d{3}$", re.IGNORECASE)
# "Show - Episode - Writer" with no "(Year)", the naming used for episode scripts.
SERIES_NAMING = re.compile(r"^[^()]+ - [^()]+ - [^()]+$")
NOT_A_SCREENPLAY = re.compile(r"\b(bibles?|analysis|treatment|outline|breakdown|coverage)\b", re.IGNORECASE)
# The downloaded album belongs to a different work than the screenplay (checked from the album tags).
EXCLUDED_FILMS = {
    "Fargo": "the album is the 2014 TV series score, the screenplay is the 1996 film",
    "The Civil War": "the album is the 1990 documentary, the screenplay is the 2024 film",
    "Casino": "the album is David Arnold's Casino Royale score",
    "Network": "the album is SillyPost, Vol. 1 (Original Social Network Soundtrack)",
    "The Usual Suspects": "the album is a TV murder-mystery theme collection",
    "The Seventh Seal": "the album is Yasunori Mitsuda's Sailing to the World",
}
MIN_TEXT_CHARACTERS = 20000
PAGE_NUMBER = re.compile(r"^\(?\d{1,3}[A-Z]?\.?\)?$")
PAGE_NOISE = re.compile(r"^\(?(CONTINUED|MORE|CONT'D|CONTINUED:.*)\)?$", re.IGNORECASE)
SCENE_HEADING = re.compile(r"^(\d+[A-Z]?\s+)?(INT|EXT|I/E|INT\./EXT|EXT\./INT)\b")
CUE_EXTENSION = re.compile(r"\s*\((V\.O\.|O\.S\.|O\.C\.|CONT'D|CONT|OFF|V\.O|O\.S)\)\s*", re.IGNORECASE)
MIN_CUE_COUNT = 3
MAX_CUE_WORDS = 3
COMMON_WORD_SHARE = 0.2
NOT_NAMES = set([
    "OMITTED", "THRU", "VOICE", "VOICES",
    "CUT", "FADE", "DISSOLVE", "CONTINUED", "THE END", "END", "LATER", "BACK", "INTERCUT", "MONTAGE", "SUPER",
    "TITLE", "TITLES", "CREDITS", "BLACK", "INSERT", "ANGLE", "CLOSE", "WIDE", "POV", "SMASH", "MATCH", "NIGHT", "DAY",
])


def title_from_filename(stem):
    """The film title part of names like "Fargo (1996) - Joel Coen.pdf" or "PULP FICTION_ -- by ...pdf"."""
    title = re.sub(r"^\d{4}\s*-\s*", "", stem)
    title = re.split(r"\s*\(\d{4}\)|\s+-+\s+|\s+by\s+|_,|_ ", title, maxsplit=1)[0]
    return title.replace("_", " ").strip()


def extract_text(path):
    """Screenplay text without page numbers and CONTINUED markers."""
    lines = []
    document = pymupdf.open(str(path))
    for page in document:
        for line in page.get_text().splitlines():
            line = line.strip()
            if not line:
                continue
            if PAGE_NUMBER.match(line) or PAGE_NOISE.match(line):
                continue
            # Some PDFs carry every line twice.
            if lines and lines[-1] == line:
                continue
            lines.append(line)
    document.close()
    return "\n".join(lines)


def character_names(text):
    """Names from character cues: short all-caps lines, without (V.O.) and similar, seen at least 3 times."""
    counts = Counter()
    for line in text.splitlines():
        if len(line) > 30 or line != line.upper() or not re.search(r"[A-Z]", line):
            continue
        if line.endswith(":") or SCENE_HEADING.match(line):
            continue
        name = CUE_EXTENSION.sub("", line).strip(" .")
        if not name or len(name.split()) > MAX_CUE_WORDS or name in NOT_NAMES:
            continue
        if not re.match(r"^[A-Z][A-Z .'\-]*$", name):
            continue
        counts[name] += 1
    words = []
    for name, count in counts.most_common():
        if count < MIN_CUE_COUNT:
            continue
        for word in name.split():
            word = re.sub(r"'S$", "", word).strip(".'-")
            if len(word) > 1 and word not in words and word not in NOT_NAMES:
                words.append(word)
    names = []
    for word in words:
        if is_proper_noun(word, text):
            names.append(word.title())
    return names


def is_proper_noun(word, text):
    """Cue words that the script also writes in lowercase ("guard", "church", "voice") are common words, not names."""
    every = len(re.findall(r"\b" + re.escape(word) + r"\b", text, re.IGNORECASE))
    lowercase = len(re.findall(r"\b" + re.escape(word.lower()) + r"\b", text))
    return lowercase <= COMMON_WORD_SHARE * every


def find_candidates(films):
    """Film name -> list of PDF paths whose title matches it."""
    by_key = {}
    for film in films:
        by_key[normalize(film)] = film
    candidates = {}
    for path in sorted(SCRIPT_DIR.rglob("*.pdf")):
        relative = str(path.relative_to(SCRIPT_DIR))
        if TV_EPISODE.search(path.stem) or SERIES_NAMING.match(path.stem) or NOT_A_SCREENPLAY.search(relative):
            continue
        film = by_key.get(normalize(title_from_filename(path.stem)))
        if film is None:
            continue
        if film not in candidates:
            candidates[film] = []
        candidates[film].append(path)
    return candidates


def main():
    parser = make_parser(__doc__)
    args = parser.parse_args()
    films = []
    for folder in sorted(DOWNLOAD_DIR.iterdir()):
        if folder.is_dir() and any(folder.glob("*.mp3")):
            films.append(folder.name)

    index = {}
    if SCREENPLAY_INDEX.exists() and not args.force:
        index = json.loads(SCREENPLAY_INDEX.read_text(encoding="utf-8"))
    TEXT_CACHE_DIR.mkdir(parents=True, exist_ok=True)

    candidates = find_candidates(films)
    unreadable = []
    for film in sorted(candidates):
        if film in EXCLUDED_FILMS:
            index.pop(film, None)
            print(film + ": excluded (" + EXCLUDED_FILMS[film] + ")")
            continue
        if film in index:
            continue
        chosen = None
        text = ""
        # Prefer files named "Title (Year) - Writer", which are usually clean final drafts.
        ordered = []
        for path in candidates[film]:
            if "(" in path.stem:
                ordered.append(path)
        for path in candidates[film]:
            if "(" not in path.stem:
                ordered.append(path)
        for path in ordered:
            try:
                text = extract_text(path)
            except Exception as error:
                print(film + ": could not read " + path.name + " (" + type(error).__name__ + ")")
                continue
            if len(text) >= MIN_TEXT_CHARACTERS:
                chosen = path
                break
        if chosen is None:
            unreadable.append(film)
            continue
        (TEXT_CACHE_DIR / (film + ".txt")).write_text(text, encoding="utf-8")
        index[film] = {"pdf": str(chosen.relative_to(SCRIPT_DIR)), "characters": character_names(text)}
        print(film + " -> " + index[film]["pdf"] + " (" + str(len(index[film]["characters"])) + " characters)")

    SCREENPLAY_INDEX.parent.mkdir(parents=True, exist_ok=True)
    SCREENPLAY_INDEX.write_text(json.dumps(index, indent=2, ensure_ascii=False), encoding="utf-8")
    print("")
    print("Films with a readable screenplay: " + str(len(index)) + " of " + str(len(films)) + " downloaded films")
    print("Matched but unreadable (scanned or too short): " + str(len(unreadable)))
    for film in unreadable:
        print("  " + film)


if __name__ == "__main__":
    main()
