"""Step 2: have the local LLM turn each screenplay into 5 to 10 short descriptions of its music, plus its genre."""

import json
import re
import time

import ollama
from rapidfuzz import fuzz

from matching.common import DESCRIPTION_DIR, OLLAMA_MODEL, load_screenplays, make_parser, query_films, screenplay_text

PARTS = 8
CHARACTERS_PER_TOKEN = 4
ANSWER_TOKENS = 120
CONTEXT_MARGIN_TOKENS = 256
MIN_CONTEXT = 2048
MAX_CONTEXT = 32768
GENRE_EXCERPT_CHARACTERS = 4000
DUPLICATE_SIMILARITY = 85
MIN_DESCRIPTION_WORDS = 6
STOPWORDS = set([
    "the", "and", "for", "from", "with", "into", "onto", "over", "under", "about", "after", "before", "of", "in",
    "on", "at", "to", "by", "an", "a", "or", "but", "not", "no", "all", "his", "her", "its", "our", "their", "my",
    "your", "who", "what", "when", "where", "why", "how", "one", "two", "man", "men", "woman", "women", "boy",
    "girl", "old", "new", "big", "little", "last", "first", "day", "night", "life", "time", "story", "part", "dark",
    "good", "bad", "great", "world", "love", "war", "king", "mister", "miss", "mrs", "doctor", "captain",
])

PART_PROMPT = (
    "You are helping a film composer. Below is part {number} of {total} of a screenplay, in story order.\n"
    "Write ONE sentence of 15 to 30 words describing the score music that fits this part: its mood, tempo, "
    "instruments and intensity. Describe only the sound of the music. Do not mention the film title, any "
    "character or place names, or plot events.\n\n"
    "SCREENPLAY PART:\n{text}\n\n"
    "Now write the one-sentence music description (mood, tempo, instruments, intensity; no names):"
)
RETRY_NOTE = "\nImportant: your previous answer used a name. Do not use any names at all."
GENRE_PROMPT = (
    "Below are excerpts from the beginning, middle and end of a screenplay.\n\n{text}\n\n"
    "Answer with only the genre of this film in 1 to 3 lowercase words, such as \"crime drama\" or "
    "\"romantic comedy\". No title and no names."
)


def estimated_tokens(text):
    return len(text) // CHARACTERS_PER_TOKEN + ANSWER_TOKENS + CONTEXT_MARGIN_TOKENS


def context_size(prompt):
    context = MIN_CONTEXT
    while context < estimated_tokens(prompt) and context < MAX_CONTEXT:
        context = context * 2
    return context


def fit_text(text, template, values, label, warnings):
    """Trim the text, keeping its start and end, if the prompt would not fit in MAX_CONTEXT tokens."""
    prompt = template.format(text=text, **values)
    needed = estimated_tokens(prompt)
    if needed <= MAX_CONTEXT:
        return text
    spare_characters = (needed - MAX_CONTEXT) * CHARACTERS_PER_TOKEN
    keep = max(len(text) - spare_characters, 0) // 2
    message = label + ": prompt needs about " + str(needed) + " tokens, more than " + str(MAX_CONTEXT) + "; trimmed the middle"
    print("  WARNING " + message)
    warnings.append(message)
    return text[:keep] + "\n[...]\n" + text[len(text) - keep:]


def ask(prompt):
    options = {"num_ctx": context_size(prompt), "temperature": 0.4, "num_predict": ANSWER_TOKENS}
    response = ollama.generate(model=OLLAMA_MODEL, prompt=prompt, options=options)
    return response["response"].strip()


def clean(answer):
    """The first non-empty line, without quotes or a leading label."""
    for line in answer.splitlines():
        line = line.strip().strip("\"'*")
        line = re.sub(r"^(music description|description)\s*:\s*", "", line, flags=re.IGNORECASE)
        if line:
            return line.strip("\"' ")
    return ""


def banned_pattern(film, characters):
    """Whole-word, case-insensitive pattern for title words and character names, skipping common words."""
    words = []
    for source in [film] + characters:
        for word in re.findall(r"[A-Za-z][A-Za-z'\-]*", source):
            word = re.sub(r"'s$", "", word.lower())
            if len(word) <= 2 or word in STOPWORDS or word in words:
                continue
            words.append(re.escape(word))
    if not words:
        return None
    return re.compile(r"\b(" + "|".join(words) + r")\b(['\u2019]s\b)?", re.IGNORECASE)


def remove_banned(text, pattern):
    text = pattern.sub("", text)
    text = re.sub(r"(^|\s)['\u2019]s\b", " ", text)
    text = re.sub(r"\s+([,.;:])", r"\1", text)
    return re.sub(r"\s{2,}", " ", text).strip(" ,;")


def split_parts(text):
    """PARTS pieces of about equal length, cut at line breaks."""
    lines = text.splitlines()
    target = len(text) / PARTS
    parts = []
    current = []
    size = 0
    for line in lines:
        current.append(line)
        size += len(line) + 1
        if size >= target and len(parts) < PARTS - 1:
            parts.append("\n".join(current))
            current = []
            size = 0
    if current:
        parts.append("\n".join(current))
    return parts


def describe_part(film, number, part, pattern, warnings):
    values = {"number": number, "total": PARTS}
    part = fit_text(part, PART_PROMPT, values, film + " part " + str(number), warnings)
    prompt = PART_PROMPT.format(text=part, **values)
    description = clean(ask(prompt))
    if pattern is not None and pattern.search(description):
        description = clean(ask(prompt + RETRY_NOTE))
        if pattern.search(description):
            description = remove_banned(description, pattern)
            warnings.append(film + " part " + str(number) + ": names removed after a retry")
    if len(description.split()) < MIN_DESCRIPTION_WORDS:
        warnings.append(film + " part " + str(number) + ": dropped a description that was too short")
        return None
    return description


def clean_genre(genre):
    """Lowercase English letters only; the model sometimes slips into other scripts."""
    genre = re.sub(r"[^a-z \-]", " ", genre.lower())
    return " ".join(genre.split()[:3])


def genre_of(film, text, pattern):
    middle = len(text) // 2
    excerpt = (
        text[:GENRE_EXCERPT_CHARACTERS] + "\n[...]\n"
        + text[middle:middle + GENRE_EXCERPT_CHARACTERS] + "\n[...]\n"
        + text[len(text) - GENRE_EXCERPT_CHARACTERS:]
    )
    genre = clean_genre(clean(ask(GENRE_PROMPT.format(text=excerpt))))
    if pattern is not None:
        genre = remove_banned(genre, pattern)
    genre = " ".join(genre.split()[:3])
    if not genre:
        genre = "drama"
    return genre


def is_duplicate(description, kept):
    for other in kept:
        if fuzz.token_set_ratio(description, other) >= DUPLICATE_SIMILARITY:
            return True
    return False


def main():
    parser = make_parser(__doc__)
    args = parser.parse_args()
    screenplays = load_screenplays()
    DESCRIPTION_DIR.mkdir(parents=True, exist_ok=True)

    for film in query_films(args, screenplays):
        target = DESCRIPTION_DIR / (film + ".json")
        if target.exists() and not args.force:
            continue
        started = time.time()
        text = screenplay_text(film)
        pattern = banned_pattern(film, screenplays[film]["characters"])
        warnings = []
        descriptions = []
        number = 0
        for part in split_parts(text):
            number += 1
            try:
                description = describe_part(film, number, part, pattern, warnings)
            except Exception as error:
                warnings.append(film + " part " + str(number) + ": failed (" + type(error).__name__ + ": " + str(error)[:120] + ")")
                print("  " + warnings[-1])
                continue
            if description is None:
                continue
            if is_duplicate(description, descriptions):
                warnings.append(film + " part " + str(number) + ": dropped a near-duplicate description")
                continue
            descriptions.append(description)
        if len(descriptions) < 5:
            warnings.append(film + ": only " + str(len(descriptions)) + " descriptions")
            print("  WARNING " + warnings[-1])
        genre = genre_of(film, text, pattern)
        result = {
            "film": film,
            "model": OLLAMA_MODEL,
            "descriptions": descriptions,
            "genre": genre,
            "genre_description": "film score music for a " + genre + " film",
            "seconds": round(time.time() - started),
            "warnings": warnings,
        }
        target.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
        print(film + " (" + genre + ", " + str(result["seconds"]) + " s):")
        for description in descriptions:
            print("  - " + description)


if __name__ == "__main__":
    main()
