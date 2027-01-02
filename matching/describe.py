"""Step 2: have the local LLM turn each screenplay into 5 to 10 short descriptions of its music, plus its genre."""

import json
import re
import sys
import time

import ollama
from rapidfuzz import fuzz

from matching.common import (
    CAPTION_STYLES, DESCRIPTION_DIR, DESCRIPTION_STYLE, OLLAMA_MODEL, PALETTE_STYLES, load_screenplays, make_parser,
    query_films, screenplay_text,
)

PARTS = 8
CHARACTERS_PER_TOKEN = 4
ANSWER_TOKENS = 120
CONTEXT_MARGIN_TOKENS = 256
MIN_CONTEXT = 2048
MAX_CONTEXT = 32768
GENRE_EXCERPT_CHARACTERS = 4000
DUPLICATE_SIMILARITY = 85
MIN_DESCRIPTION_WORDS = 6
# Short captions share most of their words, so token_set_ratio would call "timpani, brass, slow, tense" a
# duplicate of "timpani, brass, fast, tense, mysterious". Caption styles only drop near-identical strings.
CAPTION_DUPLICATE_SIMILARITY = 95
MIN_CAPTION_WORDS = 4
# Anything outside Latin letters and common typographic punctuation.
OTHER_SCRIPT = re.compile(r"[^\x00-\u024f\u2018-\u201f\u2013\u2014\u2026]")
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

# Prompt styles other than "original" first ask for the sound of the whole score (the palette), then describe
# each part within it.
STOCK_PHRASES = ["swells", "looming", "impending", "ominous atmosphere", "building to a climax", "a sense of"]
STOCK_PATTERN = re.compile(
    r"\b(swell(s|ed|ing)?|loom(s|ed|ing)?|impending|ominous atmosphere|build(s|ing)? (up )?(to|towards) a (dramatic )?climax|a sense of)\b",
    re.IGNORECASE,
)
STOCK_RETRY_NOTE = (
    "\nImportant: your previous answer used an overused phrase. Do not use: " + ", ".join(STOCK_PHRASES)
    + ". Name concrete instruments and playing styles instead."
)
PALETTE_PROMPT = (
    "Below are excerpts from the beginning, middle and end of a screenplay.\n\n{text}\n\n"
    "A composer is choosing the overall sound of this film's score, based on the story's era, place, culture "
    "and tone. Answer in exactly one line, in this form:\n"
    "Era and setting: <a few words>; Style: <a few words>; Instruments: <4 to 6 instruments>\n"
    "You may name an era, a culture or a region. Do not name the film, any character, any composer or any "
    "existing piece of music."
)
PALETTE_PART_PROMPT = (
    "You are helping a film composer. The overall sound of the score is: {palette}\n\n"
    "Below is part {number} of {total} of the screenplay, in story order.\n"
    "Write ONE sentence of 15 to 30 words describing the score music for this part. First name the "
    "instruments that lead, mostly from the overall sound, then the mood, tempo and intensity. Describe only "
    "the sound of the music. Do not mention the film title, any character names or plot events. Do not use "
    "these phrases: {stock}.\n\n"
    "SCREENPLAY PART:\n{text}\n\n"
    "Now write the one-sentence music description (instruments, mood, tempo, intensity; no names):"
)
CAPTION_PART_PROMPT = (
    "You are helping a film composer. The overall sound of the score is: {palette}\n\n"
    "Below is part {number} of {total} of the screenplay, in story order.\n"
    "{previous}"
    "Write a short music caption of 10 to 20 words for this part, like \"solo cello and harp, slow, mournful, "
    "quiet\". Start with the instruments that lead, mostly from the overall sound, then the tempo, mood and "
    "intensity, separated by commas. No full sentence, no names, no plot events. Do not use these phrases: "
    "{stock}.\n\n"
    "SCREENPLAY PART:\n{text}\n\n"
    "Now write the music caption:"
)
CAPTION_ONLY_PROMPT = (
    "You are helping a film composer. Below is part {number} of {total} of a screenplay, in story order.\n"
    "Write a short music caption of 10 to 20 words for this part, like \"solo cello and harp, slow, mournful, "
    "quiet\". Start with the instruments that lead, then the tempo, mood and intensity, separated by commas. "
    "Choose instruments that fit the story's era, place and culture. No full sentence, no names, no plot "
    "events. Do not use these phrases: {stock}.\n\n"
    "SCREENPLAY PART:\n{text}\n\n"
    "Now write the music caption:"
)
PREVIOUS_NOTE = (
    "The music of the previous part was: \"{description}\". Change the instruments, tempo or mood where the "
    "story changes.\n"
)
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


def latin_only(text):
    """The text up to the first character outside Latin scripts; the model sometimes switches to Chinese mid-sentence."""
    match = OTHER_SCRIPT.search(text)
    if match is None:
        return text
    return text[:match.start()].rstrip(" ,;:-")


def clean(answer):
    """The first non-empty line, without quotes, a leading label or text in other scripts."""
    for line in answer.splitlines():
        line = line.strip().strip("\"'*")
        line = re.sub(r"^(music description|description)\s*:\s*", "", line, flags=re.IGNORECASE)
        line = latin_only(line).strip("\"' ")
        if line:
            return line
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


def part_template(palette, previous):
    """The per-part prompt template and its values for the current DESCRIPTION_STYLE."""
    if DESCRIPTION_STYLE == "original":
        return PART_PROMPT, {}
    values = {"palette": palette, "stock": ", ".join(STOCK_PHRASES), "previous": ""}
    if DESCRIPTION_STYLE == "caption_only":
        return CAPTION_ONLY_PROMPT, {"stock": values["stock"]}
    if DESCRIPTION_STYLE == "palette":
        return PALETTE_PART_PROMPT, values
    if DESCRIPTION_STYLE == "chain":
        if previous:
            values["previous"] = PREVIOUS_NOTE.format(description=previous)
        else:
            values["previous"] = "This is the opening of the film.\n"
    return CAPTION_PART_PROMPT, values


def describe_part(film, number, part, pattern, warnings, palette="", previous=""):
    template, values = part_template(palette, previous)
    values = dict(values, number=number, total=PARTS)
    part = fit_text(part, template, values, film + " part " + str(number), warnings)
    prompt = template.format(text=part, **values)
    description = clean(ask(prompt))
    if DESCRIPTION_STYLE != "original" and STOCK_PATTERN.search(description):
        prompt = prompt + STOCK_RETRY_NOTE
        description = clean(ask(prompt))
    if pattern is not None and pattern.search(description):
        description = clean(ask(prompt + RETRY_NOTE))
        if pattern.search(description):
            description = remove_banned(description, pattern)
            warnings.append(film + " part " + str(number) + ": names removed after a retry")
    if DESCRIPTION_STYLE != "original" and STOCK_PATTERN.search(description):
        warnings.append(film + " part " + str(number) + ": kept an overused phrase after a retry")
    minimum = MIN_CAPTION_WORDS if DESCRIPTION_STYLE in CAPTION_STYLES else MIN_DESCRIPTION_WORDS
    if len(description.split()) < minimum:
        warnings.append(film + " part " + str(number) + ": dropped a description that was too short: " + description)
        return None
    return description


def clean_genre(genre):
    """Lowercase English letters only; the model sometimes slips into other scripts."""
    genre = re.sub(r"[^a-z \-]", " ", genre.lower())
    return " ".join(genre.split()[:3])


def excerpt_of(text):
    """The beginning, middle and end of the screenplay."""
    middle = len(text) // 2
    return (
        text[:GENRE_EXCERPT_CHARACTERS] + "\n[...]\n"
        + text[middle:middle + GENRE_EXCERPT_CHARACTERS] + "\n[...]\n"
        + text[len(text) - GENRE_EXCERPT_CHARACTERS:]
    )


def palette_of(text, pattern):
    """One line naming the score's era and setting, style and signature instruments."""
    palette = clean(ask(PALETTE_PROMPT.format(text=excerpt_of(text))))
    if pattern is not None:
        palette = remove_banned(palette, pattern)
    return palette


def genre_of(film, text, pattern):
    genre = clean_genre(clean(ask(GENRE_PROMPT.format(text=excerpt_of(text)))))
    if pattern is not None:
        genre = remove_banned(genre, pattern)
    genre = " ".join(genre.split()[:3])
    if not genre:
        genre = "drama"
    return genre


def is_duplicate(description, kept):
    for other in kept:
        if DESCRIPTION_STYLE in CAPTION_STYLES:
            if fuzz.ratio(description.lower(), other.lower()) >= CAPTION_DUPLICATE_SIMILARITY:
                return True
        elif fuzz.token_set_ratio(description, other) >= DUPLICATE_SIMILARITY:
            return True
    return False


def main():
    # Output redirected to a file uses the Windows code page, which can't encode every character.
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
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
        palette = ""
        if DESCRIPTION_STYLE in PALETTE_STYLES:
            palette = palette_of(text, pattern)
            print(film + " palette: " + palette, flush=True)
        number = 0
        for part in split_parts(text):
            number += 1
            previous = descriptions[-1] if descriptions else ""
            try:
                description = describe_part(film, number, part, pattern, warnings, palette, previous)
            except Exception as error:
                warnings.append(film + " part " + str(number) + ": failed (" + type(error).__name__ + ": " + str(error)[:120] + ")")
                print("  " + warnings[-1])
                continue
            if description is None:
                continue
            if is_duplicate(description, descriptions):
                warnings.append(film + " part " + str(number) + ": dropped a near-duplicate description: " + description)
                continue
            descriptions.append(description)
        if len(descriptions) < 5:
            warnings.append(film + ": only " + str(len(descriptions)) + " descriptions")
            print("  WARNING " + warnings[-1])
        genre = genre_of(film, text, pattern)
        result = {
            "film": film,
            "model": OLLAMA_MODEL,
            "style": DESCRIPTION_STYLE,
            "palette": palette,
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
