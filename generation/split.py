"""Split the screenplay films into train, validation and test, keeping franchises together.

Films whose downloaded album is a different work, or mostly songs and source music, are excluded from
validation and test, and from the prior's training data. `never_train` lists films without a screenplay that
share a franchise with a validation or test film. The split is written to cache/generation/split.json.
"""

import json
import random

from generation.common import GENERATION_TEST_FILMS
from matching.common import CACHE_DIR, load_screenplays

SPLIT_PATH = CACHE_DIR / "generation" / "split.json"
SEED = 2026
TEST_SIZE = 14
VALIDATION_SIZE = 10

# The downloaded album belongs to a different work (checked from the album tags).
WRONG_ALBUMS = {
    "Casino": "album is Casino Royale (David Arnold)",
    "Network": "album is SillyPost, Vol. 1 (Original Social Network Soundtrack)",
    "The Usual Suspects": "album is a TV murder-mystery theme collection",
    "The Seventh Seal": "album is Yasunori Mitsuda's Sailing to the World",
}

# The album is mostly songs or source music rather than an original score.
SONG_ALBUMS = [
    "Apocalypse Now", "Full Metal Jacket", "Goodfellas", "Pulp Fiction", "Raging Bull", "Reservoir Dogs",
    "Some Like It Hot", "The Big Lebowski", "The Departed", "The Wolf of Wall Street", "Trainspotting",
]

# Films that share themes and must stay on the same side of the split. Films without a screenplay are listed
# too, for when they join the training data.
FRANCHISES = [
    ["The Godfather", "The Godfather - Part II"],
    ["The Terminator", "Terminator 2 - Judgment Day"],
    ["Batman Begins", "The Dark Knight", "The Dark Knight Rises"],
    ["Toy Story", "Toy Story 3"],
]

# Films used to tune the description prompts; kept out of the test set.
DESCRIPTION_DEV_FILMS = [
    "Inception", "Psycho", "Room", "Unforgiven", "Blade Runner", "Jaws", "Whiplash", "Casablanca", "Chinatown",
    "Taxi Driver", "Fight Club", "Eternal Sunshine of the Spotless Mind",
]


def groups_of(films):
    """Each film's franchise group, restricted to the given films."""
    groups = []
    seen = set()
    for film in sorted(films):
        if film in seen:
            continue
        group = [film]
        for franchise in FRANCHISES:
            if film in franchise:
                group = [member for member in franchise if member in films]
        groups.append(group)
        seen.update(group)
    return groups


def excluded_reasons():
    reasons = dict(WRONG_ALBUMS)
    for film in SONG_ALBUMS:
        reasons[film] = "album is mostly songs or source music"
    return reasons


def make_split(screenplays):
    excluded = excluded_reasons()
    films = set(film for film in screenplays if film not in excluded)
    test = set()
    for film in GENERATION_TEST_FILMS:
        for group in groups_of(films):
            if film in group:
                test.update(group)

    rng = random.Random(SEED)
    candidates = [group for group in groups_of(films - test) if not set(group) & set(DESCRIPTION_DEV_FILMS)]
    rng.shuffle(candidates)
    for group in candidates:
        if len(test) + len(group) <= TEST_SIZE:
            test.update(group)

    validation = set()
    remaining = [group for group in groups_of(films - test)]
    rng.shuffle(remaining)
    for group in remaining:
        if len(validation) + len(group) <= VALIDATION_SIZE:
            validation.update(group)

    train = films - test - validation
    held_out = test | validation
    blocked = set()
    for franchise in FRANCHISES:
        if set(franchise) & held_out:
            blocked.update(member for member in franchise if member not in screenplays)
    return {
        "seed": SEED,
        "generation_test": GENERATION_TEST_FILMS,
        "test": sorted(test),
        "validation": sorted(validation),
        "train": sorted(train),
        "never_train": sorted(blocked),
        "excluded": dict(sorted((film, excluded[film]) for film in screenplays if film in excluded)),
        "franchises": FRANCHISES,
        "description_dev": DESCRIPTION_DEV_FILMS,
    }


def load_split():
    if not SPLIT_PATH.exists():
        raise SystemExit("No split yet. Run: python -m generation.split")
    return json.loads(SPLIT_PATH.read_text(encoding="utf-8"))


def main():
    split = make_split(load_screenplays())
    SPLIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    SPLIT_PATH.write_text(json.dumps(split, indent=2, ensure_ascii=False), encoding="utf-8")
    for name in ["test", "validation", "train"]:
        print(name + " (" + str(len(split[name])) + "): " + ", ".join(split[name]))
    print("excluded (" + str(len(split["excluded"])) + "): " + ", ".join(split["excluded"]))
    print("never_train (franchise of a held-out film, no screenplay): " + ", ".join(split["never_train"]))
    print("Wrote " + str(SPLIT_PATH))


if __name__ == "__main__":
    main()
