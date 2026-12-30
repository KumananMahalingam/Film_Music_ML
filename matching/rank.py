"""Step 3: rank every track in the pool against each screenplay description and save the top 5 to CSV."""

import csv
import json

import numpy

from matching import clap
from matching.describe import clean_genre
from matching.common import (
    DESCRIPTION_DIR, RESULTS_DIR, STYLE_SUFFIX, film_tracks, load_screenplays, make_parser, pool_films, query_films,
    vector_path,
)

TOP_MATCHES = 5


def load_pool(films):
    """Track rows (film, title) and the matrix of their cached CLAP vectors, one row per track."""
    tracks = []
    vectors = []
    missing = 0
    for film in films:
        for track_id, title, path in film_tracks(film):
            target = vector_path(film, path)
            if not target.exists():
                missing += 1
                continue
            tracks.append({"film": film, "title": title})
            vectors.append(numpy.load(target))
    if missing:
        print("Note: " + str(missing) + " tracks have no cached vector yet (run matching.embed_tracks)")
    if not vectors:
        raise SystemExit("No track vectors in the pool. Run: python -m matching.embed_tracks")
    return tracks, numpy.stack(vectors)


def load_descriptions(film):
    path = DESCRIPTION_DIR / (film + ".json")
    if not path.exists():
        return None
    result = json.loads(path.read_text(encoding="utf-8"))
    genre = clean_genre(result["genre"])
    if not genre:
        genre = "drama"
    result["genre"] = genre
    result["genre_description"] = "film score music for a " + genre + " film"
    return result


def main():
    parser = make_parser(__doc__)
    args = parser.parse_args()
    screenplays = load_screenplays()
    tracks, matrix = load_pool(pool_films(args, screenplays))
    print("Pool: " + str(len(tracks)) + " tracks")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = RESULTS_DIR / ("top_matches" + STYLE_SUFFIX + ".csv")
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["film", "description_number", "description", "rank", "track_film", "track_title", "similarity"])
        for film in query_films(args, screenplays):
            result = load_descriptions(film)
            if result is None or not result["descriptions"]:
                print(film + ": no descriptions yet (run matching.describe)")
                continue
            similarities = clap.embed_texts(result["descriptions"]) @ matrix.T
            number = 0
            for description in result["descriptions"]:
                order = numpy.argsort(-similarities[number])
                number += 1
                for position in range(TOP_MATCHES):
                    track = tracks[order[position]]
                    score = similarities[number - 1][order[position]]
                    writer.writerow([film, number, description, position + 1, track["film"], track["title"], round(float(score), 4)])
            print(film + ": ranked " + str(number) + " descriptions")
    print("Wrote " + str(path))


if __name__ == "__main__":
    main()
