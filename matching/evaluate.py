"""Step 4: for each screenplay, report where its own film's tracks rank among all tracks in the pool.

Methods: the mean similarity over the screenplay's descriptions, the average of each track's 2 best descriptions,
and a single genre-only description. The "centered" variants subtract each track's average similarity to every
screenplay's descriptions (or genres), because some tracks score high for any description ("hubs").
"""

import csv
import statistics

import numpy

from matching import clap
from matching.common import RESULTS_DIR, STYLE_SUFFIX, load_screenplays, make_parser, pool_films, query_films
from matching.rank import load_descriptions, load_pool

METHODS = ["descriptions_mean", "descriptions_top2", "descriptions_centered", "genre_only", "genre_centered"]
COLUMNS = ["film", "method", "own_tracks", "pool_tracks", "best_rank", "median_rank", "mean_percentile", "top_10", "top_50"]


def method_scores(similarities, genre, description_hub, genre_hub):
    """One score per track for each method, from the film's description and genre similarity rows."""
    best_two = numpy.sort(similarities, axis=0)[-2:]
    return {
        "descriptions_mean": similarities.mean(axis=0),
        "descriptions_top2": best_two.mean(axis=0),
        "descriptions_centered": similarities.mean(axis=0) - description_hub,
        "genre_only": genre,
        "genre_centered": genre - genre_hub,
    }


def own_track_ranks(scores, own):
    """1-based ranks of the film's own tracks when all tracks are sorted by score, best first."""
    order = numpy.argsort(-scores)
    ranks = []
    for position in range(len(order)):
        if order[position] in own:
            ranks.append(position + 1)
    return ranks


def summarize(film, method, ranks, pool_size):
    top_10 = 0
    top_50 = 0
    percentiles = []
    for rank in ranks:
        percentiles.append(100.0 * rank / pool_size)
        if rank <= 10:
            top_10 += 1
        if rank <= 50:
            top_50 += 1
    return {
        "film": film,
        "method": method,
        "own_tracks": len(ranks),
        "pool_tracks": pool_size,
        "best_rank": min(ranks),
        "median_rank": statistics.median(ranks),
        "mean_percentile": round(statistics.mean(percentiles), 1),
        "top_10": top_10,
        "top_50": top_50,
    }


def random_expectation(film, own_count, pool_size):
    """What a random ordering of the pool would give on average."""
    return {
        "film": film,
        "method": "random",
        "own_tracks": own_count,
        "pool_tracks": pool_size,
        "best_rank": round((pool_size + 1) / (own_count + 1), 1),
        "median_rank": round((pool_size + 1) / 2, 1),
        "mean_percentile": 50.0,
        "top_10": round(10.0 * own_count / pool_size, 2),
        "top_50": round(50.0 * own_count / pool_size, 2),
    }


def markdown(rows):
    lines = [
        "# Evaluation: where each screenplay's own tracks rank",
        "",
        "Lower ranks and percentiles are better. `random` is the expected value for a random ordering of the pool.",
        "",
        "| " + " | ".join(COLUMNS) + " |",
        "|" + "---|" * len(COLUMNS),
    ]
    for row in rows:
        cells = []
        for column in COLUMNS:
            cells.append(str(row[column]))
        lines.append("| " + " | ".join(cells) + " |")

    lines.append("")
    lines.append("## Averages over films")
    lines.append("")
    lines.append("| method | films | median_rank | mean_percentile | top_10 | top_50 |")
    lines.append("|---|---|---|---|---|---|")
    for method in METHODS + ["random"]:
        chosen = []
        for row in rows:
            if row["method"] == method:
                chosen.append(row)
        if not chosen:
            continue
        medians = []
        percentiles = []
        top_10 = []
        top_50 = []
        for row in chosen:
            medians.append(row["median_rank"])
            percentiles.append(row["mean_percentile"])
            top_10.append(row["top_10"])
            top_50.append(row["top_50"])
        lines.append(
            "| " + method + " | " + str(len(chosen)) + " | " + str(round(statistics.mean(medians), 1))
            + " | " + str(round(statistics.mean(percentiles), 1)) + " | " + str(round(statistics.mean(top_10), 2))
            + " | " + str(round(statistics.mean(top_50), 2)) + " |"
        )
    return "\n".join(lines) + "\n"


def main():
    parser = make_parser(__doc__)
    parser.add_argument("--full-pool", action="store_true", help="Rank against every screenplay film's tracks, even with --film.")
    parser.add_argument("--output", default="evaluation", help="Base name of the result files. Default: evaluation")
    args = parser.parse_args()
    screenplays = load_screenplays()
    if args.full_pool:
        tracks, matrix = load_pool(sorted(screenplays))
    else:
        tracks, matrix = load_pool(pool_films(args, screenplays))
    pool_size = len(tracks)
    output = args.output + STYLE_SUFFIX

    description_rows = {}
    genre_rows = {}
    for film in query_films(args, screenplays):
        result = load_descriptions(film)
        if result is None or not result["descriptions"]:
            print(film + ": no descriptions yet (run matching.describe)")
            continue
        description_rows[film] = clap.embed_texts(result["descriptions"]) @ matrix.T
        genre_rows[film] = (clap.embed_texts([result["genre_description"]]) @ matrix.T)[0]
    if not description_rows:
        raise SystemExit("No descriptions to evaluate. Run: python -m matching.describe")
    description_hub = numpy.concatenate(list(description_rows.values())).mean(axis=0)
    genre_hub = numpy.stack(list(genre_rows.values())).mean(axis=0)

    rows = []
    for film in description_rows:
        own = set()
        for index in range(pool_size):
            if tracks[index]["film"] == film:
                own.add(index)
        if not own:
            print(film + ": none of its tracks are in the pool")
            continue
        scores = method_scores(description_rows[film], genre_rows[film], description_hub, genre_hub)
        for method in METHODS:
            rows.append(summarize(film, method, own_track_ranks(scores[method], own), pool_size))
        rows.append(random_expectation(film, len(own), pool_size))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / (output + ".csv"), "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    report = markdown(rows)
    (RESULTS_DIR / (output + ".md")).write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
