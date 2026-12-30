"""Phase 0: score generated clips with CLAP and with the audio version of the evaluation's retrieval rank.

CLAP score: cosine similarity between clips and text, under the pipeline's CLAP model and an independent one.
Real tracks of the same film and random real tracks are scored the same way, from three 10 second clips each.

Retrieval rank: the generated clips of a film are the query, every real track in the pool is scored by its
similarity to them, and the report shows where the film's own tracks rank (as in matching.evaluate).
"""

import argparse
import csv
import random
import statistics

import numpy
import torch
from transformers import ClapModel, ClapProcessor

from generation.common import GENERATION_TEST_FILMS, GENERATED_DIR, read_manifest, system_dir
from matching import clap
from matching.common import CLAP_MODEL, DESCRIPTION_STYLE, RESULTS_DIR, STYLE_SUFFIX, device, film_tracks, load_screenplays
from matching.embed_tracks import decode
from matching.evaluate import own_track_ranks, random_expectation, summarize
from matching.rank import load_descriptions, load_pool

INDEPENDENT_MODEL = "laion/clap-htsat-unfused"
CLIP_SAMPLES = 10 * clap.SAMPLE_RATE
REFERENCE_POSITIONS = [0.25, 0.5, 0.75]
RANDOM_TRACKS = 30
RANDOM_SEED = 11
KINDS = ["description", "genre", "generic"]
TEXT_METHODS = ["descriptions_mean", "descriptions_centered", "genre_only", "random"]
RANK_COLUMNS = ["film", "method", "own_tracks", "pool_tracks", "best_rank", "median_rank", "mean_percentile", "top_10", "top_50"]
CLAP_COLUMNS = ["film", "source", "model", "clips", "prompt_fit", "film_fit"]


class Clap:
    """A CLAP model and processor that embed 48 kHz clips and texts into normalized vectors."""

    def __init__(self, name):
        print("Loading " + name + " on " + device(), flush=True)
        self.name = name
        self.model = ClapModel.from_pretrained(name).to(device())
        self.model.eval()
        self.processor = ClapProcessor.from_pretrained(name)

    def clips(self, clips):
        vectors = []
        for start in range(0, len(clips), 8):
            inputs = self.processor(audio=clips[start:start + 8], sampling_rate=clap.SAMPLE_RATE, return_tensors="pt")
            with torch.no_grad():
                output = clap.features_tensor(self.model.get_audio_features(**inputs.to(device())))
            vectors.append(torch.nn.functional.normalize(output, dim=-1).cpu().numpy())
        return numpy.concatenate(vectors)

    def texts(self, texts):
        inputs = self.processor(text=texts, return_tensors="pt", padding=True)
        with torch.no_grad():
            output = clap.features_tensor(self.model.get_text_features(**inputs.to(device())))
        return torch.nn.functional.normalize(output, dim=-1).cpu().numpy()


def fit_length(samples):
    if len(samples) >= CLIP_SAMPLES:
        return samples[:CLIP_SAMPLES]
    return numpy.pad(samples, (0, CLIP_SAMPLES - len(samples)))


def reference_clips(path):
    """Three 10 second clips from a real track, centred at 25, 50 and 75 percent of its length."""
    samples = decode(path)
    clips = []
    for position in REFERENCE_POSITIONS:
        start = max(0, min(int(len(samples) * position) - CLIP_SAMPLES // 2, len(samples) - CLIP_SAMPLES))
        clips.append(fit_length(samples[start:start + CLIP_SAMPLES]))
    return clips


def reference_vectors(models, film, path):
    """Cached reference clip vectors for each model, computed once per track."""
    vectors = {}
    missing = []
    for model in models:
        target = GENERATED_DIR / "reference" / model.name.replace("/", "__") / film / (path.stem + ".npy")
        if target.exists():
            vectors[model.name] = numpy.load(target)
        else:
            missing.append((model, target))
    if missing:
        clips = reference_clips(path)
        for model, target in missing:
            vectors[model.name] = model.clips(clips)
            target.parent.mkdir(parents=True, exist_ok=True)
            numpy.save(target, vectors[model.name])
    return vectors


def random_reference_tracks(screenplays, films):
    """A fixed sample of tracks from screenplay films outside the generation test films."""
    tracks = []
    for film in sorted(screenplays):
        if film in films or film == "The Godfather - Part II":
            continue
        for track_id, title, path in film_tracks(film):
            tracks.append((film, path))
    return random.Random(RANDOM_SEED).sample(tracks, min(RANDOM_TRACKS, len(tracks)))


def clap_rows(models, films, clips_by_film, screenplays):
    rows = []
    random_tracks = random_reference_tracks(screenplays, films)
    random_vectors = {}
    for model in models:
        random_vectors[model.name] = []
    print("Embedding " + str(len(random_tracks)) + " random reference tracks", flush=True)
    for film, path in random_tracks:
        vectors = reference_vectors(models, film, path)
        for model in models:
            random_vectors[model.name].append(vectors[model.name])

    for film in films:
        descriptions = load_descriptions(film)["descriptions"]
        own_vectors = {}
        for model in models:
            own_vectors[model.name] = []
        print(film + ": embedding its own real tracks", flush=True)
        for track_id, title, path in film_tracks(film):
            vectors = reference_vectors(models, film, path)
            for model in models:
                own_vectors[model.name].append(vectors[model.name])

        for model in models:
            film_text = model.texts(descriptions)
            for kind in KINDS:
                chosen = clips_by_film[film][kind]
                if not chosen:
                    continue
                audio = model.clips([clip["audio"] for clip in chosen])
                prompts = model.texts([clip["prompt"] for clip in chosen])
                rows.append({
                    "film": film, "source": "generated_" + kind, "model": model.name, "clips": len(chosen),
                    "prompt_fit": round(float(numpy.mean(numpy.sum(audio * prompts, axis=1))), 4),
                    "film_fit": round(float(numpy.mean(audio @ film_text.T)), 4),
                })
            for source, stacks in [("real_own_tracks", own_vectors[model.name]), ("real_random_tracks", random_vectors[model.name])]:
                audio = numpy.concatenate(stacks)
                rows.append({
                    "film": film, "source": source, "model": model.name, "clips": len(audio),
                    "prompt_fit": "", "film_fit": round(float(numpy.mean(audio @ film_text.T)), 4),
                })
    return rows


def retrieval_rows(films, clips_by_film, primary_vectors, screenplays):
    tracks, matrix = load_pool(sorted(screenplays))
    pool_size = len(tracks)
    hubs = {}
    for kind in KINDS:
        everything = []
        for film in films:
            for clip in clips_by_film[film][kind]:
                everything.append(primary_vectors[clip["path"]])
        if everything:
            hubs[kind] = (numpy.stack(everything) @ matrix.T).mean(axis=0)

    text_rows = {}
    evaluation = RESULTS_DIR / ("evaluation" + STYLE_SUFFIX + ".csv")
    if evaluation.exists():
        with open(evaluation, newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                text_rows[(row["film"], row["method"])] = row

    rows = []
    for film in films:
        own = set()
        for index in range(pool_size):
            if tracks[index]["film"] == film:
                own.add(index)
        for method in TEXT_METHODS:
            row = text_rows.get((film, method))
            if row is not None:
                row = dict(row)
                row["method"] = "text_" + method
                rows.append(row)
        for kind in KINDS:
            chosen = clips_by_film[film][kind]
            if not chosen:
                continue
            similarities = numpy.stack([primary_vectors[clip["path"]] for clip in chosen]) @ matrix.T
            best_two = numpy.sort(similarities, axis=0)[-2:].mean(axis=0)
            scores = {
                "audio_" + kind + "_mean": similarities.mean(axis=0),
                "audio_" + kind + "_top2": best_two,
                "audio_" + kind + "_centered": similarities.mean(axis=0) - hubs[kind],
            }
            for method in scores:
                rows.append(summarize(film, method, own_track_ranks(scores[method], own), pool_size))
        if not any(row["film"] == film and row["method"] == "text_random" for row in rows):
            row = random_expectation(film, len(own), pool_size)
            row["method"] = "text_random"
            rows.append(row)
    return rows


def table(columns, rows):
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    for row in rows:
        lines.append("| " + " | ".join(str(row[column]) for column in columns) + " |")
    return lines


def average_rows(rows, key, columns, group_columns):
    """Mean of each numeric column per value of key, over films."""
    groups = {}
    for row in rows:
        groups.setdefault(tuple(row[column] for column in group_columns), []).append(row)
    averaged = []
    for group, chosen in groups.items():
        result = dict(zip(group_columns, group))
        result["films"] = len(chosen)
        for column in columns:
            values = [float(row[column]) for row in chosen if row[column] != ""]
            result[column] = round(statistics.mean(values), 4 if key == "clap" else 1) if values else ""
        averaged.append(result)
    return averaged


def markdown(system, manifest, clap_table, rank_table):
    audio = sum(float(row["audio_seconds"]) for row in manifest.values())
    compute = sum(float(row["compute_seconds"]) for row in manifest.values())
    lines = [
        "# Generation evaluation: " + system,
        "",
        str(len(manifest)) + " clips, " + str(round(audio / 60, 1)) + " minutes of audio, generated in "
        + str(round(compute / 60, 1)) + " CPU minutes (" + str(round(compute / audio, 1)) + " s per generated second).",
        "Prompts are the screenplay descriptions (style `" + DESCRIPTION_STYLE + "`), the genre-only prompt and \"orchestral film score\".",
        "",
        "## CLAP score",
        "",
        "Cosine similarity, higher is better. `prompt_fit` compares each generated clip with its own prompt.",
        "`film_fit` compares clips with all of the film's descriptions, so generated and real audio can be compared.",
        "Real tracks are scored from three 10 s clips each. `" + INDEPENDENT_MODEL + "` did not build the descriptions",
        "or the matches, so it is the less circular judge.",
        "",
        "### Averages over films",
        "",
    ]
    lines += table(["model", "source", "films", "prompt_fit", "film_fit"],
                   average_rows(clap_table, "clap", ["prompt_fit", "film_fit"], ["model", "source"]))
    lines += ["", "### Per film", ""]
    lines += table(CLAP_COLUMNS, clap_table)
    lines += [
        "",
        "## Retrieval rank of the film's own real tracks",
        "",
        "Lower is better; random is 50. `audio_*` rows use the generated clips as the query against the whole pool,",
        "`text_*` rows are copied from `results/evaluation.csv` for comparison. `centered` subtracts each track's mean",
        "similarity to the generated clips of all " + str(len(GENERATION_TEST_FILMS)) + " films of the same kind.",
        "",
        "### Averages over films",
        "",
    ]
    lines += table(["method", "films", "median_rank", "mean_percentile", "top_10", "top_50"],
                   average_rows(rank_table, "rank", ["median_rank", "mean_percentile", "top_10", "top_50"], ["method"]))
    lines += ["", "### Per film", ""]
    lines += table(RANK_COLUMNS, rank_table)
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--system", default="musicgen-small" + STYLE_SUFFIX,
                        help="Folder under cache/generated. Default: musicgen-small plus the description style suffix")
    args = parser.parse_args()
    output = "generation" + STYLE_SUFFIX
    manifest = read_manifest(args.system)
    if not manifest:
        raise SystemExit("No generated clips. Run: python -m generation.zero_shot")
    screenplays = load_screenplays()

    films = []
    clips_by_film = {}
    for row in manifest.values():
        if row["film"] not in clips_by_film:
            films.append(row["film"])
            clips_by_film[row["film"]] = {kind: [] for kind in KINDS}
        clip = dict(row)
        clip["audio"] = fit_length(decode(system_dir(args.system) / row["path"]))
        clips_by_film[row["film"]][row["kind"]].append(clip)
    films.sort()

    primary = Clap(CLAP_MODEL)
    independent = Clap(INDEPENDENT_MODEL)
    primary_vectors = {}
    for film in films:
        for kind in KINDS:
            chosen = clips_by_film[film][kind]
            if chosen:
                for clip, vector in zip(chosen, primary.clips([clip["audio"] for clip in chosen])):
                    primary_vectors[clip["path"]] = vector

    clap_table = clap_rows([primary, independent], films, clips_by_film, screenplays)
    rank_table = retrieval_rows(films, clips_by_film, primary_vectors, screenplays)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / (output + "_clap.csv"), "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CLAP_COLUMNS)
        writer.writeheader()
        writer.writerows(clap_table)
    with open(RESULTS_DIR / (output + "_eval.csv"), "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=RANK_COLUMNS)
        writer.writeheader()
        writer.writerows(rank_table)
    report = markdown(args.system, manifest, clap_table, rank_table)
    (RESULTS_DIR / (output + "_eval.md")).write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
