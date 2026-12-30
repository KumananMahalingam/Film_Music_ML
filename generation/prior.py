"""Train a small "prior" that maps CLAP text vectors of screenplay descriptions to CLAP audio vectors.

First version: inputs are the cached screenplay descriptions, targets are the cached per-track vectors of the
same film. The network is residual and starts as the identity, so before training it ranks tracks exactly like
the text descriptions do. Training is contrastive over all training tracks: each description should be closer
to its own film's tracks than to other films' tracks. Validation films choose the epoch; test films are only
used for the final report.
"""

import argparse
import csv
import statistics

import numpy
import torch

from generation.split import load_split
from matching import clap
from matching.common import CACHE_DIR, RESULTS_DIR, load_screenplays
from matching.evaluate import own_track_ranks, random_expectation, summarize
from matching.rank import load_descriptions, load_pool

MODEL_PATH = CACHE_DIR / "generation" / "prior.pt"
COLUMNS = ["film", "method", "own_tracks", "pool_tracks", "best_rank", "median_rank", "mean_percentile", "top_10", "top_50"]
METHODS = ["text_mean", "text_centered", "constant", "prior_mean", "prior_top2", "prior_centered"]


class Prior(torch.nn.Module):
    def __init__(self, dim, hidden, dropout):
        super().__init__()
        self.net = torch.nn.Sequential(
            torch.nn.LayerNorm(dim), torch.nn.Linear(dim, hidden), torch.nn.GELU(), torch.nn.Dropout(dropout),
            torch.nn.Linear(hidden, dim),
        )
        torch.nn.init.zeros_(self.net[-1].weight)
        torch.nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return torch.nn.functional.normalize(x + self.net(x), dim=-1)


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, default=5, help="Models trained with different seeds. Default: 5")
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--hidden", type=int, default=1024)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--temperature", type=float, default=0.05)
    parser.add_argument("--threads", type=int, default=2, help="CPU threads for torch. Default: 2")
    return parser


def film_scores(predictions, matrix, hub):
    similarities = predictions @ matrix.T
    best_two = numpy.sort(similarities, axis=0)[-2:].mean(axis=0)
    return similarities.mean(axis=0), best_two, similarities.mean(axis=0) - hub


def own_indices(tracks, film):
    return set(index for index in range(len(tracks)) if tracks[index]["film"] == film)


def mean_percentile(rows):
    return statistics.mean(float(row["mean_percentile"]) for row in rows)


def evaluate_films(films, predict, texts, tracks, matrix):
    """Mean-similarity rows of the prior for the given films (used for choosing the epoch)."""
    rows = []
    for film in films:
        similarities = predict(texts[film]) @ matrix.T
        rows.append(summarize(film, "prior_mean", own_track_ranks(similarities.mean(axis=0), own_indices(tracks, film)), len(tracks)))
    return mean_percentile(rows)


def train_one(seed, args, train_x, train_targets, track_matrix, validation, texts, tracks, matrix):
    torch.manual_seed(seed)
    model = Prior(train_x.shape[1], args.hidden, args.dropout)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    x = torch.from_numpy(train_x)
    targets = torch.from_numpy(train_targets)
    candidates = torch.from_numpy(track_matrix)

    def predict(vectors):
        model.eval()
        with torch.no_grad():
            return model(torch.from_numpy(vectors)).numpy()

    start = evaluate_films(validation, predict, texts, tracks, matrix)
    best = (start, 0, {k: v.clone() for k, v in model.state_dict().items()})
    for epoch in range(1, args.epochs + 1):
        model.train()
        logits = model(x) @ candidates.T / args.temperature
        loss = -(targets * torch.log_softmax(logits, dim=1)).sum(dim=1).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if epoch % 5 == 0:
            score = evaluate_films(validation, predict, texts, tracks, matrix)
            if score < best[0]:
                best = (score, epoch, {k: v.clone() for k, v in model.state_dict().items()})
    model.load_state_dict(best[2])
    print("  seed " + str(seed) + ": validation mean_percentile " + str(round(start, 1)) + " before training, best "
          + str(round(best[0], 1)) + " at epoch " + str(best[1]), flush=True)
    return model, best[1], best[0], predict


def report_rows(films, texts, tracks, matrix, predictors, constant, hub_films):
    """Rows for every method on the given films; hubs are computed over hub_films for each method."""
    raw_hub = numpy.concatenate([texts[film] for film in hub_films]) @ matrix.T
    raw_hub = raw_hub.mean(axis=0)
    predicted = {}
    for film in set(films) | set(hub_films):
        stack = numpy.stack([predict(texts[film]) for predict in predictors])
        mean = stack.mean(axis=0)
        predicted[film] = mean / numpy.linalg.norm(mean, axis=1, keepdims=True)
    prior_hub = (numpy.concatenate([predicted[film] for film in hub_films]) @ matrix.T).mean(axis=0)

    rows = []
    for film in films:
        own = own_indices(tracks, film)
        text_mean, _, text_centered = film_scores(texts[film], matrix, raw_hub)
        prior_mean, prior_top2, prior_centered = film_scores(predicted[film], matrix, prior_hub)
        scores = {
            "text_mean": text_mean, "text_centered": text_centered, "constant": (constant @ matrix.T)[0],
            "prior_mean": prior_mean, "prior_top2": prior_top2, "prior_centered": prior_centered,
        }
        for method in METHODS:
            rows.append(summarize(film, method, own_track_ranks(scores[method], own), len(tracks)))
        rows.append(random_expectation(film, len(own), len(tracks)))
    return rows


def averages(rows):
    result = []
    for method in METHODS + ["random"]:
        chosen = [row for row in rows if row["method"] == method]
        result.append({
            "method": method, "films": len(chosen),
            "median_rank": round(statistics.mean(float(row["median_rank"]) for row in chosen), 1),
            "mean_percentile": round(mean_percentile(chosen), 1),
            "top_10": round(statistics.mean(float(row["top_10"]) for row in chosen), 2),
            "top_50": round(statistics.mean(float(row["top_50"]) for row in chosen), 2),
        })
    return result


def evaluation_averages(split):
    """Averages of results/evaluation.csv over all films and over score albums only."""
    path = RESULTS_DIR / "evaluation.csv"
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    lines = ["| method | all films | films | score albums only | films |", "|---|---|---|---|---|"]
    for method in ["descriptions_mean", "descriptions_top2", "descriptions_centered", "genre_only", "genre_centered", "random"]:
        everything = [row for row in rows if row["method"] == method]
        scores = [row for row in everything if row["film"] not in split["excluded"]]
        lines.append("| " + method + " | " + str(round(mean_percentile(everything), 1)) + " | " + str(len(everything))
                     + " | " + str(round(mean_percentile(scores), 1)) + " | " + str(len(scores)) + " |")
    return lines


def table(columns, rows):
    lines = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    for row in rows:
        lines.append("| " + " | ".join(str(row[column]) for column in columns) + " |")
    return lines


def main():
    args = make_parser().parse_args()
    torch.set_num_threads(args.threads)
    split = load_split()
    screenplays = load_screenplays()
    tracks, matrix = load_pool(sorted(screenplays))
    matrix = matrix.astype(numpy.float32)

    texts = {}
    for film in split["train"] + split["validation"] + split["test"]:
        result = load_descriptions(film)
        if result is not None and result["descriptions"]:
            texts[film] = clap.embed_texts(result["descriptions"]).astype(numpy.float32)
    train = [film for film in split["train"] if film in texts and own_indices(tracks, film)]
    validation = [film for film in split["validation"] if film in texts and own_indices(tracks, film)]
    test = [film for film in split["test"] if film in texts and own_indices(tracks, film)]
    print("Films: " + str(len(train)) + " train, " + str(len(validation)) + " validation, " + str(len(test)) + " test")

    train_track_indices = sorted(index for film in train for index in own_indices(tracks, film))
    position = {index: number for number, index in enumerate(train_track_indices)}
    track_matrix = matrix[train_track_indices]
    inputs = []
    targets = []
    for film in train:
        own = sorted(own_indices(tracks, film))
        target = numpy.zeros(len(train_track_indices), dtype=numpy.float32)
        for index in own:
            target[position[index]] = 1.0 / len(own)
        for vector in texts[film]:
            inputs.append(vector)
            targets.append(target)
    train_x = numpy.stack(inputs)
    train_targets = numpy.stack(targets)
    print("Training pairs: " + str(len(train_x)) + " descriptions against " + str(len(track_matrix)) + " training tracks")

    constant = track_matrix.mean(axis=0)
    constant = (constant / numpy.linalg.norm(constant))[None, :]
    predictors = []
    epochs = []
    states = []
    for seed in range(args.seeds):
        model, epoch, score, predict = train_one(seed, args, train_x, train_targets, track_matrix, validation, texts, tracks, matrix)
        predictors.append(predict)
        epochs.append(epoch)
        states.append(model.state_dict())

    hub_films = validation + test
    test_rows = report_rows(test, texts, tracks, matrix, predictors, constant, hub_films)
    validation_rows = report_rows(validation, texts, tracks, matrix, predictors, constant, hub_films)
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"states": states, "args": vars(args), "epochs": epochs}, MODEL_PATH)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_DIR / "prior_eval.csv", "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["split"] + COLUMNS)
        writer.writeheader()
        for name, rows in [("test", test_rows), ("validation", validation_rows)]:
            for row in rows:
                writer.writerow(dict(row, split=name))

    lines = [
        "# Prior evaluation: CLAP text vectors to audio vectors",
        "",
        "Rank of each film's own tracks in the full pool of " + str(len(tracks)) + " tracks. Lower is better; random is 50.",
        "Trained on " + str(len(train)) + " films (" + str(len(train_x)) + " descriptions), epoch chosen on "
        + str(len(validation)) + " validation films. " + str(args.seeds) + " seeds, best epochs " + ", ".join(str(e) for e in epochs) + ";",
        "the prior rows use the average of their predictions.",
        "",
        "- `text_*`: the descriptions' own CLAP text vectors, as in `matching.evaluate`. `centered` subtracts each track's",
        "  mean similarity over the validation and test films' descriptions (not all films as in `evaluation.md`).",
        "- `constant`: the same vector for every film, the mean of all training tracks. It measures how much a",
        "  generic \"film score\" direction alone achieves.",
        "- `prior_*`: the descriptions mapped through the prior. `top2` averages each track's 2 best descriptions.",
        "",
        "## Test films",
        "",
    ]
    lines += table(["method", "films", "median_rank", "mean_percentile", "top_10", "top_50"], averages(test_rows))
    lines += ["", "## Validation films", ""]
    lines += table(["method", "films", "median_rank", "mean_percentile", "top_10", "top_50"], averages(validation_rows))
    lines += ["", "## Test films, per film", ""]
    lines += table(COLUMNS, test_rows)
    evaluation_lines = evaluation_averages(split)
    if evaluation_lines:
        lines += [
            "", "## `results/evaluation.csv` averages with and without excluded albums", "",
            "Mean percentile. Excluded albums are a different work or mostly songs (see `cache/generation/split.json`).", "",
        ]
        lines += evaluation_lines
    report = "\n".join(lines) + "\n"
    (RESULTS_DIR / "prior_eval.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
