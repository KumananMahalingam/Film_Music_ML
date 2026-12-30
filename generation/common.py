"""Shared paths and helpers for generating music from screenplay descriptions."""

import csv

from matching.common import CACHE_DIR

GENERATED_DIR = CACHE_DIR / "generated"
GENERATION_TEST_FILMS = ["Dune", "Schindler's List", "The Godfather"]
GENERIC_PROMPT = "orchestral film score"
MANIFEST_COLUMNS = [
    "film", "prompt_id", "kind", "prompt", "sample", "seed", "path", "audio_seconds", "compute_seconds",
]


def system_dir(system):
    return GENERATED_DIR / system


def manifest_path(system):
    return system_dir(system) / "manifest.csv"


def read_manifest(system):
    """Manifest rows keyed by the clip path, relative to the system folder."""
    path = manifest_path(system)
    rows = {}
    if not path.exists():
        return rows
    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            rows[row["path"]] = row
    return rows


def write_manifest(system, rows):
    path = manifest_path(system)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        for key in sorted(rows):
            writer.writerow(rows[key])
