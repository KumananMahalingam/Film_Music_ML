"""Phase 0: generate short clips with a pretrained MusicGen model from each screenplay's music descriptions.

For each film: one prompt per description, plus two controls (the genre-only prompt and a generic
"orchestral film score" prompt), each sampled several times. Clips are saved as WAV files with a manifest.
"""

import argparse
import time
import zlib

import numpy
import torch
from scipy.io import wavfile
from transformers import AutoProcessor, MusicgenForConditionalGeneration

from generation.common import GENERATION_TEST_FILMS, GENERIC_PROMPT, read_manifest, system_dir, write_manifest
from matching.common import STYLE_SUFFIX
from matching.rank import load_descriptions

DEFAULT_MODEL = "facebook/musicgen-small"


def make_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--film", action="append", help="Only this film (repeatable). Default: the 3 generation test films.")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Hugging Face MusicGen model. Default: " + DEFAULT_MODEL)
    parser.add_argument("--samples", type=int, default=3, help="Samples per prompt. Default: 3")
    parser.add_argument("--seconds", type=float, default=10.0, help="Clip length in seconds. Default: 10")
    parser.add_argument("--limit", type=int, help="Only the first N prompts per film, for quick checks.")
    parser.add_argument("--force", action="store_true", help="Regenerate clips that already exist.")
    return parser


def film_prompts(film):
    """(prompt id, kind, text) for each description and the two controls."""
    result = load_descriptions(film)
    if result is None or not result["descriptions"]:
        print(film + ": no descriptions (run matching.describe)")
        return []
    prompts = []
    number = 0
    for description in result["descriptions"]:
        number += 1
        prompts.append(("desc" + str(number).zfill(2), "description", description))
    prompts.append(("genre", "genre", result["genre_description"]))
    prompts.append(("generic", "generic", GENERIC_PROMPT))
    return prompts


def seed_for(film, prompt_id):
    return zlib.crc32((film + "/" + prompt_id).encode("utf-8"))


def to_int16(audio):
    peak = float(numpy.max(numpy.abs(audio)))
    if peak > 1.0:
        audio = audio / peak
    return (audio * 32767).astype(numpy.int16)


def main():
    args = make_parser().parse_args()
    films = args.film or GENERATION_TEST_FILMS
    system = args.model.split("/")[-1] + STYLE_SUFFIX
    folder = system_dir(system)
    manifest = read_manifest(system)

    print("Loading " + args.model + " on cpu", flush=True)
    processor = AutoProcessor.from_pretrained(args.model)
    model = MusicgenForConditionalGeneration.from_pretrained(args.model)
    model.eval()
    sample_rate = model.config.audio_encoder.sampling_rate
    tokens = int(round(args.seconds * model.config.audio_encoder.frame_rate))

    total_audio = 0.0
    total_compute = 0.0
    for film in films:
        prompts = film_prompts(film)
        if args.limit:
            prompts = prompts[:args.limit]
        for prompt_id, kind, text in prompts:
            paths = []
            for sample in range(1, args.samples + 1):
                paths.append(film + "/" + prompt_id + "_" + str(sample) + ".wav")
            if not args.force and all((folder / path).exists() for path in paths):
                continue
            seed = seed_for(film, prompt_id)
            torch.manual_seed(seed)
            inputs = processor(text=[text] * args.samples, padding=True, return_tensors="pt")
            started = time.time()
            with torch.no_grad():
                audio = model.generate(**inputs, do_sample=True, max_new_tokens=tokens)
            elapsed = time.time() - started
            audio = audio[:, 0].cpu().numpy()
            seconds = audio.shape[-1] / sample_rate
            (folder / film).mkdir(parents=True, exist_ok=True)
            for index in range(args.samples):
                wavfile.write(folder / paths[index], sample_rate, to_int16(audio[index]))
                manifest[paths[index]] = {
                    "film": film, "prompt_id": prompt_id, "kind": kind, "prompt": text, "sample": index + 1,
                    "seed": seed, "path": paths[index], "audio_seconds": round(seconds, 2),
                    "compute_seconds": round(elapsed / args.samples, 1),
                }
            write_manifest(system, manifest)
            total_audio += seconds * args.samples
            total_compute += elapsed
            print(
                film + " " + prompt_id + ": " + str(args.samples) + " x " + str(round(seconds, 1)) + " s in "
                + str(round(elapsed)) + " s (" + str(round(elapsed / (seconds * args.samples), 1))
                + " s per generated second)",
                flush=True,
            )

    if total_audio:
        print("Generated " + str(round(total_audio)) + " s of audio in " + str(round(total_compute / 60, 1))
              + " minutes; " + str(round(total_compute / total_audio, 1)) + " s per generated second")
    print("Clips and manifest in " + str(folder))


if __name__ == "__main__":
    main()
