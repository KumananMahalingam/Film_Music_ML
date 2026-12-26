"""Step 1: split each MP3 into 10 second clips, embed them with CLAP and average them into one cached vector per track."""

import shutil
import subprocess
import time

import numpy

from matching import clap
from matching.common import FAILED_TRACKS, film_tracks, load_screenplays, make_parser, pool_films, vector_path

CLIP_SECONDS = 10
MIN_LAST_CLIP_SECONDS = 3
BATCH_SIZE = 8


def decode(path):
    """Mono float32 samples at 48 kHz, decoded by ffmpeg."""
    command = [
        shutil.which("ffmpeg"), "-v", "error", "-i", str(path),
        "-f", "f32le", "-ac", "1", "-ar", str(clap.SAMPLE_RATE), "-",
    ]
    result = subprocess.run(command, capture_output=True)
    if result.returncode != 0:
        raise RuntimeError("ffmpeg: " + result.stderr.decode("utf-8", "replace").strip()[:200])
    return numpy.frombuffer(result.stdout, dtype=numpy.float32)


def split_clips(samples):
    """10 second clips; a shorter last clip is zero-padded if it is at least 3 seconds long."""
    size = CLIP_SECONDS * clap.SAMPLE_RATE
    clips = []
    for start in range(0, len(samples), size):
        clip = samples[start:start + size]
        if len(clip) < size:
            if len(clip) < MIN_LAST_CLIP_SECONDS * clap.SAMPLE_RATE and clips:
                break
            clip = numpy.pad(clip, (0, size - len(clip)))
        clips.append(clip)
    return clips


def track_vector(path):
    clips = split_clips(decode(path))
    if not clips:
        raise RuntimeError("no audio decoded")
    vectors = []
    for start in range(0, len(clips), BATCH_SIZE):
        vectors.append(clap.embed_clips(clips[start:start + BATCH_SIZE]))
    mean = numpy.concatenate(vectors).mean(axis=0)
    return mean / numpy.linalg.norm(mean), len(clips)


def main():
    parser = make_parser(__doc__)
    args = parser.parse_args()
    if shutil.which("ffmpeg") is None:
        raise SystemExit("ffmpeg was not found on PATH. Install it with: winget install Gyan.FFmpeg")
    films = pool_films(args, load_screenplays())

    done = 0
    failed = 0
    clip_count = 0
    started = time.time()
    for film in films:
        new = 0
        for track_id, title, path in film_tracks(film):
            target = vector_path(film, path)
            if target.exists() and not args.force:
                continue
            try:
                vector, clips = track_vector(path)
            except Exception as error:
                failed += 1
                message = track_id + "\t" + type(error).__name__ + ": " + str(error)[:200]
                print("  FAILED " + message)
                FAILED_TRACKS.parent.mkdir(parents=True, exist_ok=True)
                with open(FAILED_TRACKS, "a", encoding="utf-8") as log:
                    log.write(message + "\n")
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            numpy.save(target, vector.astype(numpy.float32))
            new += 1
            done += 1
            clip_count += clips
        print(film + ": embedded " + str(new) + " new tracks", flush=True)

    elapsed = time.time() - started
    print("")
    print("Embedded " + str(done) + " tracks (" + str(clip_count) + " clips) in " + str(round(elapsed / 60, 1)) + " minutes; " + str(failed) + " failed")
    if clip_count:
        print("Seconds per clip: " + str(round(elapsed / clip_count, 2)))


if __name__ == "__main__":
    main()
