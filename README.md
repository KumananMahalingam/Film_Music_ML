# Film_Music_ML

A command-line tool that takes the film and series names from the Kaggle soundtrack CSV (IMDb top 250 movies and TV series). For each title it finds the soundtrack album on YouTube Music, downloads every track as a tagged 128 kbps MP3, and records the tracks in a Supabase `tracks` table.

## Setup

1. Install Python 3.10+, ffmpeg, and a JavaScript runtime for yt-dlp (Node.js or Deno). On Windows: `winget install Gyan.FFmpeg`, then open a new terminal.
2. Install the dependencies:
   ```
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. Copy `.env.example` to `.env` and fill in `SUPABASE_URL` and `SUPABASE_SERVICE_KEY` (Project Settings > API, using the service role / secret key). `.env` is gitignored, but `.env.example` is not, so never put real values in it.
4. Apply the migrations in `supabase/migrations/` in order, with `supabase db push` or by pasting them into the Supabase SQL editor. They create the `tracks` table with row level security enabled.

## Usage

```
python soundtrack_cli.py sound_track_imdb_top_250_movie_tv_series.csv --dry-run --limit 5
python soundtrack_cli.py sound_track_imdb_top_250_movie_tv_series.csv --film "Schindler's List" --film "The Godfather"
python soundtrack_cli.py sound_track_imdb_top_250_movie_tv_series.csv
```

- `--dry-run` finds each album and prints it (title, composer, track count) without downloading or inserting anything.
- `--film NAME` only processes the named title. It can be repeated.
- `--limit N` only processes the first N titles.

For each title the tool searches YouTube Music albums for `<film> soundtrack` and uses the first of the top 5 albums that has the film's name in its title and at least 5 tracks, which skips one-track covers. The composer is the most common artist across the album's tracks. For films without an original score (for example Pulp Fiction), this is the song compilation album.

Files are saved as `downloads/<film>/<track number> - <track>.mp3`, with the tags title = track, album = score album, artist = composer and track = track number. Each table row holds `film`, `score` (the album title), `track_number`, `title`, `composer`, `file_path` (relative to `downloads/`) and `source_url`.

Re-running is safe: tracks already in the table are skipped, and a title is never filled from two different albums. A failed track or title doesn't stop the run, and all failures are listed at the end.

A full run is about 400 titles and roughly 8,000 tracks (around 28 GB), and takes more than a day at about 15 seconds per track.

## Matching tracks to screenplays

The `matching` package compares the downloaded score tracks with screenplay PDFs in `Script Library/`. It uses no training. A local Ollama model reads each screenplay and writes short descriptions of the music it calls for, and a CLAP model scores how well each track fits each description.

The CLAP model is [`laion/larger_clap_music_and_speech`](https://huggingface.co/laion/larger_clap_music_and_speech). The intended [`laion/larger_clap_music`](https://huggingface.co/laion/larger_clap_music) loads without errors, but its Hugging Face weights turn every text into nearly the same vector: "music" and "dog barking" have a cosine similarity of 0.999, under both transformers 4.57 and 5.27. Its sibling has the same architecture and works. To try another model, set `CLAP_MODEL=<name>` in `.env`. Audio vectors are cached per model.

### Setup

1. Complete the setup above. ffmpeg is also used here, to decode MP3s.
2. Install [Ollama](https://ollama.com) and pull the model: `ollama pull qwen2.5:3b`. To use another model, set `OLLAMA_MODEL=<name>` in `.env`.
3. The CLAP model (about 2 GB) downloads on first use. It runs on the GPU when PyTorch can see one, otherwise on the CPU. For an NVIDIA GPU, install a CUDA build of PyTorch from [pytorch.org](https://pytorch.org/get-started/locally/).

### Run

```
python -m matching.run_all --test
python -m matching.run_all
python -m matching.run_all --from describe
```

Or run each step on its own:

| Step | Command | Output |
|---|---|---|
| Pair films with screenplays | `python -m matching.screenplays` | `cache/screenplays.json`, `cache/screenplays/<film>.txt` |
| 1. Embed tracks | `python -m matching.embed_tracks` | `cache/audio/<model>/<film>/<track>.npy` |
| 2. Describe the music | `python -m matching.describe` | `cache/descriptions/<film>.json` |
| 3. Rank tracks | `python -m matching.rank` | `results/top_matches.csv` |
| 4. Evaluate | `python -m matching.evaluate` | `results/evaluation.csv`, `results/evaluation.md` |

- `--test` uses 3 films (The Godfather, Schindler's List, Jurassic Park), with the tracks of 10 other screenplay films as distractors.
- `--film NAME` limits a step to that film, using its `downloads/` folder name. It can be repeated.
- `--force` redoes cached work.

How it works:

- **Pairing:** films are paired with screenplays by title. TV episodes, treatments, analyses and scanned PDFs without text are skipped. `EXCLUDED_FILMS` in `matching/screenplays.py` drops Fargo and The Civil War, whose downloaded albums belong to a different work with the same title. Character names come from the screenplay's character cues.
- **Step 1:** each MP3 is decoded with ffmpeg, cut into 10 second clips, and embedded with CLAP. The clip vectors are averaged into one vector per track. A file that fails is logged to `cache/failed_tracks.txt` and the run continues.
- **Step 2:** each screenplay is split into 8 parts, and the LLM writes one music description per part. The context window (`num_ctx`) is sized to fit each part, with a warning if a part has to be trimmed. Film-title words and character names are matched as whole words, ignoring common words; a description that uses one is regenerated once and then cleaned. The LLM also names the genre, which gives the genre-only baseline ("film score music for a crime drama film").
- **Step 3:** every track in the pool is ranked against each description, and the top 5 go to the CSV. The pool is the tracks of every film with a screenplay.
- **Step 4:** each track gets two scores for each screenplay: its mean similarity over all descriptions, and the average of its 2 best descriptions. The report shows where the film's own tracks rank under each score, and under the genre-only description, next to what a random ordering would give.
  - Some tracks score high for almost any description (CLAP "hubs"), which hides the film-specific signal. The `centered` methods subtract each track's average similarity to all screenplays' descriptions (or genres) before ranking.
  - On the first 27 films this moved the mean percentile from about 48 (random is 50) to about 34 for descriptions, against about 41 for the centered genre baseline.

The cache makes every step resumable. `cache/`, `results/`, the audio and `.env` are gitignored.

### Description prompt styles

`DESCRIPTION_STYLE` in `.env` chooses the step 2 prompt: `original` (the default), `palette`, `caption` or `chain`. The non-original styles first ask for the sound of the whole score (era and setting, style, 4 to 6 instruments) and describe each part within it. They also retry once when a description uses an overused phrase such as "swells". Each style has its own cache (`cache/descriptions_<style>/`) and result files (`results/evaluation_<style>.*`), so styles don't overwrite each other.

To compare styles on a few films against the whole pool, use `--full-pool` and a separate output name:

```
python -m matching.evaluate --film Jaws --film Psycho --full-pool --output evaluation_dev
```

## Generating music (experimental)

The `generation` package generates music from the screenplay descriptions and scores it. The plan is in `reports/generation_plan.md`.

| Command | Output |
|---|---|
| `python -m generation.split` | `cache/generation/split.json`: train, validation and test films, with franchises kept together, and excluded albums |
| `python -m generation.zero_shot` | `cache/generated/musicgen-small/<film>/*.wav` and `manifest.csv`, from MusicGen-small on the CPU |
| `python -m generation.score` | `results/generation_eval.md`, `generation_eval.csv`, `generation_clap.csv` |
| `python -m generation.prior` | `results/prior_eval.md`, `prior_eval.csv`, `cache/generation/prior.pt` |

MusicGen's weights are licensed CC-BY-NC 4.0, so the generated audio is for private, non-commercial use only.
