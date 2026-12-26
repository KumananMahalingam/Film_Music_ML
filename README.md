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
