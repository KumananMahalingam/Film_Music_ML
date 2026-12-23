# Film_Music_ML

A command-line tool that reads the Kaggle soundtrack CSV for the IMDb top 250 movies and TV series. For each song it finds a YouTube video, saves the audio as a tagged 128 kbps MP3 in `downloads/`, and records the labels in a Supabase `tracks` table.

## Setup

1. Install Python 3.10+, ffmpeg, and a JavaScript runtime for yt-dlp (Node.js or Deno). On Windows: `winget install Gyan.FFmpeg`, then open a new terminal.
2. Install the dependencies:
   ```
   python -m venv .venv
   .venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. Copy `.env.example` to `.env` and fill in `SUPABASE_URL` and `SUPABASE_SERVICE_KEY` (Project Settings > API, using the service role / secret key). `.env` is gitignored, but `.env.example` is not, so never put real values in it.
4. Apply the migration in `supabase/migrations/` with `supabase db push`, or paste it into the Supabase SQL editor. It creates the `tracks` table with row level security enabled.

## Usage

```
python soundtrack_cli.py sound_track_imdb_top_250_movie_tv_series.csv --dry-run --limit 5
python soundtrack_cli.py sound_track_imdb_top_250_movie_tv_series.csv --limit 1
python soundtrack_cli.py sound_track_imdb_top_250_movie_tv_series.csv
```

- `--dry-run` searches YouTube and checks the database, but doesn't download or insert anything.
- `--limit N` only processes the first N rows.

Each song is looked up with the query `<song> <film> soundtrack`, and the first result is used. The tags are title = song, album = film, and artist = composer (the first non-NA value from `composed_by`, `music_by`, `written_by`, `written_performed_by`, `performed_by`). Files are saved as `downloads/<video_id>.mp3`, and `file_path` in the table holds that file name.

Re-running the same CSV is safe, because videos already in the `tracks` table are skipped. If an insert fails, the MP3 stays in `downloads/` and is reused on the next run instead of being downloaded again. A failed row doesn't stop the run, and all failures are listed at the end.

A full run produces about 3,100 files (around 9 GB) and takes several hours.
