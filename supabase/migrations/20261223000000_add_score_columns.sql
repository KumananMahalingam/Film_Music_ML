alter table public.tracks
  add column if not exists score text,
  add column if not exists track_number integer;
