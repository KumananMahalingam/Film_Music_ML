create table if not exists public.tracks (
  id          text primary key,
  title       text not null,
  film        text not null,
  composer    text,
  file_path   text not null,
  source_url  text not null,
  created_at  timestamptz not null default now()
);

-- No policies are defined, so only the service role key can access this table.
alter table public.tracks enable row level security;
