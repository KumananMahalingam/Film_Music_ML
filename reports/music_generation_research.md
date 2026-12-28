# From screenplay to generated film score: research and roadmap

*Research notes, December 2026. Nothing in the existing pipeline was changed or run to write this. Sources are linked inline and listed at the end. Numbers marked "estimate" are my own rough figures, not measurements.*

## TLDR

**Don't train a music generator from scratch.** Fine-tune an existing open model with a small adapter (LoRA), and use this repo's CLAP and evaluation code to measure whether it helps.

- **Start with zero-shot generation (phase 0).** Feed the existing screenplay descriptions to a pretrained model, score the audio with the CLAP code you already have, and listen. MusicGen-small runs on CPU through `transformers`. It costs a few GB of download and an evening, and it gives you the baseline every later step has to beat.
- **Train on captions of the tracks themselves, not on screenplay descriptions.** The pipeline pairs descriptions with films, not with particular tracks, so a (description, track) pair is a weak, noisy label. Caption every track (CPU-feasible with CLAP tags plus the existing Ollama model), write the captions in the same style as the screenplay descriptions, and keep the screenplay descriptions as prompts at test time.
- **Main fine-tuning target: [ACE-Step 1.5](https://github.com/ACE-Music/ACE-Step-1.5).** It is MIT-licensed, actively maintained, and ships LoRA/LoKr training. [MusicGen](https://github.com/facebookresearch/audiocraft) is the simpler, well-documented second choice, but its weights are non-commercial (CC-BY-NC 4.0). Either one needs a GPU to train: free Colab/Kaggle T4s are borderline, and a rented 24 GB GPU for a few hours is the comfortable option. Your laptop can do data prep, captioning, evaluation and slow inference, but not training.
- **Split by film, and group franchises.** Sequels and trilogies share themes, so keep them on the same side of the split. Evaluate on held-out screenplay films with CLAP score, FAD and an audio version of `evaluate.py`'s retrieval rank, plus a small blind listening test.
- **The legal risk is real and comes from how the audio was obtained,** not just from the training. The scores are commercial recordings ripped from YouTube with yt-dlp. In the major labels' lawsuit against Suno, the labels added a claim in 2026 about exactly that kind of download. Keep the model, the dataset and the outputs private, as personal research. This is not legal advice.
- **Gate the work on the evaluation results.** If `descriptions_mean` barely beats `random` in `results/evaluation.md`, the descriptions carry little film-specific information, and no generator conditioned on them will sound film-specific. Improve the descriptions first.

## 1. What the pipeline gives you, and what it doesn't

Read from `README.md` and `matching/*.py`:

| Artifact | What it is | Use for generation |
|---|---|---|
| `cache/audio/<model>/<film>/<track>.npy` | One 512-d CLAP vector per track, the mean of its 10 s clip embeddings (`embed_tracks.py`) | Conditioning target, retrieval, filtering, evaluation |
| `cache/descriptions/<film>.json` | 5–10 one-sentence music descriptions per screenplay, one per eighth of the script in story order, plus a genre | Test-time prompts; weak training text |
| `results/top_matches.csv` | Top 5 tracks per description across the pool | Retrieval baseline; candidate pseudo-pairs |
| `results/evaluation.csv/.md` | Rank of each film's own tracks under three scoring methods, next to random | Tells you how much film-specific signal the descriptions hold |
| `matching/clap.py` | `embed_clips`, `embed_texts` with `laion/larger_clap_music_and_speech` (Apache-2.0; the pipeline switched from `larger_clap_music`, whose Hugging Face text encoder is broken) | Reuse directly for CLAP score and audio-to-audio retrieval |

Three facts shape everything below.

1. **There is no ground truth linking a description to a track.** A description comes from one part of a screenplay. A track belongs to the same film, but nothing says which track plays in which part. Any (description, track) pair is a guess: CLAP-matched, or "same film".
2. **CLAP is both the matcher and the judge.** If you pick training pairs by CLAP similarity and then score generations with the same CLAP model, the numbers will look good for circular reasons. Keep an independent model for evaluation. `laion/clap-htsat-unfused` is already in your Hugging Face cache, and the [fadtk](https://github.com/microsoft/fadtk) embeddings (MERT, EnCodec, MS-CLAP) are alternatives.
3. **The data is small by generative standards.** The README estimates about 28 GB of 128 kbps MP3 for about 8,000 tracks, which works out to roughly 480 hours of audio (estimate), or about 100 hours for the ~1,700 screenplay-film tracks. MusicGen was trained on [20,000 hours of licensed music](https://huggingface.co/facebook/musicgen-small), and Stable Audio Open on [about 486,000 recordings](https://huggingface.co/stabilityai/stable-audio-open-small). Your data is plenty for adapting a model, and far too little for building one.

## 2. Candidate approaches

### 2.1 Pretrained text-to-music models (late 2026)

| Model | Size / output | Weights license | Fine-tuning tooling | Fit for this project |
|---|---|---|---|---|
| [ACE-Step 1.5](https://github.com/ACE-Music/ACE-Step-1.5) | 2B DiT (XL: 4B) + optional 0.6–4B planner LM; 10 s–10 min, full songs | **MIT** ([HF](https://huggingface.co/ACE-Step/Ace-Step1.5)) | Built-in LoRA/LoKr (Gradio and API), [Side-Step](https://github.com/koda-dernet/Side-Step) CLI | Best all-round target: permissive, long-form, instrumental mode, active |
| [MusicGen](https://github.com/facebookresearch/audiocraft) small/medium/melody | 300M / 1.5B; 32 kHz, ~30 s per pass | CC-BY-NC 4.0 (code MIT) | [audiocraft](https://github.com/facebookresearch/audiocraft/blob/main/docs/MUSICGEN.md) full training; [musicgen-dreamboothing](https://github.com/ylacombe/musicgen-dreamboothing) LoRA | Easiest zero-shot on CPU; very well documented; non-commercial |
| [Stable Audio Open 1.0](https://huggingface.co/stabilityai/stable-audio-open-1.0) / [Small](https://huggingface.co/stabilityai/stable-audio-open-small) | ~1.1B / 341M; 44.1 kHz stereo, up to 47 s / 11 s | Stability AI Community License (free under $1M revenue; gated) | [stable-audio-tools](https://github.com/Stability-AI/stable-audio-tools) (fine-tune from checkpoint) | Small is built for CPU/edge inference; trained mostly on Freesound, so stronger on loops and sound design than orchestral cues |
| [YuE2](https://github.com/multimodal-art-projection/YuE) | 3B; 48 kHz stereo songs, symbolic (ABC) plan then audio | CC-BY-NC 4.0 ([HF](https://huggingface.co/m-a-p/YuE2-3B)) | Not documented for fine-tuning | Song/lyrics-first; needs Linux and a 24 GB NVIDIA GPU. Its editable score plan is interesting for leitmotifs |
| [AudioLDM 2-music](https://huggingface.co/cvssp/audioldm2-music), [MusicLDM](https://huggingface.co/ucsd-reach/musicldm) | Latent diffusion, ~10 s | CC-BY-NC-SA 4.0 | Research code | Older (2023–24) and lower quality, but the CLAP-conditioning idea is relevant (2.3) |
| [Magenta RealTime](https://github.com/magenta/magenta-realtime) | 230M–2.4B, streaming | CC-BY 4.0 weights, Apache code | "Future updates will support supervised fine-tuning" | Real-time needs Apple Silicon; offline needs NVIDIA. Not a fit today |

What the main candidates offer:

- **ACE-Step 1.5** reports full songs in under 10 s on an RTX 3090 and inference in under 4 GB of VRAM with quantization and offload. Its LoRA tutorial asks for 16 GB of VRAM (20 GB recommended) and suggests about 500 epochs for ~100 songs. It also says LoKr adapters train about 10× faster than LoRA, and the community Side-Step toolkit claims training down to 8–10 GB. The install guide lists CPU as "inference only… significantly slower", and Intel XPU as tested on a *Core Ultra 9 285H* laptop iGPU. Your Iris Xe is older and not listed, so plan on CPU or the cloud. I did not find a statement of ACE-Step's own training data in its README, so its provenance is less documented than MusicGen's or Stable Audio's.
- **MusicGen** is the most transparent choice: licensed training data, vocals removed, and its full training code is public. The [dreamboothing repo](https://github.com/ylacombe/musicgen-dreamboothing) fine-tuned MusicGen-melody with LoRA on 27 minutes of music in under 15 minutes on an A100, using 10 GB of GPU memory, with about 100 MB adapters. Its advice: few epochs, learning rate 2e-4. The repo was last updated in 2024, so expect some version-pinning work.
- **Stable Audio Open Small** generates up to 11 s at 44.1 kHz in 8 sampling steps and ships Arm-CPU builds, so it is the most CPU-friendly diffusion option. You need to accept the license on Hugging Face and log in to download it.

### 2.2 LoRA and adapters vs. full fine-tuning vs. from scratch

- **LoRA/LoKr (recommended).** You train a few million parameters on top of a frozen model. Adapters are small (tens to hundreds of MB), you can keep several (one per genre, or per composer for private experiments), and they are hard to overfit badly with a few hundred hours of audio. This is what ACE-Step and musicgen-dreamboothing support out of the box.
- **Full fine-tuning.** Only needed to change *how* the model is conditioned (for example swapping the text encoder for CLAP, 2.3). It needs much more GPU memory (audiocraft recommends 16 GB just for *inference* with the 1.5B model) and multi-hour runs on an A100-class GPU.
- **From scratch: no**, except as a learning exercise. Even small published models used thousands to tens of thousands of hours of music and many GPU-days. On ~480 hours you would get muddy, memorized audio, and on CPU it isn't practical at all. Small from-scratch models that *are* worth training here are listed in 2.5.

### 2.3 Conditioning on CLAP embeddings

CLAP puts audio and text in the same space. So a generator can be **trained on CLAP *audio* embeddings of the tracks, with no captions at all, and then driven by CLAP *text* embeddings of screenplay descriptions at inference time.** AudioLDM and MusicLDM work this way ([AudioLDM](https://arxiv.org/abs/2301.12503), [MusicLDM](https://arxiv.org/abs/2308.01546)). Audiocraft ships a ready config for MusicGen, [`clapemb2music.yaml`](https://github.com/facebookresearch/audiocraft/blob/main/config/conditioner/clapemb2music.yaml). It uses a LAION music CLAP checkpoint and quantizes the embedding with a 12-level residual vector quantizer (RVQ), which narrows the gap between audio and text embeddings.

- **Pros:** it uses exactly what this pipeline computes, needs no captioning, and you already have the CLAP embeddings.
- **Cons:** it replaces the text conditioner, so it is full fine-tuning (GPU-heavy, 2.2). The gap between CLAP text and audio embeddings is real: text prompts land in a slightly different region than the audio the model was trained on. And CLAP-score evaluation becomes circular (section 5).
- **A cheaper version you can do on CPU:** train a small "prior" network that maps CLAP *text* embeddings of descriptions to the CLAP *audio* embedding of a fitting track. This is the same idea as the DALL-E 2 prior. It is a few-hundred-KB model that trains in minutes on the cached `.npy` files, it plugs straight into `evaluate.py`'s ranking, and it is a genuine ML model you can iterate on locally. Its output drives retrieval (2.4), or a CLAP-conditioned generator if you get that far.

### 2.4 Retrieval-augmented generation

`rank.py` already retrieves the best real tracks for each description. Those tracks can be fed to a generator as an *audio* prompt instead of, or alongside, the text:

- [MusicGen-melody](https://huggingface.co/facebook/musicgen-melody) takes a chromagram (melody/harmony outline) from a reference clip, and [MusicGen-Style](https://github.com/facebookresearch/audiocraft/blob/main/docs/MUSICGEN_STYLE.md) takes a short style excerpt. Both are CC-BY-NC.
- ACE-Step 1.5 supports reference audio, "cover" and repaint modes.
- Stable Audio supports audio-to-audio from an init clip.

This gives the strongest "sounds like a film score" results with no training at all, so it is a good second baseline. The catch: the closer the output follows a copyrighted reference, the closer it gets to copying. Keep it private and check outputs for near-duplicates (section 6).

### 2.5 Symbolic (MIDI) route

Generate notes instead of audio, then render them with a sample library or SoundFont (for example FluidSynth with a free orchestral SoundFont).

- Tools: [text2midi](https://github.com/AMAAI-Lab/Text2midi) is an Apache-2.0 model trained on [MidiCaps](https://huggingface.co/datasets/amaai-lab/MidiCaps) (168k captioned MIDIs) and supports CPU inference. The [Anticipatory Music Transformer](https://github.com/jthickstun/anticipation) (Apache-2.0) does infilling and accompaniment. YuE2's ABC score plan is another symbolic layer.
- Getting MIDI from your audio: [basic-pitch](https://github.com/spotify/basic-pitch) (Apache-2.0) is light and runs on CPU, but its own README says it "works best on one instrument at a time". Dense orchestral mixes will transcribe poorly, and that is the bottleneck of this route.
- **Pros:** CPU-friendly, editable (you can enforce a leitmotif across cues), small models are trainable from scratch, and the output is a score you can open in a DAW.
- **Cons:** rendered MIDI sounds like a mock-up, not a recorded orchestra. Transcription noise also limits what you can learn from your own audio.
- **Verdict:** a good side project and the best match for "train something yourself on CPU", but not the main path to convincing audio.

### 2.6 Screenplay arc to a sequence of cues

The descriptions already come in story order, one per eighth of the screenplay, which is a natural cue sheet. A fuller version:

1. **Cue sheet.** Ask the LLM for structured JSON per part: duration, intensity (1–10), tempo (BPM), key/mode, instruments, the transition into the next cue, and a leitmotif ID ("main theme", "villain motif").
2. **Motifs.** Create each motif once: a short MIDI from text2midi or YuE2's ABC plan, or a generated 10 s audio clip.
3. **Render each cue**, conditioned on its description plus its motif: melody conditioning in MusicGen-melody, reference or cover mode in ACE-Step. Set length and BPM where the model supports it (ACE-Step exposes duration, BPM, key and time signature).
4. **Stitch** with crossfades. ACE-Step's repaint/extend can also help across boundaries.

This is the most "film score"-like goal, and it adds the evaluation question of coherence across cues. Treat it as phase 4, after single cues are good.

## 3. Turning the pipeline's outputs into a training set

### 3.1 Which text to train on

| Option | How | Pros | Cons |
|---|---|---|---|
| A. Screenplay descriptions paired with same-film tracks | Each description is paired with its own film's top-k tracks by CLAP similarity (or the track at the matching album position) | Uses screenplay language directly | Noisy, circular through CLAP, only ~84 films |
| B. Captions of the tracks themselves | Caption each track or clip from the audio | One accurate caption per clip; covers all 369 films | Needs a captioner; style must match the test-time prompts |
| C. Hybrid (recommended) | B's caption plus the film's genre, and optionally the screenplay part whose position matches the track's album position | Accurate audio content plus some story context | A bit more code |

Captioners, from cheapest to strongest:

- **CLAP zero-shot tags (CPU, free, already installed).** Score each clip against a fixed vocabulary (moods, instruments, tempo words, intensity, "with choir", "solo piano"…) with `clap.embed_texts`. Add a tempo estimate (for example librosa, a new dependency in a separate env) and fill a template. Optionally have the existing Ollama `qwen2.5:3b` rewrite the tags into one sentence **in the same style as the screenplay descriptions** ("mood, tempo, instruments, intensity; no names"). Matching the training-caption style to the test-prompt style matters a lot.
- **[LP-MusicCaps](https://arxiv.org/abs/2307.16372)** (MIT): an older (2023) music captioner for 10 s clips. CPU is possible but slow.
- **[Qwen2-Audio-7B-Instruct](https://huggingface.co/Qwen/Qwen2-Audio-7B-Instruct)** (Apache-2.0): better captions, but realistically needs a GPU. Qwen2.5-Omni has its own license ("other"). NVIDIA's [Music Flamingo](https://huggingface.co/nvidia/music-flamingo-hf) is strong but "for non-commercial research purposes only".
- **ACE-Step's own auto-label LM** (in its LoRA UI): convenient if ACE-Step is the target, though it runs on GPU.

### 3.2 Filtering and cleaning

- **Drop songs with vocals.** Some albums are song compilations (the README mentions Pulp Fiction), and pop songs would teach the wrong thing. A CLAP zero-shot check ("singing voice" vs "instrumental") is cheap. MusicGen's makers used [Demucs](https://github.com/facebookresearch/demucs) source separation for this, which is heavier.
- **Drop very short tracks** (under 20 s), dialogue snippets and suites that duplicate other tracks. Deduplicate near-identical tracks across albums (CLAP cosine above about 0.97 is a reasonable start, but tune it).
- **Filter by similarity and rank, carefully.** For option A, keep a pair only if the track is in its own film's top-k for that description *and* the film beats random in `evaluation.csv`. Don't filter option B or C by CLAP similarity to the screenplay text, or you bake CLAP's biases into the data.

### 3.3 Clip length and units

- MusicGen trains on segments of up to about 30 s. Stable Audio Open 1.0 goes up to 47 s and Small up to 11 s. ACE-Step trains on whole songs and handles 10 s to 10 min.
- A practical unit is **30 s clips** (with a 10 s variant for Small), taken from the musically densest parts of each track. CLAP clip energy or similarity to the track's mean vector works for choosing them.
- `embed_tracks.py` saves only the *mean* vector per track. Per-clip vectors would need a new script that re-embeds and saves every clip. It costs about the same CPU time as step 1, so run it after the current pipeline finishes.

### 3.4 Split by film, and group franchises

- **Never split a film** across train and test. Clips of one track are near-copies of each other.
- **Group franchises and sequels** (The Godfather I/II, Lord of the Rings, Star Wars, Toy Story…), which the IMDb top 250 list contains many of. They share themes, so put each group entirely in train or entirely in test.
- Optionally also hold out **composers**, to test whether the model generalizes beyond styles it has seen. With ~84 screenplay films, that may leave too few test films, so report both splits if you can.
- **Suggested split:** of the ~84 screenplay films, roughly 60 train, 10 validation and 14 test, grouped by franchise. The ~285 films without screenplays go into training only (captions, option B). The 3 `--test` films are a handy dev set but too few for conclusions.

### 3.5 Size

- About 1,700 screenplay-film tracks is roughly 100 hours (estimate), or about 12,000 30-second clips. All 7,700 tracks is roughly 480 hours.
- For a LoRA, a curated **1,000–3,000 clips (8–25 hours)** is a good first run. ACE-Step's guide uses ~100 songs, and MusicGen LoRAs work with under an hour of audio. Scale up only if validation scores keep improving.

## 4. Compute reality

| Task | Your laptop (CPU only) | Free GPU (Colab or Kaggle, T4 16 GB) | Rented GPU (24–80 GB) |
|---|---|---|---|
| Captioning with CLAP tags and Ollama | Yes (hours, like step 1) | Faster | Not needed |
| Text-to-audio-embedding prior (2.3) | Yes (minutes) | Not needed | Not needed |
| MusicGen-small zero-shot, 10 s clip | Yes, slowly (estimate: tens of seconds to a few minutes per clip) | Seconds | Seconds |
| Stable Audio Open Small, 11 s clip | Yes (designed for CPU/edge; x86 speed unmeasured) | Seconds | Seconds |
| ACE-Step 1.5 inference | "Slow, for testing only" (official docs) | Yes (under 4 GB tier) | Fast |
| MusicGen-small/melody LoRA | No | Feasible (10–16 GB used on A100 in the reference run) | Comfortable |
| ACE-Step 1.5 LoRA/LoKr | No ("not recommended" on CPU) | Borderline (official minimum 16 GB; Side-Step claims 8–10 GB) | Comfortable on a 24 GB 3090/4090 |
| Full fine-tune with CLAP conditioning | No | No | A100/H100-class, multi-hour |

Notes:

- **Free tiers.** Free Colab runs notebooks for at most 12 hours, subject to availability ([Colab FAQ](https://research.google.com/colaboratory/faq.html)). Kaggle has historically given about 30 GPU-hours a week on T4/P100; check the current quota, since I could not load that page. Both suit LoRA experiments in 1–4 hour chunks, as long as you checkpoint often.
- **Rentals.** RunPod, Vast.ai and Lambda rent 24 GB consumer GPUs for well under a dollar an hour and A100s for a few dollars an hour. Prices move, so check before you start. A whole LoRA experiment is usually a single-digit number of GPU-hours.
- **Rough training time (estimate).** The MusicGen-melody reference run processed about 108 audio-minutes (27 min × 4 epochs) in 15 minutes on an A100, about 7× real time. Extrapolating, one epoch over 8 hours of clips is about 1 A100-hour, or roughly 4–6 T4-hours. ACE-Step reports "8 songs, 1 hour on a 3090" for LoRA, with LoKr about 10× faster.
- **Your laptop.** Don't run generation while the matching pipeline is embedding; both are CPU-bound. The Iris Xe can't run CUDA, and PyTorch's Intel XPU support targets Arc and Core Ultra graphics, so don't count on it.
- **Environments.** Use separate virtual environments for generation (for example `.venv-gen` for MusicGen via `transformers`, and ACE-Step's own `uv` setup, which wants Python 3.11–3.12). Your `.venv` is Python 3.11.2, but audiocraft and ACE-Step pin their own torch versions, and you don't want them touching the matching pipeline's environment.

## 5. Evaluating generated music

Use several measures, because each one alone can be gamed:

1. **CLAP score (text fit).** Cosine similarity between the CLAP audio embedding of the generated clip and the CLAP text embedding of its description. `matching/clap.py` does this already. Report it next to two references: real tracks from the same film, and random tracks from the pool. Use a *second* CLAP model (`laion/clap-htsat-unfused`, already cached) as the headline number if CLAP was used to build the training pairs or to condition the model.
2. **Retrieval rank (film specificity).** This reuses `evaluate.py`'s logic. For each held-out film, generate clips from its descriptions and embed them with CLAP. Then score every real track in the pool by similarity to the generated clips (mean, and top-2, as now), and report where the film's own real tracks rank, with `own_track_ranks` and `summarize`. If generation captures something about the film, its tracks rank above random. Also run the same method on the genre-only prompt as a control. Two useful bounds: the real tracks themselves (retrieval from `rank.py`) are the ceiling, and `random` is the floor.
3. **FAD ([Fréchet Audio Distance](https://arxiv.org/abs/1812.08466)).** This measures whether the generated set as a whole sounds like the real set. Use [fadtk](https://github.com/microsoft/fadtk) (MIT) with `clap-laion-music` and one non-CLAP embedding (EnCodec or MERT; note MERT is CC-BY-NC). The reference set is held-out real film-score clips. FAD is biased with small samples: use a few hundred clips per system, report fadtk's FAD-∞, and compare systems on the same reference set. Its per-song FAD mode helps find outliers.
4. **Memorization check.** For each generated clip, find its nearest training clip by CLAP and flag anything above roughly 0.95 cosine, then listen to the flagged ones. This matters for both quality and legal reasons.
5. **Listening tests.** A small blind test: for 10–20 scene excerpts, play the real track, a random-film track, the zero-shot generation and the fine-tuned generation in random order. Rate fit-to-scene and audio quality from 1 to 5. A few friends and an hour is enough to catch problems the metrics miss.

Compare in one table: zero-shot, zero-shot with the genre-only prompt, retrieval-augmented, LoRA fine-tuned, and the real-track ceiling.

## 6. Legal and ethical

*Not legal advice; rules differ by country and are changing fast.*

- **How the audio was obtained.** The tracks were downloaded from YouTube Music with yt-dlp. YouTube's [Terms of Service](https://www.youtube.com/static?template=terms) forbid you to "access, reproduce, download… any Content except as expressly authorized". In the labels' lawsuit against Suno, UMG, Capitol and Sony amended their complaint in August 2026 to add a DMCA anti-circumvention claim over obtaining YouTube audio for training, and Suno admitted using yt-dlp ([summary with sources](https://en.wikipedia.org/wiki/Suno_AI)). The download method itself is a legal exposure, separate from the training.
- **Training as fair use is unsettled.** In [Bartz v. Anthropic](https://en.wikipedia.org/wiki/Anthropic) (June 2025), the court found training on lawfully acquired books to be fair use, but treated pirated copies separately. That case ended in a $1.5B settlement approved in July 2026. The US Copyright Office's [Part 3 report on generative AI training](https://www.copyright.gov/ai/) (pre-publication, May 2025) says the answer depends on the facts. Music is also being settled through licensing: Suno signed deals with Warner (November 2025) and BMG (August 2026), and its 2026 v6 models were trained on partner-licensed data. Commercial music AI is heading toward licensed data.
- **Model licenses.** MusicGen, MusicGen-melody/style, YuE2 and MERT are CC-BY-NC 4.0, and AudioLDM 2/MusicLDM are CC-BY-NC-SA: personal research is fine, selling outputs or the model is not. Stable Audio Open is free under $1M annual revenue ([license](https://stability.ai/license)). ACE-Step 1.5 is MIT. LAION CLAP is Apache-2.0. A permissive model license does **not** make outputs trained on copyrighted scores safe to use.
- **Practical guardrails for this project:**
  - Keep the dataset, adapters and generated audio private, and don't upload adapters trained on these scores to Hugging Face.
  - Don't publish or monetize outputs, and don't present them as any composer's work.
  - Run the memorization check (section 5) and discard near-copies.
  - Avoid "in the style of <composer>" adapters, even privately, unless you are clear on why you want them.
  - If the project might ever go public, rebuild the training set from licensed or permissively licensed music, for example CC-licensed FMA tracks or production-library music with AI-training rights, and keep this dataset only for analysis.

## 7. Recommended roadmap

### Phase 0: baselines and the go/no-go gate (CPU, 1–2 evenings, after the current pipeline finishes)

1. Read `results/evaluation.md`. If `descriptions_mean` and `descriptions_top2` don't clearly beat `random` (for example, mean percentile not well below 50), fix the descriptions first: try a larger Ollama model, add the cue-sheet fields from 2.6, or prompt for more concrete instrumentation. The generator can't be more specific than its prompts.
2. Create a separate environment and install `transformers`, `scipy` and `soundfile` there. Generate 10 s clips with **MusicGen-small** for the 3 `--test` films: every description, 2–4 samples each, plus the genre-only prompt and a generic "orchestral film score" prompt as controls. (Optionally do the same with Stable Audio Open Small after accepting its license.)
3. Score with CLAP and the audio retrieval rank (section 5), and listen. This is your baseline table.

**New code (a new `generation/` package beside `matching/`; nothing in `matching/` changes):**

- `generation/zero_shot.py` reads `cache/descriptions/*.json` and writes `cache/generated/<system>/<film>/<description>_<sample>.wav` plus a manifest CSV.
- `generation/score.py` embeds generated clips with `matching.clap.embed_clips` and computes CLAP score. It also computes the audio retrieval rank, using `matching.rank.load_pool` and `matching.evaluate.own_track_ranks` / `summarize`, then writes `results/generation_eval.csv/.md`.

### Phase 1: dataset and a CPU-trainable model (CPU, a week of evenings)

1. `generation/clips.py`: re-embed tracks and save **per-clip** CLAP vectors, choose 30 s (and 10 s) training clips, and run the vocal, short-track and duplicate filters.
2. `generation/caption.py`: caption with CLAP tags, tempo, and an Ollama rewrite in the screenplay-description style (option C).
3. `generation/split.py`: a film-grouped split with a franchise table and an optional composer hold-out, written to `cache/generation/split.json`.
4. `generation/prior.py`: train the small text-to-audio-embedding **prior** (2.3) on train films and evaluate it on test films with the `evaluate.py` ranking. This is your first trained model, and a useful retrieval system in its own right.
5. `generation/export.py`: write the dataset in each trainer's format: audiocraft `.json` sidecars, ACE-Step `name.caption.txt`/`.json`, or a Hugging Face `datasets` folder for musicgen-dreamboothing.
6. Retrieval-augmented baseline: top `rank.py` track to MusicGen-melody chroma conditioning (CPU, slow but feasible on a handful of clips).

### Phase 2: LoRA fine-tuning (free or rented GPU, a weekend)

- **Option A (cheapest, free T4):** MusicGen-small or -melody LoRA with musicgen-dreamboothing on 1,000–3,000 captioned clips. Use few epochs and a learning rate around 2e-4, as the repo advises.
- **Option B (best quality, about $5–20 of rental, estimate):** ACE-Step 1.5 LoKr/LoRA on a 24 GB GPU with the "All Instrumental" setting, using the official tutorial or Side-Step.
- Generate for the held-out test films from their **screenplay descriptions**, and compare against phase 0 with `generation/score.py`, FAD (fadtk) and the memorization check.

### Phase 3: conditioning experiments (optional, GPU)

- **CLAP-embedding conditioning:** MusicGen with `clapemb2music` (full fine-tune on an A100-class GPU), or feed the phase-1 prior's predicted audio embeddings into it. This tests whether skipping captions entirely does better.
- **Adapters by genre** using the pipeline's genre labels, and ablations: captions only, captions plus genre, captions plus screenplay part.

### Phase 4: screenplay to a full cue sequence

- `generation/cue_sheet.py` asks the LLM for a JSON cue sheet per screenplay: parts, durations, intensity, BPM, key, motif IDs and transitions.
- `generation/render_score.py` renders the cues with motif conditioning and crossfades, and writes one WAV per film plus a timeline.
- Evaluate coherence (CLAP similarity between consecutive cues, motif recurrence) and run the listening test.

### Side track: symbolic

Use text2midi or the Anticipatory Music Transformer to generate cue motifs, render them with FluidSynth, and optionally fine-tune on basic-pitch transcriptions of the more sparsely orchestrated tracks. This is CPU-friendly and fun, but it shouldn't be the main path.

## 8. Things I could not verify

- Exact CPU generation speeds on your laptop. Measure them in phase 0, and log seconds per generated second the way `embed_tracks.py` logs seconds per clip.
- Current Kaggle GPU quotas and current rental prices.
- ACE-Step 1.5's training-data provenance, and whether Intel XPU works on Iris Xe (it is documented only for Core Ultra iGPUs).
- No zero-shot generation test was run: the smallest candidate (MusicGen-small) is a multi-GB download (the repo is about 5.5 GB including duplicate weight formats), and no generation model was in the local Hugging Face cache.

## Sources

Models and code:
- MusicGen model card (license, 20K hours of licensed data, intended use): https://huggingface.co/facebook/musicgen-small; paper: https://arxiv.org/abs/2306.05284
- AudioCraft (MIT code, CC-BY-NC weights, MusicGen/Style/JASCO, training docs): https://github.com/facebookresearch/audiocraft, https://github.com/facebookresearch/audiocraft/blob/main/docs/MUSICGEN.md
- AudioCraft CLAP-embedding conditioner config: https://github.com/facebookresearch/audiocraft/blob/main/config/conditioner/clapemb2music.yaml
- MusicGen LoRA fine-tuning (musicgen-dreamboothing): https://github.com/ylacombe/musicgen-dreamboothing
- Stable Audio Open 1.0 and Small model cards: https://huggingface.co/stabilityai/stable-audio-open-1.0, https://huggingface.co/stabilityai/stable-audio-open-small; papers: https://arxiv.org/abs/2407.14358, https://arxiv.org/abs/2505.08175
- stable-audio-tools (training and fine-tuning): https://github.com/Stability-AI/stable-audio-tools
- Stability AI Community License: https://stability.ai/license
- ACE-Step 1.5 (README, install guide, LoRA tutorial): https://github.com/ACE-Music/ACE-Step-1.5, https://github.com/ACE-Music/ACE-Step-1.5/blob/main/docs/en/LoRA_Training_Tutorial.md, https://github.com/ACE-Music/ACE-Step-1.5/blob/main/docs/en/INSTALL.md
- Side-Step (low-VRAM ACE-Step LoRA/LoKr): https://github.com/koda-dernet/Side-Step
- YuE2: https://github.com/multimodal-art-projection/YuE, weights https://huggingface.co/m-a-p/YuE2-3B
- AudioLDM 2-music: https://huggingface.co/cvssp/audioldm2-music; AudioLDM paper: https://arxiv.org/abs/2301.12503; MusicLDM: https://arxiv.org/abs/2308.01546
- Magenta RealTime: https://github.com/magenta/magenta-realtime
- LAION CLAP: https://github.com/LAION-AI/CLAP, https://huggingface.co/laion/larger_clap_music
- text2midi: https://github.com/AMAAI-Lab/Text2midi (paper https://arxiv.org/abs/2412.16526); MidiCaps: https://arxiv.org/abs/2406.02255
- Anticipatory Music Transformer: https://github.com/jthickstun/anticipation (paper https://arxiv.org/abs/2306.08620)
- basic-pitch: https://github.com/spotify/basic-pitch

Captioning:
- LP-MusicCaps: https://github.com/seungheondoh/lp-music-caps (paper https://arxiv.org/abs/2307.16372)
- Qwen2-Audio-7B-Instruct: https://huggingface.co/Qwen/Qwen2-Audio-7B-Instruct
- Music Flamingo: https://huggingface.co/nvidia/music-flamingo-hf

Evaluation:
- fadtk and "Adapting Frechet Audio Distance for Generative Music Evaluation" (ICASSP 2024): https://github.com/microsoft/fadtk, https://arxiv.org/abs/2311.01616
- Original FAD paper: https://arxiv.org/abs/1812.08466

Compute:
- Google Colab FAQ (free-tier limits): https://research.google.com/colaboratory/faq.html

Legal:
- YouTube Terms of Service: https://www.youtube.com/static?template=terms
- US Copyright Office, Copyright and AI (Part 3: generative AI training): https://www.copyright.gov/ai/
- Bartz v. Anthropic summary: https://en.wikipedia.org/wiki/Anthropic (section "Bartz v. Anthropic"), which cites AP and Bloomberg Law
- Suno lawsuits, licensing deals and the yt-dlp admission: https://en.wikipedia.org/wiki/Suno_AI, which cites Music Business Worldwide
