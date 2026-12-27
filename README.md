# ClipMint

Turns long videos into vertical (9:16) clips of 30 to 90 seconds. Everything runs on your own
computer: transcription, the LLM that picks the moments, face detection and rendering. No cloud
API and no GPU required.

```mermaid
flowchart LR
    A[File or URL] --> B[Audio<br/>ffmpeg]
    B --> C[Transcript<br/>faster-whisper]
    C --> D[LLM picks sentences<br/>Ollama]
    D --> E[Framing<br/>YuNet faces + scene cuts]
    E --> F[Vertical clips<br/>ffmpeg]
```

## Getting started

Requirements: Linux, [ffmpeg](https://ffmpeg.org), [uv](https://docs.astral.sh/uv/), Node 22+ and
[Ollama](https://ollama.com).

```sh
ollama pull qwen3.5:4b
(cd frontend && npm ci && npm run build)
cd backend
uv run clipmint serve        # http://127.0.0.1:8000
```

There is also a command line: `uv run clipmint process VIDEO_OR_URL`. Names and jargon that Whisper
misspells can be listed in the interface, or with `--terms "evals, a16z"`. List only words that are
really said in the video.

The Whisper and face detection models are downloaded on first use. Videos and clips are kept in
`data/`, in folders such as `2026-12-22_13h41_Video_title`, so sorting by name also sorts by date. To
delete a video, delete its folder. Links are downloaded in `.data-imports/` and only move to `data/`
when complete. Failed downloads stay listed, so that you can retry them, until the app restarts.
Only import videos that you own or may reuse.

## How it works

**The LLM points, the code measures.** A 4B model judges text well but is unreliable with numbers.
It receives numbered sentences and answers with sentence IDs, constrained by a JSON schema. The
code turns IDs into times, enforces 30-90 seconds, moves cuts that would break a sentence and removes overlaps.
Invalid answers are retried, and if none is usable the video fails with a clear message.

**Only speech produces clips.** The LLM only reads text, so videos with fewer than 40 words per
minute are rejected after the transcription.

**One heavy model at a time.** The target machine has 6.5 GB of RAM. Whisper runs in a process that
exits when done, which is the only dependable way to return its memory, and the LLM is unloaded
after use. If the system kills Whisper for lack of memory, the user gets a clear message.

**Resuming is just "does the file exist?".** Each stage writes one output, moved into place only
when complete. After a crash, finished stages are skipped.

**No database.** There is one user and one job at a time, so each video is a folder of JSON files,
written atomically. Only the worker changes them; the API leaves request files for it. All access
goes through [`storage.py`](backend/clipmint/storage.py), the place to change if search or several
workers are ever needed.

**Each scene gets the layout that suits it.** Long videos often alternate between someone talking,
gameplay and slides, so one layout per clip is not enough. A prominent face fills the frame, a webcam
over moving content goes above that content, and the rest is shown whole over a blurred background.
Slides and screens, recognised by their plain background, are always shown whole, because a crop
would cut the text.

**Fixed crops instead of tracking.** The crop only moves within a scene if the face leaves its
center for a second.

**Pauses are measured, not guessed.** Silences of 0.6 s or more, compared with the volume of the
speech in the clip, are shortened to 0.3 s. Word times from Whisper are too rough for that. A clip
with music or game sound in the background has no silence, so nothing is cut from it.

**Every clip can be adjusted.** The interface changes where a clip starts and ends, its layout and
whether pauses are cut, and renders only that clip again.

## Performance

Measured on a Ryzen 5 7520U (4 cores, 6.5 GB of RAM, no dedicated GPU):

| Stage | Result |
|---|---|
| Transcription, Whisper `small` int8 | about 4x faster than real time |
| Selection, `qwen3.5:4b` | about 90 s per 5-minute window |

Selection leaves very little free memory at this size, so close other programs first. Smaller
models can be set in [`config.py`](backend/clipmint/config.py). To measure your machine, run
`uv run python scripts/benchmark.py VIDEO` in `backend/`.

## Development

In `backend/`:

```sh
uv run pytest                                   # includes real ffmpeg renders, with fake AI models
uv run ruff check . && uv run mypy clipmint     # style and strict typing
```

For the interface with hot reload, keep the server running and run `npm run dev` in `frontend/`.

## Limitations

- When someone moves across the frame, the crop jumps instead of panning smoothly.
- YouTube may ask for a login before allowing a download. Import the file instead, or start the app
  with `CLIPMINT_COOKIES_FROM_BROWSER=firefox uv run clipmint serve`. This uses your logged-in session, so use it
  sparingly: YouTube may restrict accounts that download a lot.
- When other downloads fail, update with `cd backend && uv sync --upgrade-package yt-dlp`.
- Captions are not available yet.
