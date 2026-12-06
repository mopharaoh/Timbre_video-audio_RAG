# Timbre

**Ask your recordings anything — then jump to the exact second it was said.**

Timbre is a local-first video/audio RAG studio. Upload a recording, get a timestamped
transcript tuned for Egyptian Arabic / English code-switching, then ask questions in
either language. Every answer is grounded in the transcript and the player seeks to the
strongest reranked passage automatically.

![Timbre](docs/preview.svg)

---

## What it does

- **Upload video or audio** (MP4, MOV, MKV, WebM, MP3, WAV, M4A, Opus, FLAC, and more).
- **Transcribe with timestamps** using
  [`mohammedaly22/whisper-large-v3-turbo-egyptian-code-switching`](https://huggingface.co/mohammedaly22/whisper-large-v3-turbo-egyptian-code-switching),
  converted to CTranslate2 int8 for CPU. A lighter `faster-whisper-small` model is used
  automatically if the primary model cannot load.
- **VAD-aware chunking**: Silero voice activity detection finds real pauses; passages are
  cut at speech boundaries. Anything over 2,048 characters is split into 1,024-character
  pieces with 256 characters of overlap, and every piece keeps its start/end time.
- **Hybrid retrieval**: BM25 keyword search + Cohere `embed-v4.0` dense vectors, fused with
  Reciprocal Rank Fusion, then reranked by Cohere `rerank-v3.5`.
- **Grounded answers**: Gemini `gemini-2.5-flash` answers only from the retrieved transcript
  context, in the language of the question, with timestamps. Inline citation times are
  validated against the retrieved segments, so every time shown is real and clickable.
- **Seek-to-source**: the top reranked chunk's `start` is sent before the answer streams and
  the player jumps there. Click any timestamp or source chip to move again.
- **Local media, persistent library**: original files stay on disk; SQLite stores metadata,
  transcripts, chunks and conversations; Qdrant persists its vectors on disk.

---

## Quick start

### Prerequisites

- Windows, macOS or Linux with **Python 3.10–3.12** and [`uv`](https://docs.astral.sh/uv/).
- **FFmpeg** and **FFprobe** on `PATH`.
- About **3 GB of free disk space** for the two ASR models and runtime data.
- Internet access for Cohere, Gemini, and the one-time model download.

> **Metered connection warning:** the primary model is about **1.6 GB** and the fallback is
> about **460 MB** (roughly 2.1 GB total). On a 30 Mbps line that is at least 10–20 minutes
> of downloading, plus CPU-heavy conversion. The preparation script lowers its process
> priority so the laptop stays usable. You can skip the fallback with `--skip-fallback` if
> you are tight on quota.

### 1. Install

```bash
cd video_audio_rag_project
uv sync
```

### 2. Configure keys

```bash
cp .env.example .env
```

Set `COHERE_API_KEY` and `GEMINI_API_KEY` in `.env`. They are read by the server only and
are never sent to the browser.

### 3. Prepare the speech model (one time)

```bash
uv run python scripts/prepare_asr_model.py
```

This downloads the fine-tuned checkpoint into `data/models/`, converts it to CTranslate2
int8, and downloads the small fallback. Useful flags:

```bash
uv run python scripts/prepare_asr_model.py --skip-fallback
uv run python scripts/prepare_asr_model.py --download-only
uv run python scripts/prepare_asr_model.py --convert-only
```

If the model is not ready yet, the app still starts and the engine badge shows what is
missing. Uploaded files wait or fail cleanly rather than crashing the server.

### 4. Run

```bash
uv run uvicorn app.main:app --host 127.0.0.1 --port 8000
```

Open **http://127.0.0.1:8000**.

> Run a single server process when using embedded Qdrant. Embedded Qdrant is a local
> on-disk store and cannot be shared by multiple workers. For multi-worker deployment,
> set `QDRANT_URL` to a Qdrant server and run behind a process manager.

---

## How it works

```text
 Upload
   │
   ▼
 FFprobe ──► FFmpeg: 16 kHz mono WAV + browser playback file
   │
   ▼
 Silero VAD ──► faster-whisper (CTranslate2 int8)
   │                 └─ Egyptian Arabic / English, timestamped segments
   ▼
 VAD-aware grouping ──► 1,024-char splits + 256 overlap for >2,048-char passages
   │
   ├──────────────► SQLite: media, segments, chunks, messages
   │
   ├──────────────► Cohere embed-v4.0 ──► Qdrant (on disk, cosine, 1024d)
   │
   └──────────────► BM25 index (rebuilt from SQLite on demand)
                          │
 Question ────────────────┤
                          ▼
              Dense top-k + BM25 top-k ──► RRF fusion
                          │
                          ▼
              Cohere rerank-v3.5 (top 5)  ──► fallback to hybrid scores
                          │
                          ├─► SSE `meta`: sources + top chunk start
                          ▼
              Gemini 2.5 Flash, transcript-only prompt
                          │
                          ▼
              SSE `token`s ──► UI streams answer and seeks player
```

### Grounding contract

The generator receives only the reranked transcript passages, each labelled with its time
range. Its system prompt forbids outside knowledge and requires the model to say the
recording does not contain the answer when that is true. If retrieval returns no chunks,
Timbre skips the model call and returns a localized "not found" message.

### Retrieval details

| Stage | Implementation | Default |
|---|---|---|
| Dense | Cohere `embed-v4.0` (fallback `embed-multilingual-v3.0`) | top 30 |
| Keyword | `rank_bm25` over normalized Arabic/English tokens | top 30 |
| Fusion | Reciprocal Rank Fusion, `k = 60` | top 24 candidates |
| Rerank | Cohere `rerank-v3.5` | top 5 |
| Fallback | Hybrid score order when Cohere rerank is unavailable | — |

Arabic normalization removes diacritics and tatweel and unifies alef/ya/ta-marbuta forms;
English and Egyptian Arabic stopwords are filtered. BM25 is an in-process index per
recording, rebuilt lazily from SQLite after a restart.

### Chunking rules

1. Group consecutive ASR segments while the group is under 2,048 characters.
2. Cut when there is a VAD-supported pause (default ≥ 0.55 s) and the current group has at
   least 280 characters.
3. Also cut at a segment gap once a group reaches 120 seconds.
4. Merge tiny leftover fragments into a neighbour when the result fits.
5. If a group still exceeds 2,048 characters, split it into ~1,024-character pieces with
   256 characters of overlap, interpolating timestamps from character offsets.

---

## Configuration

All settings are optional except the two keys. See `.env.example` for the full list.

| Variable | Default | Purpose |
|---|---|---|
| `COHERE_API_KEY` | — | Embeddings + reranking |
| `GEMINI_API_KEY` | — | Grounded answers |
| `ASR_MODEL` | `data/models/whisper-large-v3-turbo-egyptian-ct2-int8` | Primary CT2 model |
| `ASR_FALLBACK_MODEL` | `data/models/faster-whisper-small` | Light fallback |
| `ASR_COMPUTE_TYPE` | `int8` | CPU quantization |
| `ASR_LANGUAGE` | auto | Force a language if needed |
| `QDRANT_PATH` | `data/qdrant` | Embedded Qdrant directory |
| `QDRANT_URL` | empty | Optional Qdrant server |
| `MAX_UPLOAD_MB` | `2048` | Per-file upload limit |
| `CHUNK_MAX_CHARS` | `2048` | Group size before splitting |
| `CHUNK_SPLIT_CHARS` | `1024` | Split piece size |
| `CHUNK_OVERLAP_CHARS` | `256` | Overlap between split pieces |
| `RERANK_TOP_N` | `5` | Passages sent to Gemini |

Relative paths resolve against the project root.

---

## API

| Method | Path | Description |
|---|---|---|
| `GET` | `/api/health` | Service and model status |
| `GET` | `/api/config` | UI limits and active models |
| `GET` | `/api/media` | Library list |
| `POST` | `/api/media` | Upload a file (multipart `file`) |
| `GET` | `/api/media/{id}` | Media metadata + transcript segments |
| `GET` | `/api/media/{id}/file` | Range-capable playback stream |
| `GET` | `/api/media/{id}/waveform` | Compact peak array |
| `GET` | `/api/media/{id}/messages` | Conversation history |
| `DELETE` | `/api/media/{id}/messages` | Clear conversation |
| `DELETE` | `/api/media/{id}` | Delete media, transcript, vectors, chat |
| `POST` | `/api/media/{id}/retry` | Retry a failed ingestion |
| `POST` | `/api/chat` | Non-streaming grounded answer |
| `POST` | `/api/chat/stream` | SSE: `meta`, `token`, `error`, `done` |

Interactive API docs: **http://127.0.0.1:8000/api/docs**

### SSE contract

```text
event: meta
data: {"sources": [...], "top": {"start": 42.3, ...}, "timings": {...}, ...}

event: token
data: {"text": "The budget was "}

event: done
data: {"message_id": 12, "answer": "...", "timings": {...}, "error": null}
```

The frontend seeks as soon as `meta` arrives, before the first token, so the moment is
already on screen while the answer is being written.

---

## Project layout

```text
video_audio_rag_project/
├── app/
│   ├── main.py           FastAPI routes, SSE, uploads, static frontend
│   ├── config.py         Pydantic settings and paths
│   ├── db.py             SQLite schema and data access
│   ├── media.py          FFprobe/FFmpeg, playback, waveform
│   ├── asr.py            Whisper CT2 model, VAD, transcription
│   ├── chunking.py       VAD-aware grouping and long-text splitting
│   ├── bm25.py           Arabic/English tokenizer + BM25
│   ├── embeddings.py     Cohere embeddings with fallback
│   ├── qdrant_store.py   Embedded/server Qdrant wrapper
│   ├── rerank.py         Cohere rerank with graceful fallback
│   ├── retrieval.py      Dense + BM25 + RRF + rerank
│   ├── generation.py     Gemini grounded prompts and streaming
│   ├── pipeline.py       Background ingestion worker
│   ├── services.py       Service container and startup
│   └── static/           Self-hosted SPA (no CDN, no build step)
├── scripts/
│   ├── prepare_asr_model.py  Download + CT2 conversion (PEP 723)
│   └── check_services.py     Diagnostics for keys, Qdrant, models
├── tests/                Chunking, BM25, and citation unit tests
├── docs/adr/             Architecture Decision Records
└── data/                 Runtime only (ignored by git)
```

---

## Design notes

- **No frontend build step.** The UI is hand-written HTML/CSS/JS with self-hosted fonts,
  so it starts instantly and works offline on the LAN.
- **CPU-first.** The primary model is CTranslate2 int8 with six CPU threads by default;
  the fallback model is small enough for an 8 GB laptop under memory pressure.
- **Lazy model loading.** The ASR model loads on the first transcription, not at startup,
  so the library and chat remain responsive while the engine warms up.
- **One background worker.** Ingestion is serialized to protect RAM and avoid two Whisper
  jobs competing for the CPU. Uploads queue and report progress.
- **Fail soft.** Cohere embedding/rerank failures degrade to the available retriever;
  rerank failures fall back to RRF scores; a missing ASR model produces a clear retryable
  error rather than a server crash.
- **Privacy boundary.** Uploaded media never leaves the machine. Transcript text is sent
  to Cohere for embeddings/reranking and to Gemini for answers. Do not upload material you
  cannot share with those providers.

---

## Development

```bash
uv run pytest
uv run python scripts/check_services.py
```

The parent `D:\training\sprints` directory is a uv workspace; the project uses the shared
virtual environment at `D:\training\sprints\.venv`. On Windows, set
`$env:PYTHONIOENCODING='utf-8'` before running scripts that print Arabic.

### Troubleshooting

| Symptom | Fix |
|---|---|
| Engine badge says “ASR model not ready” | Run `uv run python scripts/prepare_asr_model.py` |
| “Could not find ffmpeg” | Install FFmpeg and put `ffmpeg`/`ffprobe` on `PATH` |
| Upload processes then fails at indexing | Check `COHERE_API_KEY` and network access |
| Answers fail but search works | Check `GEMINI_API_KEY`; the sources still seek correctly |
| Embedded Qdrant lock error | Stop other Timbre processes; embedded Qdrant is single-process |
| Arabic text crashes console output | `$env:PYTHONIOENCODING='utf-8'` |
| Browser cannot seek a video | Timbre remuxes to MP4 with `+faststart`; check the server log for FFmpeg errors |

---

## License

Private project scaffold.
