# 1. Local-first single-process architecture

- **Date:** 2026-12-06
- **Status:** Accepted

## Context

Timbre targets a single user on an 8 GB CPU-only laptop. The app must ingest local video
and audio, persist a searchable transcript, stream answers, and run without a separate
database, vector service, message broker, or frontend build pipeline. The user's internet
is metered, so runtime dependencies and operational complexity should stay small.

## Decision

Use one Python process built on FastAPI:

- **SQLite** for media metadata, timestamped segments, chunks, and chat messages.
- **Embedded Qdrant** (`QdrantClient(path=...)`) for dense vectors, persisted under
  `data/qdrant`. An optional `QDRANT_URL` switches to a server for larger deployments.
- **A static vanilla HTML/CSS/JS SPA** served by FastAPI, with fonts self-hosted.
- **One background ingestion worker** started in the FastAPI lifespan.
- Run a single Uvicorn process by default.

## Alternatives considered

- **Postgres + Qdrant server + React/Vite.** Better for multi-user scale, but requires
  services, migrations, and a Node build toolchain that this deployment does not need.
- **Chroma or FAISS.** Simpler embedding stores, but weaker payload filtering, persistence,
  and hybrid-search ergonomics than Qdrant for timestamped chunks.
- **A fully client-side app.** Would expose API keys and cannot run Whisper locally at
  usable speed in the browser.
- **SQLite + NumPy brute-force search.** Viable for tiny libraries, but loses the vector
  store abstraction and payload indexing as recordings grow.

## Consequences

- Deployment is `uv sync`, prepare the model, and run one command.
- `data/` is the complete backup unit (database, media, vectors, waveform files).
- Embedded Qdrant has a single writer; multiple Uvicorn workers are unsupported unless
  `QDRANT_URL` points at a server.
- Schema changes are handled by explicit SQLite migrations/`CREATE TABLE IF NOT EXISTS`
  rather than a migration framework.
