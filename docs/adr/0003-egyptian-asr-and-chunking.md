# 3. Egyptian code-switching ASR and VAD-aware chunking

- **Date:** 2026-12-06
- **Status:** Accepted

## Context

The target recordings are primarily Egyptian Arabic with English code-switching. Generic
Whisper models often transliterate or translate dialect terms, and fixed-window chunking
cuts sentences in half, which damages both retrieval and timestamps. The laptop has 8 GB
of RAM and no GPU.

## Decision

- **Primary ASR:** `mohammedaly22/whisper-large-v3-turbo-egyptian-code-switching`, converted
  from Transformers BF16 to **CTranslate2 int8** for CPU inference via `faster-whisper`.
- **Fallback ASR:** `Systran/faster-whisper-small`, loaded automatically if the primary
  model fails to load or transcribe. The engine also exposes a forced-fallback path.
- **Language:** auto-detect by default (`ASR_LANGUAGE` empty), because the same recording
  switches languages; a fixed language can be set for known material.
- **VAD:** Silero through `faster_whisper.vad.get_speech_timestamps`, plus faster-whisper's
  internal VAD filter during transcription.
- **Chunking:** group timestamped segments up to 2,048 characters, cutting at VAD-supported
  pauses (≥ 0.55 s by default) once a group has at least 280 characters. Long groups are
  split into ~1,024-character pieces with 256-character overlap, interpolating timestamps
  from character offsets.
- **Lazy loading:** the model loads on the first job, not at app startup, so the library
  and chat remain responsive while the engine warms up.
- **Preparation script:** downloads into `data/models/`, uses `HF_HOME` inside the project,
  and lowers process priority during conversion to keep the laptop usable.

## Alternatives considered

- **Hosted ASR APIs.** Faster to start, but sends all media off-device, costs per minute,
  and conflicts with the local-first privacy boundary.
- **Whisper `small` only.** Lower RAM and download, but materially weaker on Egyptian
  dialect and code-switching; kept as a fallback instead.
- **Float16/float32 CT2.** Better numerical fidelity, but roughly 2× the memory and slower
  on CPU; int8 is the right trade-off for this hardware.
- **Fixed 30-second windows.** Simple, but cuts words and produces misleading timestamps.
- **Sentence-based chunking.** Needs a reliable Arabic sentence segmenter and still ignores
  pauses; VAD boundaries better reflect how people actually speak.

## Consequences

- One-time download of about 2.1 GB and a CPU-heavy conversion; the app remains usable
  during preparation and reports missing models clearly.
- Int8 quantization introduces a small accuracy trade-off in exchange for CPU speed and
  memory headroom.
- Overlapping split pieces duplicate some text in the index; this is intentional for recall
  and the duplicate chunks still carry distinct timestamps.
- Ingestion is serialized in one worker so two Whisper jobs never compete for RAM/CPU.
