# 4. Stream answers over SSE with an immediate seek contract

- **Date:** 2026-12-06
- **Status:** Accepted

## Context

The core interaction is "ask, then jump to the moment." Waiting for a complete Gemini
answer before moving the player makes the app feel slow even when retrieval is fast. The
browser also needs sources, timings, and the best passage before the text arrives, and it
must handle cancellation without losing the partial answer.

## Decision

- `POST /api/chat/stream` returns `text/event-stream` with four event types:
  - `meta`: sources, top reranked chunk, timings, rerank flag, warnings.
  - `token`: incremental answer text.
  - `error`: a generation failure that still allows sources to be used.
  - `done`: final message id, assembled answer, timings, error.
- Retrieval runs before the response stream starts. The `meta` event is emitted first, so
  the client seeks to `top.start` before generation tokens arrive.
- Gemini generation is streamed through `generate_content_stream`.
- The assistant message is saved in a `finally` block, so a browser disconnect still keeps
  the partial answer.
- The client aborts the fetch on navigation or stop; the server stops generating and saves
  what it has.
- Auto-seek is a user toggle; manual timestamp and source chips always seek.
- SSE responses set `Cache-Control: no-cache, no-transform`, `Connection: keep-alive`, and
  `X-Accel-Buffering: no` to avoid proxy buffering.

## Alternatives considered

- **One JSON response.** Simpler, but the player waits for the full answer and long answers
  feel unresponsive.
- **WebSockets.** Bidirectional and flexible, but unnecessary for one-way token streaming
  and adds connection lifecycle complexity.
- **Separate search and answer endpoints.** The client could seek earlier, but adds a
  round-trip and duplicates retrieval state between requests.
- **Client-side polling for answer chunks.** More requests, worse latency, harder cleanup.

## Consequences

- The frontend needs a small SSE parser over `fetch` rather than `EventSource`, because the
  request is a POST with a JSON body.
- Disconnects and aborts must be handled explicitly on both sides; partial messages are
  intentionally persisted.
- Proxies must not buffer the stream; the headers above cover common deployments.
- The `meta` event is the stable contract between retrieval and the player seek behavior.
