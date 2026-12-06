# 5. Resolve inline citations to real transcript timestamps

- **Date:** 2026-12-06
- **Status:** Accepted

## Context

Answers are more useful when every cited time is both accurate and clickable. Two failure
modes appeared during testing:

- Gemini sometimes invented a timestamp that was inside the recording but not a real
  segment, or cited the start of a large chunk for a detail spoken much later.
- Excerpt numbers (`[1]`) resolved to the chunk start, which is too coarse when one chunk
  contains several timestamped segments.

## Decision

- The user prompt includes every transcript segment that overlaps a retrieved chunk, each
  prefixed with its real `MM:SS` start time.
- The model is asked to cite the timestamp printed beside the supporting transcript line,
  for example `[00:30]`. Excerpt numbers remain an accepted fallback.
- Before display, the server normalizes citations:
  - Excerpt numbers resolve to the corresponding source start.
  - A timestamp inside a retrieved source is kept.
  - A timestamp outside every source resolves to the nearest source start.
- Streaming answers pass through a small buffer that holds an incomplete `[...]` token
  until its closing bracket arrives, then normalizes the whole token. This prevents a
  citation split across SSE chunks from leaking a partial time or being corrupted.
- `format_timestamp` truncates to whole seconds so a citation never rounds up past the
  moment it points to.

## Alternatives considered

- **Trust the model's timestamps.** Simplest, but it produced times that did not exist in
  the transcript and made the player seek to misleading positions.
- **Cite only chunk starts.** Always valid, but loses precision whenever a chunk covers
  several minutes or several speakers.
- **Semantic matching of each sentence to a segment.** More precise in theory, but adds
  another model call, latency, and a new failure mode for a local CPU-only app.
- **Resolve citations only on the client.** The server contract would remain loose, and
  non-browser clients would still receive invented times.

## Consequences

- Every inline time shown by the UI maps to a real segment or source and can seek safely.
- The prompt grows by the segment lines inside each retrieved chunk, which is small
  compared with the chunk text itself.
- The stream parser must retain a short buffer; a final flush handles a citation that never
  closes.
- If a model cites a time in the gap between two sources, it snaps to the nearest source
  start rather than failing the answer.
