# 2. Hybrid retrieval with Cohere embeddings and reranking

- **Date:** 2026-12-06
- **Status:** Accepted

## Context

Recordings mix Egyptian Arabic and English, often inside one sentence. Questions may use
exact names, product terms, or numbers that semantic embeddings can blur, while paraphrases
and dialect variants can defeat pure keyword search. The UI also needs a single best
passage immediately so the player can seek before the answer finishes.

## Decision

Retrieve with two independent signals and fuse them:

1. **Dense:** Cohere `embed-v4.0` (1024 dimensions), falling back to
   `embed-multilingual-v3.0` if the primary model is unavailable.
2. **Keyword:** in-process BM25 (`rank_bm25`) over normalized Arabic/English tokens, rebuilt
   lazily from SQLite per recording.
3. **Fusion:** Reciprocal Rank Fusion with `k = 60` over the top 30 results from each.
4. **Rerank:** Cohere `rerank-v3.5` over the top 24 fused candidates, returning the top 5.
5. **Fallback:** if reranking fails, keep the RRF order and its hybrid scores.
6. Every chunk carries `start`/`end` in SQLite and the Qdrant payload; the highest-ranked
   chunk is returned as `top` and drives the player seek.

## Alternatives considered

- **Dense-only retrieval.** Simple, but misses exact Arabic names, numbers, and rare terms.
- **BM25-only retrieval.** Strong for exact words, weak for paraphrases and translation.
- **Weighted score fusion.** Dense cosine and BM25 scores have different scales and
  distributions; tuning a weight per recording is fragile. RRF is scale-free.
- **A local cross-encoder reranker.** Avoids an API call but adds hundreds of MB and CPU
  latency on the target laptop, competing with Whisper.

## Consequences

- Two Cohere calls per question (embed + rerank), plus Gemini generation. This is the main
  recurring cost and the main external dependency.
- Retrieval degrades gracefully: missing embeddings still allow BM25, and missing rerank
  still returns fused results with timestamps.
- BM25 indexes live in memory and are invalidated when a recording is deleted or retried.
- The `meta` SSE event can be emitted before generation, enabling immediate seeking.
